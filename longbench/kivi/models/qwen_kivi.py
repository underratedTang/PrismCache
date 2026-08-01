# qwen_kivi.py
# KIVI adapter for Qwen2/Qwen2.5 CausalLM models.
# Generated from the user's LLaMA KIVI implementation, with Qwen2 classes/imports.
# Targeted at Qwen2.5-3B and Qwen2.5-7B.

import math
import warnings
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from kivi.quant.new_pack import triton_quantize_and_pack_along_last_dim
from kivi.quant.matmul import cuda_bmm_fA_qB_outer

from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import *
from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask

_CONFIG_FOR_DOC = "Qwen2Config"


class Qwen2Attention_KIVI(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.config = config
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, 'head_dim', self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.k_bits = config.k_bits
        self.v_bits = config.v_bits
        self.group_size = config.group_size
        self.residual_length = config.residual_length

        self.prefix_size = getattr(config, "prefix_size", 0)
        assert getattr(config, "use_flash", False), "currently KIVI is only available for flash-attn. Please add ```config.use_flash = True```"

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )

        # Qwen2/Qwen2.5 configs in some transformers versions do not expose
        # `attention_bias`. Official Qwen2 uses bias=True for q/k/v projections
        # and bias=False for the output projection.
        qkv_bias = getattr(config, "attention_bias", True)
        o_proj_bias = getattr(config, "attention_o_bias", False)
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=o_proj_bias)
        
        try:
            self.rotary_emb = Qwen2RotaryEmbedding(config=self.config)
        except TypeError:
            self.rotary_emb = Qwen2RotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=self.rope_theta,
            )


    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def _append_key_quant_cache(
        self,
        key_states_quant_trans,
        key_scale_trans,
        key_mn_trans,
        key_states_to_quantize: torch.Tensor,
    ):
        """Quantize a contiguous K block and append it to the packed K cache."""
        key_states_quant_trans_new, key_scale_trans_new, key_mn_trans_new = (
            triton_quantize_and_pack_along_last_dim(
                key_states_to_quantize.transpose(2, 3).contiguous(),
                self.group_size,
                self.k_bits,
            )
        )

        if key_states_quant_trans is not None:
            key_states_quant_trans = torch.cat(
                [key_states_quant_trans, key_states_quant_trans_new],
                dim=3,
            )
            key_scale_trans = torch.cat(
                [key_scale_trans, key_scale_trans_new],
                dim=3,
            )
            key_mn_trans = torch.cat(
                [key_mn_trans, key_mn_trans_new],
                dim=3,
            )
        else:
            key_states_quant_trans = key_states_quant_trans_new
            key_scale_trans = key_scale_trans_new
            key_mn_trans = key_mn_trans_new

        return key_states_quant_trans, key_scale_trans, key_mn_trans

    def _flush_key_cache_with_prefix_alignment(
        self,
        key_states_quant_trans,
        key_states_full,
        key_scale_trans,
        key_mn_trans,
        key_states_prefix,
        key_quant_prefix_skip: int,
    ):
        """
        Flush K cache while keeping the first prefix tokens uncompressed.

        KIVI packs keys in token blocks of residual_length/group_size. If the
        prefix is physically removed before packing, the first packed K block is
        shifted by prefix_size tokens. With chunked evaluation this delays the
        first K flush and can make a whole extra chunk full precision.

        To avoid that, the first packed K block includes the prefix tokens, but
        attention later skips their quantized logits because the prefix is also
        stored separately in full precision. This preserves global K block
        alignment while keeping the prefix full precision.
        """
        if key_states_full is None or key_states_full.shape[-2] == 0:
            return (
                key_states_quant_trans,
                key_states_full,
                key_scale_trans,
                key_mn_trans,
                key_quant_prefix_skip,
            )

        assert self.residual_length % self.group_size == 0

        prefix_len = 0 if key_states_prefix is None else int(key_states_prefix.shape[-2])

        # First flush after a full-precision prefix: build one globally aligned
        # block [prefix, first body tokens]. The quantized prefix positions are
        # ignored in attention via key_quant_prefix_skip.
        if key_states_quant_trans is None and prefix_len > 0 and prefix_len < self.residual_length:
            first_body_len = self.residual_length - prefix_len
            if key_states_full.shape[-2] >= first_body_len:
                first_body = key_states_full[:, :, :first_body_len, :].contiguous()
                remaining = key_states_full[:, :, first_body_len:, :].contiguous()

                extra_len = (remaining.shape[-2] // self.residual_length) * self.residual_length
                if extra_len > 0:
                    extra_body = remaining[:, :, :extra_len, :].contiguous()
                    key_states_to_quantize = torch.cat(
                        [key_states_prefix.contiguous(), first_body, extra_body], dim=2
                    )
                    key_states_full = remaining[:, :, extra_len:, :].contiguous()
                else:
                    key_states_to_quantize = torch.cat(
                        [key_states_prefix.contiguous(), first_body], dim=2
                    )
                    key_states_full = remaining

                key_states_quant_trans, key_scale_trans, key_mn_trans = self._append_key_quant_cache(
                    key_states_quant_trans,
                    key_scale_trans,
                    key_mn_trans,
                    key_states_to_quantize,
                )
                key_quant_prefix_skip = prefix_len

                if key_states_full.shape[-2] == 0:
                    key_states_full = None

            return (
                key_states_quant_trans,
                key_states_full,
                key_scale_trans,
                key_mn_trans,
                key_quant_prefix_skip,
            )

        # Normal KIVI behavior after the first aligned block, or when there is
        # no prefix. Quantize complete residual_length blocks.
        if key_states_full is not None and key_states_full.shape[-2] >= self.residual_length:
            num_to_quantize = (key_states_full.shape[-2] // self.residual_length) * self.residual_length
            key_states_to_quantize = key_states_full[:, :, :num_to_quantize, :].contiguous()
            key_states_full = key_states_full[:, :, num_to_quantize:, :].contiguous()

            key_states_quant_trans, key_scale_trans, key_mn_trans = self._append_key_quant_cache(
                key_states_quant_trans,
                key_scale_trans,
                key_mn_trans,
                key_states_to_quantize,
            )

            if key_states_full.shape[-2] == 0:
                key_states_full = None

        return (
            key_states_quant_trans,
            key_states_full,
            key_scale_trans,
            key_mn_trans,
            key_quant_prefix_skip,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. "
                "Please make sure use `attention_mask` instead.`"
            )

        bsz, q_len, _ = hidden_states.size()

        if getattr(self.config, 'pretraining_tp', 1) > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // getattr(self.config, 'pretraining_tp', 1)

            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // getattr(self.config, 'pretraining_tp', 1),
                dim=0,
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [
                F.linear(hidden_states, query_slices[i])
                for i in range(getattr(self.config, 'pretraining_tp', 1))
            ]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [
                F.linear(hidden_states, key_slices[i])
                for i in range(getattr(self.config, 'pretraining_tp', 1))
            ]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [
                F.linear(hidden_states, value_slices[i])
                for i in range(getattr(self.config, 'pretraining_tp', 1))
            ]
            value_states = torch.cat(value_states, dim=-1)
        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            # Cache tuple layout was extended with key_quant_prefix_skip at the end.
            # The stored KV sequence length is field 10 in the new layout; older
            # 9-field KIVI caches kept it as the last item.
            cached_kv_len = past_key_value[10] if len(past_key_value) >= 11 else past_key_value[-1]
            kv_seq_len += cached_kv_len

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(
            query_states,
            key_states,
            cos,
            sin,
            position_ids,
        )

        # KIVI cache uses repeated KV heads so cache heads == query heads.
        if self.num_key_value_groups == 1:
            key_states_cache = key_states
            value_states_cache = value_states
        else:
            key_states_cache = repeat_kv(key_states, self.num_key_value_groups)
            value_states_cache = repeat_kv(value_states, self.num_key_value_groups)

        prefix_size = int(getattr(self, "prefix_size", 0))

        # ==============================================================
        # Decode path: prefix_full + quantized_middle + residual_full
        # ==============================================================
        if past_key_value is not None:
            key_states_quant_trans = past_key_value[0]
            key_states_full = past_key_value[1]
            key_scale_trans = past_key_value[2]
            key_mn_trans = past_key_value[3]
            value_states_quant = past_key_value[4]
            value_states_full = past_key_value[5]
            value_scale = past_key_value[6]
            value_mn = past_key_value[7]

            # Backward compatibility with old KIVI 9-field cache.
            if len(past_key_value) >= 11:
                key_states_prefix = past_key_value[8]
                value_states_prefix = past_key_value[9]
            else:
                key_states_prefix = None
                value_states_prefix = None
            key_quant_prefix_skip = int(past_key_value[11]) if len(past_key_value) >= 12 else 0

            old_prefix_len = 0 if key_states_prefix is None else key_states_prefix.shape[-2]
            need_prefix = max(prefix_size - old_prefix_len, 0)
            take_prefix = min(need_prefix, key_states_cache.shape[-2])

            if take_prefix > 0:
                key_new_prefix = key_states_cache[:, :, :take_prefix, :].contiguous()
                value_new_prefix = value_states_cache[:, :, :take_prefix, :].contiguous()

                if key_states_prefix is None:
                    key_states_prefix = key_new_prefix
                    value_states_prefix = value_new_prefix
                else:
                    key_states_prefix = torch.cat([key_states_prefix, key_new_prefix], dim=2)
                    value_states_prefix = torch.cat([value_states_prefix, value_new_prefix], dim=2)

                key_states_body = key_states_cache[:, :, take_prefix:, :].contiguous()
                value_states_body = value_states_cache[:, :, take_prefix:, :].contiguous()
            else:
                key_states_body = key_states_cache
                value_states_body = value_states_cache

            # -------------------------
            # QK attention logits
            # order: prefix_full + quantized_middle + residual_full
            # -------------------------
            attn_parts = []

            if key_states_prefix is not None:
                att_qk_prefix = torch.matmul(
                    query_states,
                    key_states_prefix.transpose(2, 3),
                )
                attn_parts.append(att_qk_prefix)

            if key_states_quant_trans is not None:
                att_qkquant = cuda_bmm_fA_qB_outer(
                    self.group_size,
                    query_states,
                    key_states_quant_trans,
                    key_scale_trans,
                    key_mn_trans,
                    self.k_bits,
                )
                if key_quant_prefix_skip > 0:
                    att_qkquant = att_qkquant[:, :, :, key_quant_prefix_skip:]
                attn_parts.append(att_qkquant)

            if key_states_body.shape[-2] > 0:
                if key_states_full is not None:
                    key_states_full = torch.cat([key_states_full, key_states_body], dim=2)
                else:
                    key_states_full = key_states_body

            if key_states_full is not None:
                att_qkfull = torch.matmul(
                    query_states,
                    key_states_full.transpose(2, 3),
                )
                attn_parts.append(att_qkfull)

            if len(attn_parts) == 0:
                raise RuntimeError("Empty KIVI attention parts. Check prefix/cache logic.")

            attn_weights = torch.cat(attn_parts, dim=-1) / math.sqrt(self.head_dim)

            # K flush: keep global K block alignment when prefix tokens are stored separately.
            (
                key_states_quant_trans,
                key_states_full,
                key_scale_trans,
                key_mn_trans,
                key_quant_prefix_skip,
            ) = self._flush_key_cache_with_prefix_alignment(
                key_states_quant_trans,
                key_states_full,
                key_scale_trans,
                key_mn_trans,
                key_states_prefix,
                key_quant_prefix_skip,
            )

            if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention weights should be of size "
                    f"{(bsz, self.num_heads, q_len, kv_seq_len)}, "
                    f"but is {attn_weights.size()}"
                )

            if attention_mask is not None:
                if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                    raise ValueError(
                        f"Attention mask should be of size "
                        f"{(bsz, 1, q_len, kv_seq_len)}, "
                        f"but is {attention_mask.size()}"
                    )

                attn_weights = attn_weights + attention_mask
                attn_weights = torch.max(
                    attn_weights,
                    torch.tensor(
                        torch.finfo(attn_weights.dtype).min,
                        device=attn_weights.device,
                        dtype=attn_weights.dtype,
                    ),
                )

            attn_weights = nn.functional.softmax(
                attn_weights,
                dim=-1,
                dtype=torch.float32,
            ).to(query_states.dtype)

            # -------------------------
            # AV output
            # same order: prefix_full + quantized_middle + residual_full
            # -------------------------
            if value_states_body.shape[-2] > 0:
                if value_states_full is not None:
                    value_states_full = torch.cat([value_states_full, value_states_body], dim=2)
                else:
                    value_states_full = value_states_body

            prefix_len = 0 if value_states_prefix is None else value_states_prefix.shape[-2]
            full_len = 0 if value_states_full is None else value_states_full.shape[-2]

            attn_output = None

            if prefix_len > 0:
                out_prefix = torch.matmul(
                    attn_weights[:, :, :, :prefix_len],
                    value_states_prefix,
                )
                attn_output = out_prefix

            middle_start = prefix_len
            middle_end = attn_weights.shape[-1] - full_len

            if value_states_quant is not None and middle_end > middle_start:
                out_quant = cuda_bmm_fA_qB_outer(
                    self.group_size,
                    attn_weights[:, :, :, middle_start:middle_end].contiguous(),
                    value_states_quant,
                    value_scale,
                    value_mn,
                    self.v_bits,
                )
                attn_output = out_quant if attn_output is None else attn_output + out_quant

            if full_len > 0:
                out_full = torch.matmul(
                    attn_weights[:, :, :, -full_len:],
                    value_states_full,
                )
                attn_output = out_full if attn_output is None else attn_output + out_full

            if attn_output is None:
                raise RuntimeError("Empty KIVI value attention output.")

            attn_output = attn_output.transpose(1, 2).contiguous()

            # V flush:
            # Keep latest residual_length V full precision, quantize older V.
            if value_states_full is not None and value_states_full.shape[-2] > self.residual_length:
                num_to_quantize = value_states_full.shape[-2] - self.residual_length

                value_states_to_quantize = value_states_full[
                    :, :, :num_to_quantize, :
                ].contiguous()

                value_states_full = value_states_full[
                    :, :, num_to_quantize:, :
                ].contiguous()

                value_states_quant_new, scale, mn = (
                    triton_quantize_and_pack_along_last_dim(
                        value_states_to_quantize,
                        self.group_size,
                        self.v_bits,
                    )
                )

                if value_states_quant is not None:
                    value_states_quant = torch.cat(
                        [value_states_quant, value_states_quant_new],
                        dim=2,
                    )
                    value_scale = torch.cat([value_scale, scale], dim=2)
                    value_mn = torch.cat([value_mn, mn], dim=2)
                else:
                    value_states_quant = value_states_quant_new
                    value_scale = scale
                    value_mn = mn

        # ==============================================================
        # Prefill path: FlashAttention full precision, then build cache
        # ==============================================================
        else:
            input_dtype = query_states.dtype

            if input_dtype == torch.float32:
                if hasattr(self.config, "_pre_quantization_dtype"):
                    target_dtype = self.config._pre_quantization_dtype
                else:
                    target_dtype = self.q_proj.weight.dtype

                logger.warning_once(
                    "The input hidden states seems to be silently casted in "
                    "float32, this might be related to the fact you have "
                    "upcasted embedding or layer norm layers in float32. "
                    f"We will cast back the input in {target_dtype}."
                )

                query_states = query_states.to(target_dtype)
                key_states = key_states.to(target_dtype)
                value_states = value_states.to(target_dtype)
                key_states_cache = key_states_cache.to(target_dtype)
                value_states_cache = value_states_cache.to(target_dtype)

            # FlashAttention prefill uses original GQA K/V heads.
            attn_output = self._flash_attention_forward(
                query_states.transpose(1, 2),
                key_states.transpose(1, 2),
                value_states.transpose(1, 2),
                None,
                q_len,
                dropout=0.0,
            )

            # Split prefix and body for KIVI cache.
            take_prefix = min(prefix_size, key_states_cache.shape[-2])

            if take_prefix > 0:
                key_states_prefix = key_states_cache[:, :, :take_prefix, :].contiguous()
                value_states_prefix = value_states_cache[:, :, :take_prefix, :].contiguous()
            else:
                key_states_prefix = None
                value_states_prefix = None

            key_states_body = key_states_cache[:, :, take_prefix:, :].contiguous()
            value_states_body = value_states_cache[:, :, take_prefix:, :].contiguous()
            key_quant_prefix_skip = 0

            # Build K cache with global block alignment. If prefix is present,
            # the first packed K block includes it but attention skips those
            # quantized prefix positions.
            if take_prefix > 0:
                total_k_len = key_states_cache.shape[-2]
                quant_k_len = (total_k_len // self.residual_length) * self.residual_length
                if quant_k_len > 0:
                    key_states_quant = key_states_cache[:, :, :quant_k_len, :].contiguous()
                    key_quant_prefix_skip = take_prefix
                    # The full residual excludes prefix tokens because they are
                    # stored separately. If quant_k_len has consumed all body
                    # tokens, there is no K full residual.
                    key_states_full = key_states_cache[:, :, max(quant_k_len, take_prefix):, :].contiguous()
                    if key_states_full.shape[-2] == 0:
                        key_states_full = None
                else:
                    key_states_quant = None
                    key_states_full = key_states_body if key_states_body.shape[-2] > 0 else None
            else:
                if key_states_body.shape[-2] == 0:
                    key_states_quant = None
                    key_states_full = None
                elif key_states_body.shape[-2] % self.residual_length != 0:
                    if key_states_body.shape[-2] < self.residual_length:
                        key_states_quant = None
                        key_states_full = key_states_body
                    else:
                        key_states_quant = key_states_body[
                            :, :, :-(key_states_body.shape[-2] % self.residual_length), :
                        ].contiguous()
                        key_states_full = key_states_body[
                            :, :, -(key_states_body.shape[-2] % self.residual_length):, :
                        ].contiguous()
                else:
                    key_states_quant = key_states_body
                    key_states_full = None

            if key_states_quant is not None:
                key_states_quant_trans, key_scale_trans, key_mn_trans = (
                    triton_quantize_and_pack_along_last_dim(
                        key_states_quant.transpose(2, 3).contiguous(),
                        self.group_size,
                        self.k_bits,
                    )
                )
            else:
                key_states_quant_trans = None
                key_scale_trans = None
                key_mn_trans = None

            # Build V cache from body only.
            if value_states_body.shape[-2] == 0:
                value_states_quant = None
                value_states_full = None
                value_scale = None
                value_mn = None
            elif value_states_body.shape[-2] <= self.residual_length:
                value_states_quant = None
                value_states_full = value_states_body
                value_scale = None
                value_mn = None
            else:
                value_states_quant = value_states_body[
                    :, :, :-self.residual_length, :
                ].contiguous()
                value_states_full = value_states_body[
                    :, :, -self.residual_length:, :
                ].contiguous()

                value_states_quant, value_scale, value_mn = (
                    triton_quantize_and_pack_along_last_dim(
                        value_states_quant,
                        self.group_size,
                        self.v_bits,
                    )
                )

        past_key_value = (
            key_states_quant_trans,
            key_states_full,
            key_scale_trans,
            key_mn_trans,
            value_states_quant,
            value_states_full,
            value_scale,
            value_mn,
            key_states_prefix,
            value_states_prefix,
            kv_seq_len,
            key_quant_prefix_skip,
        ) if use_cache else None

        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if getattr(self.config, 'pretraining_tp', 1) > 1:
            attn_output = attn_output.split(
                self.hidden_size // getattr(self.config, 'pretraining_tp', 1),
                dim=2,
            )
            o_proj_slices = self.o_proj.weight.split(
                self.hidden_size // getattr(self.config, 'pretraining_tp', 1),
                dim=1,
            )
            attn_output = sum(
                [
                    F.linear(attn_output[i], o_proj_slices[i])
                    for i in range(getattr(self.config, 'pretraining_tp', 1))
                ]
            )
        else:
            attn_output = self.o_proj(attn_output)

        attn_weights = None
        return attn_output, attn_weights, past_key_value

class Qwen2FlashAttention_KIVI(Qwen2Attention_KIVI):
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. "
                "Please make sure use `attention_mask` instead.`"
            )

        bsz, q_len, _ = hidden_states.size()

        if getattr(self.config, 'pretraining_tp', 1) > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // getattr(self.config, 'pretraining_tp', 1)

            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // getattr(self.config, 'pretraining_tp', 1),
                dim=0,
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [
                F.linear(hidden_states, query_slices[i])
                for i in range(getattr(self.config, 'pretraining_tp', 1))
            ]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [
                F.linear(hidden_states, key_slices[i])
                for i in range(getattr(self.config, 'pretraining_tp', 1))
            ]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [
                F.linear(hidden_states, value_slices[i])
                for i in range(getattr(self.config, 'pretraining_tp', 1))
            ]
            value_states = torch.cat(value_states, dim=-1)
        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            # Cache tuple layout was extended with key_quant_prefix_skip at the end.
            # The stored KV sequence length is field 10 in the new layout; older
            # 9-field KIVI caches kept it as the last item.
            cached_kv_len = past_key_value[10] if len(past_key_value) >= 11 else past_key_value[-1]
            kv_seq_len += cached_kv_len

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(
            query_states,
            key_states,
            cos,
            sin,
            position_ids,
        )

        if self.num_key_value_groups == 1:
            key_states_cache = key_states
            value_states_cache = value_states
        else:
            key_states_cache = repeat_kv(key_states, self.num_key_value_groups)
            value_states_cache = repeat_kv(value_states, self.num_key_value_groups)

        prefix_size = int(getattr(self, "prefix_size", 0))

        # ==============================================================
        # Decode path
        # ==============================================================
        if past_key_value is not None:
            key_states_quant_trans = past_key_value[0]
            key_states_full = past_key_value[1]
            key_scale_trans = past_key_value[2]
            key_mn_trans = past_key_value[3]
            value_states_quant = past_key_value[4]
            value_states_full = past_key_value[5]
            value_scale = past_key_value[6]
            value_mn = past_key_value[7]

            # backward compatibility with old 9-element cache
            if len(past_key_value) >= 11:
                key_states_prefix = past_key_value[8]
                value_states_prefix = past_key_value[9]
            else:
                key_states_prefix = None
                value_states_prefix = None
            key_quant_prefix_skip = int(past_key_value[11]) if len(past_key_value) >= 12 else 0

            old_prefix_len = 0 if key_states_prefix is None else key_states_prefix.shape[-2]
            need_prefix = max(prefix_size - old_prefix_len, 0)
            take_prefix = min(need_prefix, key_states_cache.shape[-2])

            if take_prefix > 0:
                key_new_prefix = key_states_cache[:, :, :take_prefix, :].contiguous()
                value_new_prefix = value_states_cache[:, :, :take_prefix, :].contiguous()

                if key_states_prefix is None:
                    key_states_prefix = key_new_prefix
                    value_states_prefix = value_new_prefix
                else:
                    key_states_prefix = torch.cat([key_states_prefix, key_new_prefix], dim=2)
                    value_states_prefix = torch.cat([value_states_prefix, value_new_prefix], dim=2)

                key_states_body = key_states_cache[:, :, take_prefix:, :].contiguous()
                value_states_body = value_states_cache[:, :, take_prefix:, :].contiguous()
            else:
                key_states_body = key_states_cache
                value_states_body = value_states_cache

            # -------------------------
            # QK: prefix + quant + full
            # -------------------------
            attn_parts = []

            if key_states_prefix is not None:
                att_qk_prefix = torch.matmul(
                    query_states,
                    key_states_prefix.transpose(2, 3),
                )
                attn_parts.append(att_qk_prefix)

            if key_states_quant_trans is not None:
                att_qkquant = cuda_bmm_fA_qB_outer(
                    self.group_size,
                    query_states,
                    key_states_quant_trans,
                    key_scale_trans,
                    key_mn_trans,
                    self.k_bits,
                )
                if key_quant_prefix_skip > 0:
                    att_qkquant = att_qkquant[:, :, :, key_quant_prefix_skip:]
                attn_parts.append(att_qkquant)

            if key_states_body.shape[-2] > 0:
                if key_states_full is not None:
                    key_states_full = torch.cat([key_states_full, key_states_body], dim=2)
                else:
                    key_states_full = key_states_body

            if key_states_full is not None:
                att_qkfull = torch.matmul(
                    query_states,
                    key_states_full.transpose(2, 3),
                )
                attn_parts.append(att_qkfull)

            if len(attn_parts) == 0:
                raise RuntimeError("Empty KIVI attention parts. Check prefix/cache logic.")

            attn_weights = torch.cat(attn_parts, dim=-1) / math.sqrt(self.head_dim)

            # K flush: keep global K block alignment when prefix tokens are stored separately.
            (
                key_states_quant_trans,
                key_states_full,
                key_scale_trans,
                key_mn_trans,
                key_quant_prefix_skip,
            ) = self._flush_key_cache_with_prefix_alignment(
                key_states_quant_trans,
                key_states_full,
                key_scale_trans,
                key_mn_trans,
                key_states_prefix,
                key_quant_prefix_skip,
            )

            if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention weights should be of size "
                    f"{(bsz, self.num_heads, q_len, kv_seq_len)}, "
                    f"but is {attn_weights.size()}"
                )

            if attention_mask is not None:
                if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                    raise ValueError(
                        f"Attention mask should be of size "
                        f"{(bsz, 1, q_len, kv_seq_len)}, "
                        f"but is {attention_mask.size()}"
                    )

                attn_weights = attn_weights + attention_mask
                attn_weights = torch.max(
                    attn_weights,
                    torch.tensor(
                        torch.finfo(attn_weights.dtype).min,
                        device=attn_weights.device,
                        dtype=attn_weights.dtype,
                    ),
                )

            attn_weights = nn.functional.softmax(
                attn_weights,
                dim=-1,
                dtype=torch.float32,
            ).to(query_states.dtype)

            # -------------------------
            # AV: prefix + quant + full
            # -------------------------
            if value_states_body.shape[-2] > 0:
                if value_states_full is not None:
                    value_states_full = torch.cat([value_states_full, value_states_body], dim=2)
                else:
                    value_states_full = value_states_body

            prefix_len = 0 if value_states_prefix is None else value_states_prefix.shape[-2]
            full_len = 0 if value_states_full is None else value_states_full.shape[-2]

            attn_output = None

            if prefix_len > 0:
                out_prefix = torch.matmul(
                    attn_weights[:, :, :, :prefix_len],
                    value_states_prefix,
                )
                attn_output = out_prefix

            middle_start = prefix_len
            middle_end = attn_weights.shape[-1] - full_len

            if value_states_quant is not None and middle_end > middle_start:
                out_quant = cuda_bmm_fA_qB_outer(
                    self.group_size,
                    attn_weights[:, :, :, middle_start:middle_end].contiguous(),
                    value_states_quant,
                    value_scale,
                    value_mn,
                    self.v_bits,
                )
                attn_output = out_quant if attn_output is None else attn_output + out_quant

            if full_len > 0:
                out_full = torch.matmul(
                    attn_weights[:, :, :, -full_len:],
                    value_states_full,
                )
                attn_output = out_full if attn_output is None else attn_output + out_full

            if attn_output is None:
                raise RuntimeError("Empty KIVI value attention output.")

            attn_output = attn_output.transpose(1, 2).contiguous()

            # V flush: keep recent residual_length full precision
            if value_states_full is not None and value_states_full.shape[-2] > self.residual_length:
                num_to_quantize = value_states_full.shape[-2] - self.residual_length

                value_states_to_quantize = value_states_full[
                    :, :, :num_to_quantize, :
                ].contiguous()

                value_states_full = value_states_full[
                    :, :, num_to_quantize:, :
                ].contiguous()

                value_states_quant_new, scale, mn = (
                    triton_quantize_and_pack_along_last_dim(
                        value_states_to_quantize,
                        self.group_size,
                        self.v_bits,
                    )
                )

                if value_states_quant is not None:
                    value_states_quant = torch.cat(
                        [value_states_quant, value_states_quant_new],
                        dim=2,
                    )
                    value_scale = torch.cat([value_scale, scale], dim=2)
                    value_mn = torch.cat([value_mn, mn], dim=2)
                else:
                    value_states_quant = value_states_quant_new
                    value_scale = scale
                    value_mn = mn

        # ==============================================================
        # Prefill path
        # ==============================================================
        else:
            input_dtype = query_states.dtype

            if input_dtype == torch.float32:
                if hasattr(self.config, "_pre_quantization_dtype"):
                    target_dtype = self.config._pre_quantization_dtype
                else:
                    target_dtype = self.q_proj.weight.dtype

                logger.warning_once(
                    "The input hidden states seems to be silently casted in "
                    "float32, this might be related to the fact you have "
                    "upcasted embedding or layer norm layers in float32. "
                    f"We will cast back the input in {target_dtype}."
                )

                query_states = query_states.to(target_dtype)
                key_states = key_states.to(target_dtype)
                value_states = value_states.to(target_dtype)
                key_states_cache = key_states_cache.to(target_dtype)
                value_states_cache = value_states_cache.to(target_dtype)

            # FlashAttention prefill uses original GQA K/V heads.
            attn_output = self._flash_attention_forward(
                query_states.transpose(1, 2),
                key_states.transpose(1, 2),
                value_states.transpose(1, 2),
                None,
                q_len,
                dropout=0.0,
            )

            # Split prefix and body for KIVI cache.
            take_prefix = min(prefix_size, key_states_cache.shape[-2])

            if take_prefix > 0:
                key_states_prefix = key_states_cache[:, :, :take_prefix, :].contiguous()
                value_states_prefix = value_states_cache[:, :, :take_prefix, :].contiguous()
            else:
                key_states_prefix = None
                value_states_prefix = None

            key_states_body = key_states_cache[:, :, take_prefix:, :].contiguous()
            value_states_body = value_states_cache[:, :, take_prefix:, :].contiguous()
            key_quant_prefix_skip = 0

            # Build K cache with global block alignment. If prefix is present,
            # the first packed K block includes it but attention skips those
            # quantized prefix positions.
            if take_prefix > 0:
                total_k_len = key_states_cache.shape[-2]
                quant_k_len = (total_k_len // self.residual_length) * self.residual_length
                if quant_k_len > 0:
                    key_states_quant = key_states_cache[:, :, :quant_k_len, :].contiguous()
                    key_quant_prefix_skip = take_prefix
                    # The full residual excludes prefix tokens because they are
                    # stored separately. If quant_k_len has consumed all body
                    # tokens, there is no K full residual.
                    key_states_full = key_states_cache[:, :, max(quant_k_len, take_prefix):, :].contiguous()
                    if key_states_full.shape[-2] == 0:
                        key_states_full = None
                else:
                    key_states_quant = None
                    key_states_full = key_states_body if key_states_body.shape[-2] > 0 else None
            else:
                if key_states_body.shape[-2] == 0:
                    key_states_quant = None
                    key_states_full = None
                elif key_states_body.shape[-2] % self.residual_length != 0:
                    if key_states_body.shape[-2] < self.residual_length:
                        key_states_quant = None
                        key_states_full = key_states_body
                    else:
                        key_states_quant = key_states_body[
                            :, :, :-(key_states_body.shape[-2] % self.residual_length), :
                        ].contiguous()
                        key_states_full = key_states_body[
                            :, :, -(key_states_body.shape[-2] % self.residual_length):, :
                        ].contiguous()
                else:
                    key_states_quant = key_states_body
                    key_states_full = None

            if key_states_quant is not None:
                key_states_quant_trans, key_scale_trans, key_mn_trans = (
                    triton_quantize_and_pack_along_last_dim(
                        key_states_quant.transpose(2, 3).contiguous(),
                        self.group_size,
                        self.k_bits,
                    )
                )
            else:
                key_states_quant_trans = None
                key_scale_trans = None
                key_mn_trans = None

            # Build V cache from body only.
            if value_states_body.shape[-2] == 0:
                value_states_quant = None
                value_states_full = None
                value_scale = None
                value_mn = None
            elif value_states_body.shape[-2] <= self.residual_length:
                value_states_quant = None
                value_states_full = value_states_body
                value_scale = None
                value_mn = None
            else:
                value_states_quant = value_states_body[
                    :, :, :-self.residual_length, :
                ].contiguous()
                value_states_full = value_states_body[
                    :, :, -self.residual_length:, :
                ].contiguous()

                value_states_quant, value_scale, value_mn = (
                    triton_quantize_and_pack_along_last_dim(
                        value_states_quant,
                        self.group_size,
                        self.v_bits,
                    )
                )

        past_key_value = (
            key_states_quant_trans,
            key_states_full,
            key_scale_trans,
            key_mn_trans,
            value_states_quant,
            value_states_full,
            value_scale,
            value_mn,
            key_states_prefix,
            value_states_prefix,
            kv_seq_len,
            key_quant_prefix_skip,
        ) if use_cache else None

        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if getattr(self.config, 'pretraining_tp', 1) > 1:
            attn_output = attn_output.split(
                self.hidden_size // getattr(self.config, 'pretraining_tp', 1),
                dim=2,
            )
            o_proj_slices = self.o_proj.weight.split(
                self.hidden_size // getattr(self.config, 'pretraining_tp', 1),
                dim=1,
            )
            attn_output = sum(
                [
                    F.linear(attn_output[i], o_proj_slices[i])
                    for i in range(getattr(self.config, 'pretraining_tp', 1))
                ]
            )
        else:
            attn_output = self.o_proj(attn_output)

        attn_weights = None
        return attn_output, attn_weights, past_key_value

    def _flash_attention_forward(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        query_length,
        dropout=0.0,
        softmax_scale=None,
    ):
        """
        Calls FlashAttention.

        query_states: [bsz, q_len, num_heads, head_dim]
        key_states:   [bsz, kv_len, num_key_value_heads, head_dim]
        value_states: [bsz, kv_len, num_key_value_heads, head_dim]
        """
        from flash_attn import flash_attn_func, flash_attn_varlen_func

        if attention_mask is not None:
            batch_size = query_states.shape[0]

            query_states, key_states, value_states, indices_q, cu_seq_lens, max_seq_lens = (
                self._upad_input(
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    query_length,
                )
            )

            cu_seqlens_q, cu_seqlens_k = cu_seq_lens
            max_seqlen_in_batch_q, max_seqlen_in_batch_k = max_seq_lens

            attn_output_unpad = flash_attn_varlen_func(
                query_states,
                key_states,
                value_states,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_in_batch_q,
                max_seqlen_k=max_seqlen_in_batch_k,
                dropout_p=dropout,
                softmax_scale=softmax_scale,
                causal=self.is_causal,
            )

            attn_output = pad_input(
                attn_output_unpad,
                indices_q,
                batch_size,
                query_length,
            )
        else:
            attn_output = flash_attn_func(
                query_states,
                key_states,
                value_states,
                dropout,
                softmax_scale=softmax_scale,
                causal=self.is_causal,
            )

        return attn_output

    def _upad_input(
        self,
        query_layer,
        key_layer,
        value_layer,
        attention_mask,
        query_length,
    ):
        indices_k, cu_seqlens_k, max_seqlen_in_batch_k = _get_unpad_data(
            attention_mask
        )

        batch_size, kv_seq_len, num_key_value_heads, head_dim = key_layer.shape

        key_layer = index_first_axis(
            key_layer.reshape(
                batch_size * kv_seq_len,
                num_key_value_heads,
                head_dim,
            ),
            indices_k,
        )
        value_layer = index_first_axis(
            value_layer.reshape(
                batch_size * kv_seq_len,
                num_key_value_heads,
                head_dim,
            ),
            indices_k,
        )

        if query_length == kv_seq_len:
            query_layer = index_first_axis(
                query_layer.reshape(
                    batch_size * kv_seq_len,
                    self.num_heads,
                    head_dim,
                ),
                indices_k,
            )
            cu_seqlens_q = cu_seqlens_k
            max_seqlen_in_batch_q = max_seqlen_in_batch_k
            indices_q = indices_k

        elif query_length == 1:
            max_seqlen_in_batch_q = 1
            cu_seqlens_q = torch.arange(
                batch_size + 1,
                dtype=torch.int32,
                device=query_layer.device,
            )
            indices_q = cu_seqlens_q[:-1]
            query_layer = query_layer.squeeze(1)

        else:
            attention_mask = attention_mask[:, -query_length:]
            query_layer, indices_q, cu_seqlens_q, max_seqlen_in_batch_q = (
                unpad_input(query_layer, attention_mask)
            )

        return (
            query_layer,
            key_layer,
            value_layer,
            indices_q,
            (cu_seqlens_q, cu_seqlens_k),
            (max_seqlen_in_batch_q, max_seqlen_in_batch_k),
        )    

class Qwen2DecoderLayer_KIVI(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = (
            Qwen2Attention_KIVI(config=config)
            if not getattr(config, "use_flash", False)
            else Qwen2FlashAttention_KIVI(config=config)
        )
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*):
                attention mask of size `(batch_size, sequence_length)` if flash attention is used or `(batch_size, 1,
                query_sequence_length, key_sequence_length)` if default attention is used.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs

class Qwen2Model_KIVI(Qwen2PreTrainedModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`LlamaDecoderLayer`]

    Args:
        config: Qwen2Config
    """

    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([Qwen2DecoderLayer_KIVI(config) for _ in range(config.num_hidden_layers)])
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    @add_start_docstrings_to_model_forward(QWEN2_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        past_key_values_length = 0
        if past_key_values is not None:
            # KIVI legacy cache stores kv_seq_len at index 10.
            # Newer prefix-aligned cache may append metadata after that,
            # so using [-1] is unsafe.
            first_layer_cache = past_key_values[0]
            past_key_values_length = first_layer_cache[10] if len(first_layer_cache) >= 11 else first_layer_cache[-1]

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if (
            getattr(self.config, "_flash_attn_2_enabled", False)
            or getattr(self.config, "use_flash", False)
            or getattr(self.config, "_attn_implementation", None) == "flash_attention_2"
            or getattr(self.config, "attn_implementation", None) == "flash_attention_2"
        ):
            # 2d mask is passed through the layers
            attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
        else:
            # 4d mask is passed through the layers
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
            )

        # embed positions
        hidden_states = inputs_embeds

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            past_key_value = past_key_values[idx] if past_key_values is not None else None

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_value,
                    output_attentions,
                    use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class Qwen2ForCausalLM_KIVI(Qwen2PreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2Model_KIVI(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @add_start_docstrings_to_model_forward(QWEN2_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen2ForCausalLM

        >>> model = Qwen2ForCausalLM.from_pretrained(PATH_TO_CONVERTED_WEIGHTS)
        >>> tokenizer = AutoTokenizer.from_pretrained(PATH_TO_CONVERTED_TOKENIZER)

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]

        loss = None
        if labels is not None:
            # Training/eval-loss path: keep full-sequence logits.
            logits_hidden_states = hidden_states
        else:
            # Generation path: generate() only needs the last-token logits.
            # Returning full [batch, seq_len, vocab] logits on LongBench causes huge memory spikes.
            logits_hidden_states = hidden_states[:, -1:, :]

        if getattr(self.config, 'pretraining_tp', 1) > 1:
            lm_head_slices = self.lm_head.weight.split(
                self.vocab_size // getattr(self.config, 'pretraining_tp', 1), dim=0
            )
            logits = [
                F.linear(logits_hidden_states, lm_head_slices[i])
                for i in range(getattr(self.config, 'pretraining_tp', 1))
            ]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(logits_hidden_states)

        if labels is not None:
            # Only cast to fp32 on the loss path.
            logits = logits.float()
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if isinstance(past_key_values, DynamicCache):
            past_key_values = past_key_values.to_legacy_cache()
            if len(past_key_values) == 0:
                past_key_values = None
        if past_key_values is not None:
            # first_layer_cache = past_key_values[0]
            # past_length = first_layer_cache[10] if len(first_layer_cache) >= 11 else first_layer_cache[-1]
            first_layer_cache = past_key_values[0]
            if len(first_layer_cache) >= 2:
                past_length = first_layer_cache[-2]
            else:
                past_length = first_layer_cache[-1]
                
            # Some generation methods already pass only the last input ID
            if input_ids.shape[1] > past_length:
                remove_prefix_length = past_length
            else:
                # Default to old behavior: keep only final ID
                remove_prefix_length = input_ids.shape[1] - 1

            input_ids = input_ids[:, remove_prefix_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
            )
        return reordered_past