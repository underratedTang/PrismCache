# cache_utils_asymkv.py
import warnings
from typing import Any, Dict, Optional, Tuple, List

import torch
import transformers


class TreatPrefixSeparately(transformers.cache_utils.Cache):
    """
    Keep first prefix_size tokens in a separate full-precision cache.
    The suffix cache can be quantized.

    Same usage pattern as AquaKV:
        TreatPrefixSeparately(
            prefix_size=...,
            prefix_cache=DynamicCache(),
            suffix_cache=AsymKVRecentBufferCache(...)
        )
    """

    def __init__(
        self,
        prefix_size: int,
        prefix_cache: transformers.cache_utils.Cache,
        suffix_cache: transformers.cache_utils.Cache,
    ):
        super().__init__()
        self.prefix_size = prefix_size
        self.prefix_cache = prefix_cache
        self.suffix_cache = suffix_cache

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_new_tokens = key_states.shape[-2]

        prefix_current_len = self.prefix_cache.get_seq_length(layer_idx)
        num_added_to_prefix = min(
            max(self.prefix_size - prefix_current_len, 0),
            num_new_tokens,
        )

        if num_added_to_prefix == num_new_tokens and num_new_tokens > 0:
            assert self.suffix_cache.get_seq_length(layer_idx) == 0
            return self.prefix_cache.update(
                key_states,
                value_states,
                layer_idx,
                cache_kwargs,
            )

        if cache_kwargs and set(cache_kwargs.keys()) != {"sin", "cos", "cache_position"}:
            warnings.warn(
                f"{self.__class__.__name__} was not tested with cache_kwargs={cache_kwargs.keys()}"
            )

        if cache_kwargs is not None:
            prefix_cache_kwargs = {
                k: (v[..., :num_added_to_prefix, :] if v.ndim > 1 else v[:num_added_to_prefix])
                for k, v in cache_kwargs.items()
            }
            suffix_cache_kwargs = {
                k: (v[..., num_added_to_prefix:, :] if v.ndim > 1 else v[num_added_to_prefix:])
                for k, v in cache_kwargs.items()
            }
        else:
            prefix_cache_kwargs = None
            suffix_cache_kwargs = None

        prefix_keys, prefix_values = self.prefix_cache.update(
            key_states[..., :num_added_to_prefix, :],
            value_states[..., :num_added_to_prefix, :],
            layer_idx,
            prefix_cache_kwargs,
        )

        suffix_keys, suffix_values = self.suffix_cache.update(
            key_states[..., num_added_to_prefix:, :],
            value_states[..., num_added_to_prefix:, :],
            layer_idx,
            suffix_cache_kwargs,
        )

        return (
            torch.cat([prefix_keys, suffix_keys], dim=-2),
            torch.cat([prefix_values, suffix_values], dim=-2),
        )

    def get_seq_length(self, *args, **kwargs) -> int:
        return self.prefix_cache.get_seq_length(*args, **kwargs) + self.suffix_cache.get_seq_length(*args, **kwargs)


def _pad_along_dim_with_last(x: torch.Tensor, dim: int, pad: int) -> torch.Tensor:
    if pad == 0:
        return x
    size = x.shape[dim]
    if size == 0:
        return x

    pad_shape = list(x.shape)
    pad_shape[dim] = pad
    pad_value = x.narrow(dim, size - 1, 1).expand(pad_shape)
    return torch.cat([x, pad_value], dim=dim)


@torch.no_grad()
def asymkv_affine_quant_dequant(
    x: torch.Tensor,
    *,
    nbits: int,
    group_size: int,
    group_dim: int,
) -> torch.Tensor:
    """
    Asymmetric RTN affine fake quantization:
        q = round((x - xmin) / scale)
        x_hat = q * scale + xmin

    This stores dequantized tensors for PPL evaluation.
    It does NOT perform bit packing.

    Tensor shape used by HuggingFace Llama cache:
        [batch, num_key_value_heads, seq_len, head_dim]

    For AsymKV / KIVI-style setting:
        K: per-channel quantization
           group_dim = -2, group along seq_len.
           Each head_dim channel has its own scale/zero across token groups.

        V: per-token quantization
           group_dim = -1, group along head_dim.
           Each token has its own scale/zero across channel groups.
    """

    if nbits is None or nbits >= 16:
        return x

    if nbits <= 0:
        raise ValueError(f"nbits must be positive, got {nbits}")

    if x.numel() == 0:
        return x

    qmax = (1 << nbits) - 1
    x_dtype = x.dtype
    x = x.contiguous()

    ndim = x.ndim
    group_dim = group_dim if group_dim >= 0 else ndim + group_dim
    if not (0 <= group_dim < ndim):
        raise ValueError(f"Invalid group_dim={group_dim} for tensor ndim={ndim}")

    original_size = x.shape[group_dim]
    pad = (group_size - original_size % group_size) % group_size
    x_pad = _pad_along_dim_with_last(x, group_dim, pad)

    padded_shape = list(x_pad.shape)
    num_groups = padded_shape[group_dim] // group_size
    grouped_shape = (
        padded_shape[:group_dim]
        + [num_groups, group_size]
        + padded_shape[group_dim + 1:]
    )

    x_grouped = x_pad.reshape(grouped_shape)
    reduce_dim = group_dim + 1

    xmin = x_grouped.amin(dim=reduce_dim, keepdim=True)
    xmax = x_grouped.amax(dim=reduce_dim, keepdim=True)

    scale = (xmax - xmin).clamp(min=1e-8) / qmax

    q = torch.round((x_grouped - xmin) / scale).clamp(0, qmax)
    x_hat = q * scale + xmin

    x_hat = x_hat.reshape(x_pad.shape)

    if pad:
        x_hat = x_hat.narrow(group_dim, 0, original_size)

    return x_hat.to(dtype=x_dtype)


class AsymKVQuantizedChunkCache(transformers.cache_utils.Cache):
    """
    One write-once quantized chunk cache.

    Layer-wise asymmetric configuration:
        if layer_idx < lk:
            K uses high_bits
        else:
            K uses low_bits

        if layer_idx < lv:
            V uses high_bits
        else:
            V uses low_bits

    Paper-style default:
        high_bits = 2
        low_bits = 1
        group_size = 32
        K: per-channel
        V: per-token
    """

    def __init__(
        self,
        *,
        high_bits: int = 2,
        low_bits: int = 1,
        lk: int = 16,
        lv: int = 0,
        group_size: int = 32,
        quantize_key_residual: bool = True,
        quantize_value_residual: bool = True,
    ):
        super().__init__()

        self.high_bits = high_bits
        self.low_bits = low_bits
        self.lk = lk
        self.lv = lv
        self.group_size = group_size
        self.quantize_key_residual = quantize_key_residual
        self.quantize_value_residual = quantize_value_residual

        self.key_cache: Dict[int, torch.Tensor] = {}
        self.value_cache: Dict[int, torch.Tensor] = {}

        self.next_layer_idx = 0

    def _key_bits(self, layer_idx: int) -> int:
        return self.high_bits if layer_idx < self.lk else self.low_bits

    def _value_bits(self, layer_idx: int) -> int:
        return self.high_bits if layer_idx < self.lv else self.low_bits

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if 0 not in self.key_cache:
            return 0
        return self.key_cache[0].shape[-2]

    @torch.no_grad()
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert layer_idx in (self.next_layer_idx, 0), (
            layer_idx,
            self.next_layer_idx,
            0,
        )

        assert key_states is not None and value_states is not None
        assert key_states.shape == value_states.shape

        saving_new_entries = key_states.numel() != 0
        assert saving_new_entries == (layer_idx not in self.key_cache), (
            "This chunk cache is write-once per layer."
        )

        if saving_new_entries:
            k = key_states
            v = value_states

            if self.quantize_key_residual:
                k = asymkv_affine_quant_dequant(
                    k,
                    nbits=self._key_bits(layer_idx),
                    group_size=self.group_size,
                    group_dim=-2,  # K per-channel: quantize along token dimension
                )

            if self.quantize_value_residual:
                v = asymkv_affine_quant_dequant(
                    v,
                    nbits=self._value_bits(layer_idx),
                    group_size=self.group_size,
                    group_dim=-1,  # V per-token: quantize along channel/head_dim dimension
                )

            self.key_cache[layer_idx] = k
            self.value_cache[layer_idx] = v

            result_key = k
            result_value = v

        else:
            result_key = self.key_cache[layer_idx].to(
                device=key_states.device,
                dtype=key_states.dtype,
            )
            result_value = self.value_cache[layer_idx].to(
                device=value_states.device,
                dtype=value_states.dtype,
            )

        self.next_layer_idx = layer_idx + 1
        return result_key, result_value

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"seq_len={self.get_seq_length()}, "
            f"high_bits={self.high_bits}, "
            f"low_bits={self.low_bits}, "
            f"lk={self.lk}, "
            f"lv={self.lv}, "
            f"group_size={self.group_size})"
        )


class AsymKVRecentBufferCache(transformers.cache_utils.Cache):
    """
    AquaKV-style recent-buffer wrapper.

    - buffer_cache stores recent full-precision KV.
    - When buffer length reaches min_buffer_size, it is compressed into
      one AsymKVQuantizedChunkCache.
    - Already compressed chunks are read back and concatenated with the
      current full-precision buffer.

    This is intended for fair PPL comparison with AquaKV-style evaluation.
    """

    def __init__(
        self,
        *,
        config: transformers.PretrainedConfig,
        make_quantized_cache: callable,
        min_buffer_size: int,
    ):
        super().__init__()

        self.config = config
        self.num_layers = config.num_hidden_layers

        self.make_quantized_cache = make_quantized_cache
        self.buffer_size = min_buffer_size

        self.buffer_cache = transformers.cache_utils.DynamicCache()
        self.quantized_caches: List[transformers.cache_utils.Cache] = []
        self.latest_quantized_cache = self.make_quantized_cache()

        self.next_layer_idx = 0
        self.compressing = False

        self.buffer_kwargs: List[Optional[Dict[str, Any]]] = []
        self.combined_buffer_kwargs: Optional[Dict[str, Any]] = None

    def _empty_cache_kwargs(
        self,
        cache_kwargs: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if cache_kwargs is None:
            return None

        return {
            k: (v[..., :0, :] if v.ndim > 1 else v[:0])
            for k, v in cache_kwargs.items()
        }

    def combine_buffer_kwargs(self) -> Optional[Dict[str, Any]]:
        """
        Preserved for compatibility with Llama cache_kwargs.
        AsymKV itself does not need cos/sin/cache_position for quantization.
        """

        valid_kwargs = [kw for kw in self.buffer_kwargs if kw is not None]

        if len(valid_kwargs) == 0:
            return None

        keys = set(valid_kwargs[0].keys())

        if keys == {"sin", "cos", "cache_position"}:
            return {
                "cos": torch.cat([kw["cos"] for kw in valid_kwargs], dim=-2),
                "sin": torch.cat([kw["sin"] for kw in valid_kwargs], dim=-2),
                "cache_position": torch.cat([kw["cache_position"] for kw in valid_kwargs], dim=0),
            }

        # Fallback: keep latest kwargs.
        return valid_kwargs[-1]

    @torch.no_grad()
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert layer_idx in (self.next_layer_idx, 0), (
            layer_idx,
            self.next_layer_idx,
            0,
        )

        if layer_idx == 0:
            self.buffer_kwargs.append(cache_kwargs)

        empty = key_states[..., :0, :]

        key_buffer, value_buffer = self.buffer_cache.update(
            key_states,
            value_states,
            layer_idx,
            cache_kwargs,
        )

        empty_kwargs = self._empty_cache_kwargs(cache_kwargs)

        dequantized_key_chunks = []
        dequantized_value_chunks = []

        for cache in self.quantized_caches:
            k_chunk, v_chunk = cache.update(
                empty,
                empty,
                layer_idx,
                empty_kwargs,
            )
            dequantized_key_chunks.append(k_chunk.to(key_buffer.device))
            dequantized_value_chunks.append(v_chunk.to(value_buffer.device))

        combined_key_states = torch.cat(
            dequantized_key_chunks + [key_buffer],
            dim=-2,
        )
        combined_value_states = torch.cat(
            dequantized_value_chunks + [value_buffer],
            dim=-2,
        )

        if not self.compressing and key_buffer.shape[-2] >= self.buffer_size:
            self.compressing = True
            self.combined_buffer_kwargs = self.combine_buffer_kwargs()
            self.buffer_kwargs = []

        if self.compressing:
            self.latest_quantized_cache.update(
                key_buffer,
                value_buffer,
                layer_idx,
                self.combined_buffer_kwargs,
            )

            self.buffer_cache.key_cache[layer_idx] = empty.clone()
            self.buffer_cache.value_cache[layer_idx] = empty.clone()

        if self.compressing and layer_idx == self.num_layers - 1:
            self.quantized_caches.append(self.latest_quantized_cache)
            self.latest_quantized_cache = self.make_quantized_cache()
            self.buffer_cache = transformers.cache_utils.DynamicCache()
            self.combined_buffer_kwargs = None
            self.compressing = False

        self.next_layer_idx = layer_idx + 1
        return combined_key_states, combined_value_states

    def get_seq_length(self, *args, **kwargs) -> int:
        return self.buffer_cache.get_seq_length(*args, **kwargs) + sum(
            cache.get_seq_length(*args, **kwargs)
            for cache in self.quantized_caches
        )