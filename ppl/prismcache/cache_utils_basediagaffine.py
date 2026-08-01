"""
cache_utils_basediagaffine.py

Training-free recursive KV-cache codec implementing the paper's WBT + CCM design.

For every layer l > 0:
  K_l is predicted from reconstructed [K_{l-1}, V_{l-1}].
  V_l is predicted from reconstructed [K_l, K_{l-1}, V_{l-1}].

CCM fits an independent chunk-wise affine transform for every KV channel,
quantizes the scale and bias vectors with group-wise asymmetric min-max
quantization, and quantizes the remaining residual with an arbitrary backend.
Encoding reconstructs every state immediately and uses exactly those
reconstructed inputs for subsequent predictions, matching the decoder path.
"""

import math
import warnings
from typing import Any, Tuple, Optional, Dict, List, Callable

import torch
import torch.nn as nn
import transformers
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from prismcache.quantizers import QuantizerBase


def _canonical_side_info_dtype(dtype: str) -> str:
    dtype = str(dtype).lower()
    if dtype not in ("int4", "int8", "fp16", "fp32"):
        raise ValueError(f"Unsupported side_info_dtype: {dtype}")
    return dtype


@torch.no_grad()
def _pack_uint4(q: torch.Tensor) -> Tuple[torch.Tensor, int]:
    q = q.to(torch.uint8).contiguous().view(-1)
    if torch.any(q > 15):
        raise ValueError("uint4 values must be in [0, 15]")
    original_numel = q.numel()
    if original_numel % 2:
        q = torch.cat([q, torch.zeros(1, dtype=torch.uint8, device=q.device)])
    return (q[0::2] | (q[1::2] << 4)).contiguous(), original_numel


@torch.no_grad()
def _pack_uint4_unchecked(q: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Internal fast path for already-clamped uint4 values; avoids a GPU sync."""
    q = q.to(torch.uint8).contiguous().view(-1)
    original_numel = q.numel()
    if original_numel % 2:
        q = torch.nn.functional.pad(q, (0, 1))
    return (q[0::2] | (q[1::2] << 4)).contiguous(), original_numel


@torch.no_grad()
def _unpack_uint4(packed: torch.Tensor, original_numel: int, device: torch.device) -> torch.Tensor:
    packed = packed.to(device=device, dtype=torch.uint8).view(-1)
    out = torch.empty(packed.numel() * 2, dtype=torch.uint8, device=device)
    out[0::2] = packed & 0x0F
    out[1::2] = (packed >> 4) & 0x0F
    return out[:original_numel]


@torch.no_grad()
def quantize_affine_vector(
    x: torch.Tensor,
    mode: str,
    group_size: int = 64,
    metadata_dtype: torch.dtype = torch.float16,
) -> Dict[str, Any]:
    """Quantize [..., D] independently in contiguous groups along D."""
    mode = _canonical_side_info_dtype(mode)
    x = x.float().contiguous()
    if mode == "fp16":
        return {"mode": mode, "data": x.to(torch.float16), "shape": tuple(x.shape)}
    if mode == "fp32":
        return {"mode": mode, "data": x, "shape": tuple(x.shape)}
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    D = x.shape[-1]
    groups = (D + group_size - 1) // group_size
    padded_D = groups * group_size
    if padded_D != D:
        x_pad = torch.cat([x, torch.zeros(*x.shape[:-1], padded_D - D, device=x.device)], dim=-1)
    else:
        x_pad = x
    xg = x_pad.view(*x.shape[:-1], groups, group_size)

    # Ignore padded channels when computing the last group's range.
    valid = torch.arange(padded_D, device=x.device).view(groups, group_size) < D
    valid = valid.view(*([1] * (xg.ndim - 2)), groups, group_size)
    pos_inf = torch.tensor(float("inf"), device=x.device)
    neg_inf = torch.tensor(float("-inf"), device=x.device)
    xmin = torch.where(valid, xg, pos_inf).amin(dim=-1, keepdim=True)
    xmax = torch.where(valid, xg, neg_inf).amax(dim=-1, keepdim=True)

    qmax = 15 if mode == "int4" else 255
    span = xmax - xmin
    scale = torch.where(span > 0, span / qmax, torch.ones_like(span))
    q = torch.round((xg - xmin) / scale).clamp(0, qmax).to(torch.uint8)
    q = torch.where(valid, q, torch.zeros_like(q))

    result = {
        "mode": mode,
        "shape": tuple(x.shape),
        "group_size": int(group_size),
        "padded_D": int(padded_D),
        "scale": scale.to(metadata_dtype).contiguous(),
        "minimum": xmin.to(metadata_dtype).contiguous(),
    }
    if mode == "int4":
        packed, original_numel = _pack_uint4(q)
        result.update(data=packed, original_numel=int(original_numel))
    else:
        result["data"] = q.contiguous()
    return result


@torch.no_grad()
def quantize_affine_vector_with_qdq(
    x: torch.Tensor,
    mode: str,
    group_size: int = 64,
    metadata_dtype: torch.dtype = torch.float16,
) -> Tuple[Dict[str, Any], torch.Tensor]:
    """
    Quantize side information and return its dequantized value without packing
    and immediately unpacking INT4 data on the encoder path.  The returned QDQ
    tensor uses the stored (metadata-dtype-rounded) scale/minimum, exactly as the
    decoder does.
    """
    mode = _canonical_side_info_dtype(mode)
    x32 = x.float().contiguous()
    if mode == "fp16":
        data = x32.to(torch.float16)
        return {"mode": mode, "data": data, "shape": tuple(x32.shape)}, data.float()
    if mode == "fp32":
        return {"mode": mode, "data": x32, "shape": tuple(x32.shape)}, x32
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    D = x32.shape[-1]
    groups = (D + group_size - 1) // group_size
    padded_D = groups * group_size
    if padded_D != D:
        x_pad = torch.nn.functional.pad(x32, (0, padded_D - D))
    else:
        x_pad = x32
    xg = x_pad.view(*x32.shape[:-1], groups, group_size)

    # Full groups need no mask. Handle only the final partial group specially,
    # avoiding a broadcast mask and +/-inf tensors over the whole side tensor.
    if padded_D == D:
        xmin = xg.amin(dim=-1, keepdim=True)
        xmax = xg.amax(dim=-1, keepdim=True)
    else:
        valid_last = D - (groups - 1) * group_size
        if groups == 1:
            last = xg[..., :valid_last]
            xmin = last.amin(dim=-1, keepdim=True)
            xmax = last.amax(dim=-1, keepdim=True)
        else:
            full_groups = xg[..., :-1, :]
            last = xg[..., -1:, :valid_last]
            xmin = torch.cat(
                [full_groups.amin(dim=-1, keepdim=True), last.amin(dim=-1, keepdim=True)], dim=-2
            )
            xmax = torch.cat(
                [full_groups.amax(dim=-1, keepdim=True), last.amax(dim=-1, keepdim=True)], dim=-2
            )

    qmax = 15 if mode == "int4" else 255
    span = xmax - xmin
    scale = torch.where(span > 0, span / qmax, torch.ones_like(span))
    q = torch.round((xg - xmin) / scale).clamp_(0, qmax).to(torch.uint8)
    if padded_D != D:
        q[..., -1, valid_last:] = 0

    scale_stored = scale.to(metadata_dtype).contiguous()
    minimum_stored = xmin.to(metadata_dtype).contiguous()
    qdq = (q.float() * scale_stored.float() + minimum_stored.float())
    qdq = qdq.reshape(*x32.shape[:-1], padded_D)[..., :D]

    result = {
        "mode": mode,
        "shape": tuple(x32.shape),
        "group_size": int(group_size),
        "padded_D": int(padded_D),
        "scale": scale_stored,
        "minimum": minimum_stored,
    }
    if mode == "int4":
        packed, original_numel = _pack_uint4_unchecked(q)
        result.update(data=packed, original_numel=int(original_numel))
    else:
        result["data"] = q.contiguous()
    return result, qdq


@torch.no_grad()
def dequantize_affine_vector(
    packed: Dict[str, Any], device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    mode = _canonical_side_info_dtype(packed["mode"])
    if mode in ("fp16", "fp32"):
        return packed["data"].to(device=device, dtype=dtype)

    shape = tuple(packed["shape"])
    groups = packed["padded_D"] // packed["group_size"]
    qshape = (*shape[:-1], groups, packed["group_size"])
    if mode == "int4":
        q = _unpack_uint4(packed["data"], packed["original_numel"], device).view(qshape)
    else:
        q = packed["data"].to(device=device, dtype=torch.uint8).view(qshape)
    scale = packed["scale"].to(device=device, dtype=torch.float32)
    minimum = packed["minimum"].to(device=device, dtype=torch.float32)
    x = q.float() * scale + minimum
    return x.reshape(*shape[:-1], packed["padded_D"])[..., :shape[-1]].to(dtype=dtype)


def _packed_tensor_num_bytes(packed: Dict[str, Any]) -> int:
    total = packed["data"].numel() * packed["data"].element_size()
    total += packed.get("scale", torch.empty(0)).numel() * packed.get("scale", torch.empty(0)).element_size()
    total += packed.get("minimum", torch.empty(0)).numel() * packed.get("minimum", torch.empty(0)).element_size()
    return total


def _split_full_and_tail_chunks(x: torch.Tensor, chunk_size: int):
    """Return a zero-copy view over full chunks plus the optional tail."""
    B, T, D = x.shape
    num_full = T // chunk_size
    full_tokens = num_full * chunk_size
    full = x[:, :full_tokens, :].reshape(B, num_full, chunk_size, D)
    tail = x[:, full_tokens:, :]
    return full, tail


@torch.no_grad()
def fit_chunkwise_diag_affine_3d(
    predicted: torch.Tensor,
    target: torch.Tensor,
    chunk_size: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fit y_j ~= a_j x_j + b_j independently for every batch/chunk/channel.

    All complete chunks are processed in one batched tensor program.  Only the
    optional short tail is handled separately.  This is mathematically identical
    to the former Python loop, but launches O(1) kernels instead of O(T/chunk).
    """
    if predicted.ndim != 3 or predicted.shape != target.shape:
        raise ValueError(f"Expected matching [B,T,D] tensors, got {predicted.shape}, {target.shape}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    x = predicted.float()
    y = target.float()
    x_full, x_tail = _split_full_and_tail_chunks(x, chunk_size)
    y_full, y_tail = _split_full_and_tail_chunks(y, chunk_size)

    a_parts, b_parts = [], []
    if x_full.shape[1] != 0:
        mean_x = x_full.mean(dim=2)
        mean_y = y_full.mean(dim=2)
        x_centered = x_full - mean_x.unsqueeze(2)
        y_centered = y_full - mean_y.unsqueeze(2)
        denominator = torch.sum(x_centered * x_centered, dim=2)
        numerator = torch.sum(x_centered * y_centered, dim=2)
        a_full = torch.where(
            denominator > eps,
            numerator / denominator.clamp_min(eps),
            torch.zeros_like(numerator),
        )
        b_full = mean_y - a_full * mean_x
        a_parts.append(a_full)
        b_parts.append(b_full)

    if x_tail.shape[1] != 0:
        mean_x = x_tail.mean(dim=1)
        mean_y = y_tail.mean(dim=1)
        x_centered = x_tail - mean_x.unsqueeze(1)
        y_centered = y_tail - mean_y.unsqueeze(1)
        denominator = torch.sum(x_centered * x_centered, dim=1)
        numerator = torch.sum(x_centered * y_centered, dim=1)
        a_tail = torch.where(
            denominator > eps,
            numerator / denominator.clamp_min(eps),
            torch.zeros_like(numerator),
        )
        b_tail = mean_y - a_tail * mean_x
        a_parts.append(a_tail.unsqueeze(1))
        b_parts.append(b_tail.unsqueeze(1))

    # T is expected to be non-zero for cache compression. Keep empty-T behavior
    # explicit rather than failing later in torch.cat.
    if not a_parts:
        B, _, D = predicted.shape
        empty = torch.empty((B, 0, D), dtype=torch.float32, device=predicted.device)
        return empty, empty.clone()
    return torch.cat(a_parts, dim=1), torch.cat(b_parts, dim=1)


@torch.no_grad()
def apply_chunkwise_diag_affine_3d(
    predicted: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Apply every chunk's diagonal affine transform in one batched operation."""
    if predicted.ndim != 3 or a.ndim != 3 or b.shape != a.shape:
        raise ValueError(f"Invalid shapes: predicted={predicted.shape}, a={a.shape}, b={b.shape}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    x = predicted.float()
    x_full, x_tail = _split_full_and_tail_chunks(x, chunk_size)
    num_full = x_full.shape[1]
    expected_chunks = num_full + int(x_tail.shape[1] != 0)
    if a.shape[1] != expected_chunks or a.shape[0] != x.shape[0] or a.shape[2] != x.shape[2]:
        raise ValueError(
            f"Affine parameter shape {a.shape} is incompatible with predicted={predicted.shape}, "
            f"chunk_size={chunk_size}"
        )

    outputs = []
    a32, b32 = a.float(), b.float()
    if num_full:
        corrected_full = x_full.mul(a32[:, :num_full, None, :]).add_(b32[:, :num_full, None, :])
        outputs.append(corrected_full.reshape(x.shape[0], num_full * chunk_size, x.shape[2]))
    if x_tail.shape[1] != 0:
        outputs.append(x_tail.mul(a32[:, num_full, None, :]).add_(b32[:, num_full, None, :]))
    if not outputs:
        return predicted.clone()
    return torch.cat(outputs, dim=1).to(dtype=predicted.dtype)

class TreatPrefixSeparately(transformers.cache_utils.Cache):
    def __init__(
        self,
        prefix_size: int,
        prefix_cache: transformers.cache_utils.Cache,
        suffix_cache: transformers.cache_utils.Cache,
    ):
        super().__init__()
        self.prefix_size = prefix_size
        self.prefix_cache, self.suffix_cache = prefix_cache, suffix_cache

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_new_tokens = key_states.shape[-2]
        num_added_to_prefix = min(
            self.prefix_size - self.prefix_cache.get_seq_length(layer_idx),
            num_new_tokens,
        )

        if num_added_to_prefix == num_new_tokens and num_new_tokens > 0:
            assert self.suffix_cache.get_seq_length(layer_idx) == 0
            return self.prefix_cache.update(key_states, value_states, layer_idx, cache_kwargs)

        if cache_kwargs and set(cache_kwargs.keys()) != {"sin", "cos", "cache_position"}:
            warnings.warn(f"{self.__class__.__name__} was not tested with {cache_kwargs=}")

        prefix_cache_kwargs = (
            {
                k: (v[..., :num_added_to_prefix, :] if v.ndim > 1 else v[:num_added_to_prefix])
                for k, v in cache_kwargs.items()
            }
            if cache_kwargs
            else cache_kwargs
        )
        suffix_cache_kwargs = (
            {
                k: (v[..., num_added_to_prefix:, :] if v.ndim > 1 else v[num_added_to_prefix:])
                for k, v in cache_kwargs.items()
            }
            if cache_kwargs
            else cache_kwargs
        )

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

    def get_seq_length(self, **kwargs) -> int:
        return self.prefix_cache.get_seq_length(**kwargs) + self.suffix_cache.get_seq_length(**kwargs)


class PredictorHiggsCache(transformers.cache_utils.Cache):
    """
    A cache with layer-wise predictors and residual quantization.

    :param config: model config, used to determine the number of attention layers to cache
    :param min_buffer_size: keep last KVs un-quantized until this many of them (or more) are accumulated
    :param make_quantized_cache: returns an empty cache instance for each finished buffer
    :param save_dequantized_values: if True, materialize finished chunks as FrozenCache
    """

    def __init__(
        self,
        *,
        config: transformers.PretrainedConfig,
        make_quantized_cache: Callable,
        min_buffer_size: int,
        save_dequantized_values: bool = False,
    ):
        super().__init__()
        self.make_quantized_cache = make_quantized_cache
        self.save_dequantized_values = save_dequantized_values
        self.config = config
        self.num_layers = config.num_hidden_layers
        self.buffer_size = min_buffer_size
        self.buffer_cache = transformers.cache_utils.DynamicCache()
        self.buffer_kwargs = []
        self.combined_buffer_kwargs = None

        self.quantized_caches: List["SingleChunkQuantizedCacheWithBaseDiagAffinePredictors"] = []
        self.latest_quantized_cache = self.make_quantized_cache()

        self.next_layer_idx = 0
        self.compressing = False

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert layer_idx in (self.next_layer_idx, 0), (layer_idx, self.next_layer_idx, 0)

        if layer_idx == 0:
            self.buffer_kwargs.append(cache_kwargs)
            assert set(cache_kwargs.keys()) == {"sin", "cos", "cache_position"}

        empty = key_states[..., :0, :]
        key_buffer, value_buffer = self.buffer_cache.update(key_states, value_states, layer_idx, cache_kwargs)

        empty_kwargs = (
            {
                k: (v[..., :0, :] if v.ndim > 1 else v[:0])
                for k, v in cache_kwargs.items()
            }
            if cache_kwargs
            else cache_kwargs
        )

        dequantized_key_chunks, dequantized_value_chunks = zip(
            *([cache.update(empty, empty, layer_idx, empty_kwargs) for cache in self.quantized_caches]
              + [(key_buffer, value_buffer)])
        )

        actual_device = key_buffer.device
        dequantized_key_chunks = [k.to(actual_device) for k in dequantized_key_chunks]
        dequantized_value_chunks = [v.to(actual_device) for v in dequantized_value_chunks]

        combined_key_states = torch.cat(dequantized_key_chunks, dim=-2)
        combined_value_states = torch.cat(dequantized_value_chunks, dim=-2)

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
            cache_to_save = self.latest_quantized_cache
            if self.save_dequantized_values:
                cache_to_save = FrozenCache(cache_to_save, config=self.config)
            self.quantized_caches.append(cache_to_save)

            self.latest_quantized_cache = self.make_quantized_cache()
            self.buffer_cache = transformers.cache_utils.DynamicCache()
            self.combined_buffer_kwargs = None
            self.compressing = False

        self.next_layer_idx = layer_idx + 1
        return combined_key_states, combined_value_states

    def combine_buffer_kwargs(self):
        assert len(self.buffer_kwargs) > 0
        return dict(
            cos=torch.cat([kw["cos"] for kw in self.buffer_kwargs], dim=-2),
            sin=torch.cat([kw["sin"] for kw in self.buffer_kwargs], dim=-2),
            cache_position=torch.cat([kw["cache_position"] for kw in self.buffer_kwargs], dim=0),
        )

    def get_seq_length(self, *args, **kwargs) -> int:
        return self.buffer_cache.get_seq_length(*args, **kwargs) + sum(
            quantized_cache.get_seq_length(*args, **kwargs)
            for quantized_cache in self.quantized_caches
        )



class SingleChunkQuantizedCacheWithBaseDiagAffinePredictors(transformers.cache_utils.Cache):
    """Write-once recursive WBT + DiagAffine + residual cache for one completed token chunk."""

    def __init__(
        self,
        *,
        quantizer: QuantizerBase,
        first_layer_quantizer: QuantizerBase = None,
        key_predictors: Optional[Dict[int, nn.Module]] = None,
        value_predictors: Optional[Dict[int, nn.Module]] = None,
        move_predictors_to_devices: bool = True,
        quantize_key_residual: bool = True,
        quantize_value_residual: bool = True,
        use_diagaffine_correction: bool = True,
        diagaffine_chunk_size: int = 64,
        side_info_dtype: str = "int4",
        side_info_group_size: int = 64,
        diagaffine_eps: float = 1e-6,
    ):
        super().__init__()
        self.quantizer = quantizer
        self.key_predictors = key_predictors
        self.value_predictors = value_predictors
        self.first_layer_quantizer = first_layer_quantizer
        self.quantize_key_residual = quantize_key_residual
        self.quantize_value_residual = quantize_value_residual
        self.use_diagaffine_correction = use_diagaffine_correction
        self.diagaffine_chunk_size = diagaffine_chunk_size
        self.side_info_dtype = _canonical_side_info_dtype(side_info_dtype)
        self.side_info_group_size = side_info_group_size
        self.diagaffine_eps = diagaffine_eps

        self.key_states_cache: Dict[int, Any] = {}
        self.value_states_cache: Dict[int, Any] = {}
        self.key_diagaffine_params: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        self.value_diagaffine_params: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        self.previous_key_reconstruction = None
        self.previous_value_reconstruction = None
        self.next_layer_idx = 0
        self.cos = None
        self.sin = None
        self.head_dim = None
        self.move_predictors_to_devices = move_predictors_to_devices

    def _move_module_if_needed(self, module: nn.Module, target_device: torch.device):
        if not self.move_predictors_to_devices:
            return
        parameter = next(module.parameters(), None)
        if parameter is not None and parameter.device != target_device:
            module.to(target_device)

    def predict_next_key_states(self) -> torch.Tensor:
        if self.key_predictors is None:
            return torch.zeros_like(self.previous_key_reconstruction)
        predictor = self.key_predictors[self.next_layer_idx]
        inputs = torch.cat([self.previous_key_reconstruction, self.previous_value_reconstruction], dim=-1)
        self._move_module_if_needed(predictor, inputs.device)
        return predictor(inputs)

    def predict_next_value_states(self, reconstructed_key_states: torch.Tensor) -> torch.Tensor:
        if self.value_predictors is None:
            return torch.zeros_like(self.previous_value_reconstruction)
        inputs = torch.cat([
            reconstructed_key_states.to(self.previous_value_reconstruction.device),
            self.previous_key_reconstruction.to(self.previous_value_reconstruction.device),
            self.previous_value_reconstruction,
        ], dim=-1)
        predictor = self.value_predictors[self.next_layer_idx]
        self._move_module_if_needed(predictor, inputs.device)
        return predictor(inputs)

    def _fit_and_apply_diagaffine_if_needed(self, predicted_states, true_states, layer_idx, which):
        if not self.use_diagaffine_correction or layer_idx == 0:
            return predicted_states
        a, b = fit_chunkwise_diag_affine_3d(
            predicted_states, true_states, self.diagaffine_chunk_size, self.diagaffine_eps
        )
        a_packed, a_qdq = quantize_affine_vector_with_qdq(
            a, self.side_info_dtype, self.side_info_group_size
        )
        b_packed, b_qdq = quantize_affine_vector_with_qdq(
            b, self.side_info_dtype, self.side_info_group_size
        )
        corrected = apply_chunkwise_diag_affine_3d(predicted_states, a_qdq, b_qdq, self.diagaffine_chunk_size)
        if which == "key":
            self.key_diagaffine_params[layer_idx] = (a_packed, b_packed)
        elif which == "value":
            self.value_diagaffine_params[layer_idx] = (a_packed, b_packed)
        else:
            raise ValueError(f"Unsupported DiagAffine target: {which}")
        return corrected.to(device=predicted_states.device, dtype=predicted_states.dtype)

    def _apply_saved_diagaffine_if_needed(self, predicted_states, layer_idx, which):
        if not self.use_diagaffine_correction or layer_idx == 0:
            return predicted_states
        if which == "key":
            a_packed, b_packed = self.key_diagaffine_params[layer_idx]
        elif which == "value":
            a_packed, b_packed = self.value_diagaffine_params[layer_idx]
        else:
            raise ValueError(f"Unsupported DiagAffine target: {which}")
        a = dequantize_affine_vector(a_packed, predicted_states.device)
        b = dequantize_affine_vector(b_packed, predicted_states.device)
        return apply_chunkwise_diag_affine_3d(predicted_states, a, b, self.diagaffine_chunk_size).to(
            device=predicted_states.device, dtype=predicted_states.dtype
        )

    def get_diagaffine_side_scalars(self) -> int:
        total = 0
        for a, b in list(self.key_diagaffine_params.values()) + list(self.value_diagaffine_params.values()):
            total += math.prod(a["shape"]) + math.prod(b["shape"])
        return total

    def get_diagaffine_side_bytes(self) -> int:
        total = 0
        for a, b in list(self.key_diagaffine_params.values()) + list(self.value_diagaffine_params.values()):
            total += _packed_tensor_num_bytes(a) + _packed_tensor_num_bytes(b)
        return total

    def get_seq_length(self, layer_idx: int = 0) -> int:
        assert layer_idx == 0
        return self.key_states_cache[0].shape[-2] if self.key_states_cache else 0

    @torch.no_grad()
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        assert layer_idx in (self.next_layer_idx, 0), (layer_idx, self.next_layer_idx, 0)
        assert (key_states is None and value_states is None) or (key_states.shape == value_states.shape)
        saving_new_entries = key_states is not None and key_states.numel() != 0
        assert saving_new_entries == (layer_idx not in self.key_states_cache), "can only write once per layer"
        if key_states is not None and value_states is not None:
            assert key_states.device == value_states.device and key_states.dtype == value_states.dtype

        if saving_new_entries:
            device, dtype = key_states.device, key_states.dtype
            key_states_original, value_states_original = key_states, value_states
            assert cache_kwargs is not None and "sin" in cache_kwargs and "cos" in cache_kwargs
            if self.cos is None:
                self.cos, self.sin = cache_kwargs["cos"], cache_kwargs["sin"]
            if self.head_dim is None:
                self.head_dim = key_states.shape[-1]

            key_states = apply_rotary_to_keys(key_states, self.cos.to(device), -self.sin.to(device))
            key_states, value_states = map(combine_heads, (key_states, value_states))

            if layer_idx == 0:
                if self.first_layer_quantizer:
                    self.quantized_first_layer_k_cache = self.first_layer_quantizer.quantize(key_states.flatten(0, -2))
                    reconstructed_key_states = self.first_layer_quantizer.dequantize(
                        self.quantized_first_layer_k_cache).view_as(key_states).to(dtype=dtype, device=device)
                    self.key_states_cache[0] = reconstructed_key_states
                    self.quantized_first_layer_v_cache = self.first_layer_quantizer.quantize(value_states.flatten(0, -2))
                    reconstructed_value_states = self.first_layer_quantizer.dequantize(
                        self.quantized_first_layer_v_cache).view_as(value_states).to(dtype=dtype, device=device)
                    self.value_states_cache[0] = reconstructed_value_states
                else:
                    reconstructed_key_states = self.key_states_cache[0] = key_states
                    reconstructed_value_states = self.value_states_cache[0] = value_states
            else:
                # Encoder uses reconstructed inputs, exactly matching recursive decoding.
                predicted_key_states = self.predict_next_key_states().to(device=device, dtype=dtype)
                predicted_key_states = self._fit_and_apply_diagaffine_if_needed(
                    predicted_key_states, key_states, layer_idx, "key")
                key_residual = key_states - predicted_key_states
                if self.quantize_key_residual:
                    self.key_states_cache[layer_idx] = self.quantizer.quantize(key_residual.flatten(0, -2))
                    reconstructed_key_residual = self.quantizer.dequantize(
                        self.key_states_cache[layer_idx]).view_as(key_states).to(dtype=dtype, device=device)
                else:
                    self.key_states_cache[layer_idx] = key_residual
                    reconstructed_key_residual = key_residual
                reconstructed_key_states = predicted_key_states + reconstructed_key_residual

                # Key -> Value ordering is required by WBT-V.
                predicted_value_states = self.predict_next_value_states(reconstructed_key_states).to(device=device, dtype=dtype)
                predicted_value_states = self._fit_and_apply_diagaffine_if_needed(
                    predicted_value_states, value_states, layer_idx, "value")
                value_residual = value_states - predicted_value_states
                if self.quantize_value_residual:
                    self.value_states_cache[layer_idx] = self.quantizer.quantize(value_residual.flatten(0, -2))
                    reconstructed_value_residual = self.quantizer.dequantize(
                        self.value_states_cache[layer_idx]).view_as(value_states).to(dtype=dtype, device=device)
                else:
                    self.value_states_cache[layer_idx] = value_residual
                    reconstructed_value_residual = value_residual
                reconstructed_value_states = predicted_value_states + reconstructed_value_residual
            result_key, result_value = key_states_original, value_states_original
        else:
            if layer_idx == 0:
                reconstructed_key_states = self.key_states_cache[0]
                reconstructed_value_states = self.value_states_cache[0]
                device, dtype = reconstructed_key_states.device, reconstructed_key_states.dtype
            else:
                assert key_states is not None and value_states is not None, "Read path expects empty tensors, not None"
                device, dtype = key_states.device, key_states.dtype
                reconstructed_key_states = self.predict_next_key_states().to(device=device, dtype=dtype)
                reconstructed_key_states = self._apply_saved_diagaffine_if_needed(
                    reconstructed_key_states, layer_idx, "key")
                if self.quantize_key_residual:
                    reconstructed_key_states += self.quantizer.dequantize(
                        self.key_states_cache[layer_idx]).view_as(reconstructed_key_states).to(dtype=dtype, device=device)
                else:
                    reconstructed_key_states += self.key_states_cache[layer_idx].to(dtype=dtype, device=device)

                reconstructed_value_states = self.predict_next_value_states(reconstructed_key_states).to(device=device, dtype=dtype)
                reconstructed_value_states = self._apply_saved_diagaffine_if_needed(
                    reconstructed_value_states, layer_idx, "value")
                if self.quantize_value_residual:
                    reconstructed_value_states += self.quantizer.dequantize(
                        self.value_states_cache[layer_idx]).view_as(reconstructed_value_states).to(dtype=dtype, device=device)
                else:
                    reconstructed_value_states += self.value_states_cache[layer_idx].to(dtype=dtype, device=device)

            assert self.sin is not None and self.cos is not None and self.head_dim is not None
            result_key = apply_rotary_to_keys(split_heads(reconstructed_key_states, self.head_dim), self.cos.to(device), self.sin.to(device))
            result_value = split_heads(reconstructed_value_states, self.head_dim)

        self.next_layer_idx = layer_idx + 1
        self.previous_key_reconstruction = reconstructed_key_states
        self.previous_value_reconstruction = reconstructed_value_states
        return result_key, result_value

    def __repr__(self):
        return (f"{self.__class__.__name__}(seq_len={self.get_seq_length()}, "
                f"use_diagaffine_correction={self.use_diagaffine_correction}, "
                f"diagaffine_chunk_size={self.diagaffine_chunk_size}, "
                f"side_info_dtype={self.side_info_dtype}, "
                f"side_info_group_size={self.side_info_group_size})")


SingleChunkQuantizedCacheWithPredictors = SingleChunkQuantizedCacheWithBaseDiagAffinePredictors

def apply_rotary_to_keys(key_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    _, key_states = apply_rotary_pos_emb(
        q=key_states[..., :1, :],
        k=key_states,
        cos=cos,
        sin=sin,
    )
    return key_states


def split_heads(key_states: torch.Tensor, head_dim: int) -> torch.Tensor:
    assert key_states.ndim == 3
    return key_states.reshape(*key_states.shape[:2], -1, head_dim).transpose(1, 2)


def combine_heads(key_states: torch.Tensor) -> torch.Tensor:
    assert key_states.ndim == 4
    return key_states.transpose(1, 2).flatten(-2)


class FrozenCache(transformers.cache_utils.DynamicCache):
    def __init__(self, cache: SingleChunkQuantizedCacheWithBaseDiagAffinePredictors, config: transformers.PretrainedConfig):
        super().__init__()
        batch_size = cache.key_states_cache[0].shape[0]
        device = cache.key_states_cache[0].device
        dtype = cache.key_states_cache[0].dtype
        cache_length = cache.get_seq_length()
        cache_position = torch.arange(cache_length, device=device)

        past_key_values = get_past_key_values(
            cache=cache,
            config=config,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )
        for layer_idx in range(len(past_key_values)):
            super().update(
                *past_key_values[layer_idx],
                layer_idx=layer_idx,
                cache_kwargs=dict(cache_position=cache_position),
            )

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert key_states.numel() == value_states.numel() == 0
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


@torch.no_grad()
def get_past_key_values(
    cache: transformers.cache_utils.Cache,
    config: transformers.PretrainedConfig,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(config, "head_dim"):
        head_dim = config.head_dim
    elif hasattr(config, "hidden_size") and hasattr(config, "num_attention_heads"):
        head_dim = config.hidden_size // config.num_attention_heads
    else:
        raise RuntimeError("Head dim cannot be inferred.")

    empty = torch.zeros(
        batch_size,
        config.num_key_value_heads,
        0,
        head_dim,
        device=device,
        dtype=dtype,
    )
    empty_rotary_coeffs = torch.zeros(
        batch_size,
        config.num_key_value_heads,
        0,
        head_dim,
        device=device,
        dtype=dtype,
    )

    past_key_values = []
    for layer_idx in range(config.num_hidden_layers):
        past_key_values.append(
            cache.update(
                empty,
                empty,
                layer_idx=layer_idx,
                cache_kwargs=dict(
                    cos=empty_rotary_coeffs,
                    sin=empty_rotary_coeffs,
                    cache_position=torch.arange(0, device=device),
                ),
            )
        )
    return past_key_values

