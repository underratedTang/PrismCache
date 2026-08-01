"""
Base vector quantizer class to be used for training and inference with KV cache predictors and its instances (e.g HIGGS)
"""
from typing import TypeVar
import torch
from fast_hadamard_transform import hadamard_transform
from .edenn import get_grid, get_grid_norms_squared, pad_to_block, GRIDS
from optimum.quanto import MaxOptimizer, qint2, qint4, quantize_weight
from collections import namedtuple
from functools import partial

class QuantizerBase:
    QuantizedState = TypeVar('QuantizedState')

    def quantize(self, x: torch.Tensor) -> QuantizedState: ...

    def dequantize(self, quantized: QuantizedState) -> torch.Tensor: ...

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        return self.dequantize(self.quantize(x)).to(dtype=x.dtype, device=x.device)

QuantizedTensor = namedtuple("QuantizedTensor", ["idx", "scales"])

class HiggsQuantizer(QuantizerBase):
    def __init__(self, hadamard_groupsize: int, edenn_d: int, edenn_n: int, channel_size: int = 1024, chunk_size: int = 64) -> None:
        """
        HIGGS vector quantization.
        :param hadamard_groupsize: perform random hadamard transform to groups of this many vectors
        :param edenn_d: quantization grouop dimension
        :param edenn_n: quantization lattice size
        :param channel_size: channel size of keys and values, used to trim padding 
        :param chunk_size: chunk size is used to avoid memory demanding matmul and split the input into chunk to perform multiple smaller matmuls
        """
        super().__init__()
        self.hadamard_groupsize = hadamard_groupsize
        self.channel_size = channel_size
        self.grid = partial(get_grid, dim=edenn_d, size=edenn_n) # grid of shape [edenn_d, edenn_n]
        self.grid_norm = partial(get_grid_norms_squared, dim=edenn_d, size=edenn_n)
        self.edenn_d = edenn_d
        self.chunk_size = chunk_size
        self.hadamard_scale = 1 / hadamard_groupsize

    @torch.no_grad()
    def quantize(self, x: torch.Tensor) -> QuantizedTensor:
        """
        x.shape - [B, C]
        """
        batch_size = x.shape[0]
        channel_size = x.shape[1]
        assert channel_size == self.channel_size, "channel size from __init__ does not match the channel size of quantize argument. Make sure you create HiggsQuantizer with correct channel size"
        device = x.device
        x = x.to(dtype=torch.float32)
        x = pad_to_block(x, [1], self.hadamard_groupsize)
        mult = x.shape[1] // self.hadamard_groupsize
        x = x.reshape(-1, mult, self.hadamard_groupsize)
        scales = torch.linalg.norm(x, axis=-1) # [B, mult]
        x = hadamard_transform(x) / scales[:, :, None]

        x = pad_to_block(x, [2], self.edenn_d).reshape(batch_size, mult, -1, self.edenn_d)

        result_idx = torch.empty((batch_size, mult, x.shape[2]), dtype=torch.uint8)
        for i, chunk in enumerate(torch.split(x, self.chunk_size, dim=0)):
            chunk_idx = torch.argmax(2 * chunk @ self.grid(device=device).T - self.grid_norm(device=device), dim=-1) # [B, mult, pad(pad(C)) / mult / d]
            result_idx[i * self.chunk_size: (i + 1) * self.chunk_size] = chunk_idx

        return QuantizedTensor(
            result_idx,
            scales
        )

    @torch.no_grad()
    def dequantize(self, quantized: QuantizedTensor) -> torch.Tensor:
        """
        quantized.idx shape is [B, padded_d(padded_had(C)) // d]
        quantized.scale shape is [B, padded_had(C) // hadamard_groupsize]
        """
        idx = quantized.idx
        scales = quantized.scales
        device = scales.device
        x = self.grid(device=device)[idx.int()].flatten(start_dim=2)  # [b, mult, C / mult / d, d] -> [b, mult, C / mult]

        # Cut the padded values
        x = x[..., :self.hadamard_groupsize]

        x = (x * scales.unsqueeze(dim=2)).half()  # [b, mult, C / mult] * [b, mult, 1]
        
        x = hadamard_transform(x, scale=self.hadamard_scale).flatten(start_dim=1)  # [b, mult, C / mult] => [b, C]
        
        return x[:, :self.channel_size]


class QuantoQuantizer(QuantizerBase):
    """
    Quanto-based quantizer, defaults to per-token groups
    :param nbits: base quantization bitwidth
    :param q_group_size: fit a separate scale for this many consecutive values
    :param axis: axis = 0 is per-token compression; axis = -1 is per-channel
    """

    def __init__(self, nbits: int, q_group_size: int = 64, axis: int = 0):
        super().__init__()
        self.nbits, self.axis, self.q_group_size = nbits, axis, q_group_size
        if self.nbits not in [2, 4]:
            raise ValueError(f"`nbits` for `quanto` backend has to be one of [`2`, `4`] but got {self.nbits}")

        self.qtype = qint4 if self.nbits == 4 else qint2
        self.optimizer = MaxOptimizer()  # hardcode as it's the only one for per-channel quantization

    def quantize(self, tensor):
        scale, zeropoint = self.optimizer(tensor, self.qtype, self.axis, self.q_group_size)
        qtensor = quantize_weight(tensor, self.qtype, self.axis, scale, zeropoint, self.q_group_size)
        return qtensor

    def dequantize(self, qtensor):
        return qtensor.dequantize()


from typing import TypeVar, Sequence
from collections import namedtuple
import math
import torch

class FSQQuantizer(QuantizerBase):
    """
    Finite Scalar Quantization, following the FSQ paper / official implementation.

    Standard FSQ parameters:
        levels = [L1, L2, ..., Ld]

    No channel_size.
    No learned codebook.
    No scale.
    No Hadamard.
    No affine zeropoint.

    Input:
        x shape [..., C]

    Requirement:
        C % len(levels) == 0

    Internally:
        x -> [..., C // d, d]
        where d = len(levels)

    Output:
        QuantizedTensor(idx, scales)

    idx:
        shape [..., C // d]

    scales:
        metadata only: (original_shape, original_dtype)
        This exists only to keep QuantizedTensor(["idx", "scales"]) compatible.
    """

    def __init__(self, levels: Sequence[int], chunk_size: int = 64) -> None:
        super().__init__()

        if len(levels) == 0:
            raise ValueError("levels must be non-empty")
        if any(int(l) < 2 for l in levels):
            raise ValueError("all FSQ levels must be >= 2")

        self.levels = tuple(int(l) for l in levels)
        self.fsq_dim = len(self.levels)
        self.chunk_size = int(chunk_size)

        levels_tensor = torch.tensor(self.levels, dtype=torch.int64)
        basis = torch.cat(
            [
                torch.ones(1, dtype=torch.int64),
                torch.cumprod(levels_tensor[:-1], dim=0),
            ],
            dim=0,
        )

        self.codebook_size = int(torch.prod(levels_tensor).item())
        self.bits_per_code = float(math.log2(self.codebook_size))
        self.bits_per_value = self.bits_per_code / self.fsq_dim

        self._levels_cpu = levels_tensor
        self._basis_cpu = basis

    def _levels(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self._levels_cpu.to(device=device, dtype=dtype)

    def _levels_int(self, device: torch.device) -> torch.Tensor:
        return self._levels_cpu.to(device=device, dtype=torch.int64)

    def _basis(self, device: torch.device) -> torch.Tensor:
        return self._basis_cpu.to(device=device, dtype=torch.int64)

    @staticmethod
    def round_ste(z: torch.Tensor) -> torch.Tensor:
        zhat = torch.round(z)
        return z + (zhat - z).detach()

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        levels = self._levels(z.device, z.dtype)

        eps = 1e-3
        half_l = (levels - 1.0) * (1.0 - eps) / 2.0

        offset = torch.where(
            (self._levels_int(z.device) % 2) == 1,
            torch.zeros_like(half_l),
            torch.full_like(half_l, 0.5),
        )

        shift = torch.tan(offset / half_l)

        view_shape = (1,) * (z.ndim - 1) + (self.fsq_dim,)
        half_l = half_l.view(view_shape)
        offset = offset.view(view_shape)
        shift = shift.view(view_shape)

        return torch.tanh(z + shift) * half_l - offset

    def _scale_and_shift(self, zhat_normalized: torch.Tensor) -> torch.Tensor:
        levels = self._levels(zhat_normalized.device, zhat_normalized.dtype)
        half_width = torch.div(levels, 2, rounding_mode="floor")

        view_shape = (1,) * (zhat_normalized.ndim - 1) + (self.fsq_dim,)
        half_width = half_width.view(view_shape)

        return zhat_normalized * half_width + half_width

    def _scale_and_shift_inverse(self, zhat: torch.Tensor) -> torch.Tensor:
        levels = self._levels(zhat.device, zhat.dtype)
        half_width = torch.div(levels, 2, rounding_mode="floor")

        view_shape = (1,) * (zhat.ndim - 1) + (self.fsq_dim,)
        half_width = half_width.view(view_shape)

        return (zhat - half_width) / half_width

    def quantize_to_codes(self, z: torch.Tensor) -> torch.Tensor:
        z = z.to(torch.float32)

        quantized = self.round_ste(self.bound(z))

        levels = self._levels(z.device, z.dtype)
        half_width = torch.div(levels, 2, rounding_mode="floor")

        view_shape = (1,) * (z.ndim - 1) + (self.fsq_dim,)
        half_width = half_width.view(view_shape)

        return quantized / half_width

    def codes_to_indexes(self, zhat_normalized: torch.Tensor) -> torch.Tensor:
        zhat = self._scale_and_shift(zhat_normalized)
        zhat = zhat.to(torch.int64)

        basis = self._basis(zhat.device)
        view_shape = (1,) * (zhat.ndim - 1) + (self.fsq_dim,)
        basis = basis.view(view_shape)

        return torch.sum(zhat * basis, dim=-1).to(torch.int64)

    def indexes_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        device = indices.device

        indices = indices.to(torch.int64).unsqueeze(-1)

        basis = self._basis(device)
        levels = self._levels_int(device)

        view_shape = (1,) * (indices.ndim - 1) + (self.fsq_dim,)
        basis = basis.view(view_shape)
        levels = levels.view(view_shape)

        codes_non_centered = torch.remainder(
            torch.div(indices, basis, rounding_mode="floor"),
            levels,
        )

        codes_non_centered = codes_non_centered.to(torch.float32)
        return self._scale_and_shift_inverse(codes_non_centered)

    @torch.no_grad()
    def quantize(self, x: torch.Tensor) -> QuantizedTensor:
        """
        x shape:
            [..., C]

        C must be divisible by len(levels).
        """
        original_shape = tuple(x.shape)
        original_dtype = x.dtype

        if x.shape[-1] % self.fsq_dim != 0:
            raise ValueError(
                f"x.shape[-1]={x.shape[-1]} must be divisible by "
                f"len(levels)={self.fsq_dim}"
            )

        x_fsq = x.reshape(*x.shape[:-1], x.shape[-1] // self.fsq_dim, self.fsq_dim)

        codes = self.quantize_to_codes(x_fsq)
        idx = self.codes_to_indexes(codes)

        return QuantizedTensor(
            idx=idx,
            scales=(original_shape, original_dtype),
        )

    @torch.no_grad()
    def dequantize(self, quantized: QuantizedTensor) -> torch.Tensor:
        idx = quantized.idx
        original_shape, original_dtype = quantized.scales

        codes = self.indexes_to_codes(idx)
        x = codes.reshape(original_shape)

        return x.to(dtype=original_dtype, device=idx.device)