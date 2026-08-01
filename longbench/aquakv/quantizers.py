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


from collections import namedtuple
import math
import torch

QJLQuantizedTensor = namedtuple(
    "QJLQuantizedTensor",
    [
        "key_quant",            # bool, [1, H, G, group, m], sign(S_in k_inlier)
        "key_outlier_quant",    # bool, [1, H, G, group, m_out], sign(S_out k_outlier)
        "key_inlier_norm",      # stored dtype, inlier norm, [1, H, G, group]
        "key_outlier_norm",     # stored dtype, outlier norm, [1, H, G, group]
        "outlier_indices",      # int16 / long / uint8-if-safe, [1, H, G, K]
        "num_tokens",
        "pad_tokens",
        "original_shape",
        "original_dtype",
    ],
)


class QJLQuantizer(QuantizerBase):
    """
    K-only QJL sign-sketch reconstruction quantizer.

    Pure QJL form, when outliers_count == 0:

        quantize(k):
            stores sign(S k), ||k||

        dequantize(qx):
            k_hat = sqrt(pi/2) / m * ||k|| * S^T sign(S k)

    In row-vector implementation:

        projected = k @ S.T
        k_hat = sqrt(pi/2) / m * ||k|| * sign(projected) @ S

    Split form, when outliers_count > 0:

        k = k_inlier + k_outlier

        k_inlier_hat =
            sqrt(pi/2) / m_in * ||k_inlier|| * S_in^T sign(S_in k_inlier)

        k_outlier_hat =
            mask_outlier * [
                sqrt(pi/2) / m_out * ||k_outlier|| * S_out^T sign(S_out k_outlier)
            ]

        k_hat = k_inlier_hat + k_outlier_hat

    Notes:
        - This is a quantize -> dequantize reconstruction quantizer.
        - key_quant is stored as torch.bool, not bit-packed.
        - rot=False uses TurboQuantProd-style iid Gaussian S: [m, D].
        - rot=True uses QJLSketch-style orthogonalized projection blocks:
              P: [D, m] -> QR blocks -> S = P_rot.T: [m, D].
          This is an engineering variant, not original TurboQuantProd.
        - Norms are multiplicative scales and are not clamped.
        - Inlier and outlier branches use independent QJL projection matrices.
    """

    def __init__(
        self,
        sketch_dim: int,
        head_dim: int,
        num_kv_heads: int,
        outliers_count: int = 0,
        group_size: int = 32,
        outlier_sketch_dim: int | None = None,
        seed: int = 0,
        rot: bool = False,
        store_norm_dtype: torch.dtype = torch.float16,
        pack_indices_to_uint8_if_safe: bool = False,
    ):
        super().__init__()

        self.sketch_dim = int(sketch_dim)
        self.head_dim = int(head_dim)
        self.num_kv_heads = int(num_kv_heads)
        self.channel_size = self.head_dim * self.num_kv_heads
        self.outliers_count = int(outliers_count)
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.rot = bool(rot)
        self.store_norm_dtype = store_norm_dtype
        self.pack_indices_to_uint8_if_safe = bool(pack_indices_to_uint8_if_safe)

        if outlier_sketch_dim is None:
            self.outlier_sketch_dim = (
                self.sketch_dim if self.outliers_count > 0 else 0
            )
        else:
            self.outlier_sketch_dim = int(outlier_sketch_dim)

        self._validate_args()

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)

        self._init_projection_matrices(gen)

    def _validate_args(self) -> None:
        if self.sketch_dim <= 0:
            raise ValueError(f"sketch_dim must be positive, got {self.sketch_dim}")

        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")

        if self.num_kv_heads <= 0:
            raise ValueError(
                f"num_kv_heads must be positive, got {self.num_kv_heads}"
            )

        if self.group_size <= 0:
            raise ValueError(f"group_size must be positive, got {self.group_size}")

        if self.outliers_count < 0:
            raise ValueError(
                f"outliers_count must be non-negative, got {self.outliers_count}"
            )

        if self.outliers_count > self.head_dim:
            raise ValueError(
                f"outliers_count={self.outliers_count} cannot exceed "
                f"head_dim={self.head_dim}"
            )

        if self.outliers_count == 0:
            if self.outlier_sketch_dim != 0:
                raise ValueError(
                    f"outlier_sketch_dim should be 0 when outliers_count == 0, "
                    f"got {self.outlier_sketch_dim}"
                )
        else:
            if self.outlier_sketch_dim <= 0:
                raise ValueError(
                    f"outlier_sketch_dim must be positive when outliers_count > 0, "
                    f"got {self.outlier_sketch_dim}"
                )

    def _init_projection_matrices(self, gen: torch.Generator) -> None:
        """
        Initializes projection matrices.

        Common convention used by quantize/dequantize:
            S_in:  [m, D]
            S_out: [m_out, D]

        rot=False:
            Directly sample TurboQuantProd-style iid Gaussian S: [m, D].

        rot=True:
            Sample P: [D, m], orthogonalize in D-sized blocks, then S = P_rot.T.
        """
        if self.rot:
            proj_dir_inlier = torch.randn(
                self.head_dim,
                self.sketch_dim,
                generator=gen,
                dtype=torch.float32,
                device="cpu",
            ).contiguous()

            self.proj_dir_score_inlier = self._init_rot_dir(
                proj_dir_inlier
            ).contiguous()

            self.proj_dir_quant_inlier = (
                self.proj_dir_score_inlier.transpose(0, 1).contiguous()
            )

            if self.outliers_count > 0:
                proj_dir_outlier = torch.randn(
                    self.head_dim,
                    self.outlier_sketch_dim,
                    generator=gen,
                    dtype=torch.float32,
                    device="cpu",
                ).contiguous()

                self.proj_dir_score_outlier = self._init_rot_dir(
                    proj_dir_outlier
                ).contiguous()

                self.proj_dir_quant_outlier = (
                    self.proj_dir_score_outlier.transpose(0, 1).contiguous()
                )
            else:
                self.proj_dir_score_outlier = None
                self.proj_dir_quant_outlier = None

        else:
            # TurboQuantProd-style iid Gaussian S: [m, D].
            self.proj_dir_quant_inlier = torch.randn(
                self.sketch_dim,
                self.head_dim,
                generator=gen,
                dtype=torch.float32,
                device="cpu",
            ).contiguous()

            # Keep [D, m] score-style view for compatibility/debugging.
            self.proj_dir_score_inlier = (
                self.proj_dir_quant_inlier.transpose(0, 1).contiguous()
            )

            if self.outliers_count > 0:
                self.proj_dir_quant_outlier = torch.randn(
                    self.outlier_sketch_dim,
                    self.head_dim,
                    generator=gen,
                    dtype=torch.float32,
                    device="cpu",
                ).contiguous()

                self.proj_dir_score_outlier = (
                    self.proj_dir_quant_outlier.transpose(0, 1).contiguous()
                )
            else:
                self.proj_dir_quant_outlier = None
                self.proj_dir_score_outlier = None

        # Backward-compatible names. These are [D, m] / [D, m_out].
        self.proj_dir_inlier = self.proj_dir_score_inlier
        self.proj_dir_outlier = self.proj_dir_score_outlier

    def _init_rot_dir(self, proj_dir: torch.Tensor) -> torch.Tensor:
        """
        Orthogonalized projection blocks.

        Args:
            proj_dir: [D, m]

        Returns:
            proj_dir_score: [D, m]

        This follows the QJLSketch-style construction:
            QR each D-column block, concatenate, scale by sqrt(D).
        """
        if proj_dir is None:
            raise ValueError("proj_dir cannot be None")

        D, m = proj_dir.shape

        blocks = []
        num_chunks = (m + D - 1) // D

        for i in range(num_chunks):
            start = i * D
            end = min((i + 1) * D, m)

            q, _ = torch.linalg.qr(
                proj_dir[:, start:end],
                mode="reduced",
            )
            blocks.append(q)

        return torch.cat(blocks, dim=-1) * math.sqrt(D)

    def _proj_quant_inlier(self, device: torch.device) -> torch.Tensor:
        """
        Returns S_in: [m, D].
        """
        return self.proj_dir_quant_inlier.to(device=device, dtype=torch.float32)

    def _proj_quant_outlier(self, device: torch.device) -> torch.Tensor:
        """
        Returns S_out: [m_out, D].
        """
        if self.proj_dir_quant_outlier is None:
            raise RuntimeError("outlier projection is unavailable")

        return self.proj_dir_quant_outlier.to(device=device, dtype=torch.float32)

    def _indices_storage_dtype(self) -> torch.dtype:
        if self.pack_indices_to_uint8_if_safe and self.head_dim <= 256:
            return torch.uint8
        if self.head_dim <= 32767:
            return torch.int16
        return torch.long

    def _group_x(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """
        x: [N, H * D]

        returns:
            x_grouped: [1, H, G, group, D]
            num_tokens: N
            pad_tokens
        """
        if x.ndim != 2:
            raise ValueError(f"expected x shape [N, C], got {tuple(x.shape)}")

        if x.shape[-1] != self.channel_size:
            raise ValueError(
                f"expected channel_size={self.channel_size}, got {x.shape[-1]}"
            )

        device = x.device
        N = x.shape[0]
        pad_tokens = (-N) % self.group_size

        if pad_tokens:
            pad = torch.zeros(
                pad_tokens,
                self.channel_size,
                device=device,
                dtype=x.dtype,
            )
            x = torch.cat([x, pad], dim=0)

        N_pad = x.shape[0]
        G = N_pad // self.group_size

        x_grouped = (
            x.to(torch.float32)
            .view(N_pad, self.num_kv_heads, self.head_dim)
            .view(G, self.group_size, self.num_kv_heads, self.head_dim)
            .permute(2, 0, 1, 3)  # [H, G, group, D]
            .unsqueeze(0)         # [1, H, G, group, D]
            .contiguous()
        )

        return x_grouped, N, pad_tokens

    def _ungroup_x(
        self,
        x_grouped: torch.Tensor,
        original_shape: tuple[int, ...],
        original_dtype: torch.dtype,
        pad_tokens: int,
    ) -> torch.Tensor:
        """
        x_grouped: [1, H, G, group, D]

        returns:
            [N, H * D]
        """
        device = x_grouped.device
        _, H, G, group, D = x_grouped.shape

        x = (
            x_grouped.squeeze(0)
            .permute(1, 2, 0, 3)  # [G, group, H, D]
            .reshape(G * group, H * D)
        )

        if pad_tokens:
            x = x[:-pad_tokens]

        return x.view(original_shape).to(dtype=original_dtype, device=device)

    def _select_outliers(self, x_grouped: torch.Tensor) -> torch.Tensor:
        """
        x_grouped: [1, H, G, group, D]

        Select top-K channels per head and group using channel norm over tokens.

        returns:
            [1, H, G, K]
        """
        B, H, G, _, _ = x_grouped.shape

        if self.outliers_count == 0:
            return torch.empty(
                B,
                H,
                G,
                0,
                dtype=torch.long,
                device=x_grouped.device,
            )

        channel_norms = x_grouped.norm(dim=-2)  # [1, H, G, D]
        _, outlier_indices = channel_norms.topk(self.outliers_count, dim=-1)

        return outlier_indices

    def _make_outlier_mask(
        self,
        outlier_indices: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        outlier_indices: [1, H, G, K]

        returns:
            [1, H, G, D]
        """
        B, H, G, K = outlier_indices.shape

        mask = torch.zeros(
            B,
            H,
            G,
            self.head_dim,
            dtype=torch.bool,
            device=device,
        )

        if K > 0:
            mask.scatter_(-1, outlier_indices.long(), True)

        return mask

    @torch.no_grad()
    def quantize(self, x: torch.Tensor) -> QJLQuantizedTensor:
        """
        Quantize K.

        x:
            [N, H_kv * D]
        """
        original_shape = tuple(x.shape)
        original_dtype = x.dtype
        device = x.device

        x_grouped, N, pad_tokens = self._group_x(x)

        outlier_indices = self._select_outliers(x_grouped)
        outlier_mask = self._make_outlier_mask(outlier_indices, device)

        if self.outliers_count > 0:
            x_outlier = x_grouped * outlier_mask.unsqueeze(-2)
            x_inlier = x_grouped * (~outlier_mask).unsqueeze(-2)
        else:
            x_outlier = torch.zeros_like(x_grouped)
            x_inlier = x_grouped

        S_in = self._proj_quant_inlier(device)  # [m, D]

        key_inlier_norm = x_inlier.norm(dim=-1)

        if self.outliers_count > 0:
            key_outlier_norm = x_outlier.norm(dim=-1)
        else:
            key_outlier_norm = torch.zeros_like(key_inlier_norm)

        # projected = x @ S.T
        sketch_inlier = torch.matmul(x_inlier, S_in.transpose(0, 1))
        key_quant = sketch_inlier >= 0

        if self.outliers_count > 0:
            S_out = self._proj_quant_outlier(device)  # [m_out, D]
            sketch_outlier = torch.matmul(x_outlier, S_out.transpose(0, 1))
            key_outlier_quant = sketch_outlier >= 0
        else:
            key_outlier_quant = torch.empty(
                *key_quant.shape[:-1],
                0,
                dtype=torch.bool,
                device=device,
            )

        outlier_indices_stored = outlier_indices.to(self._indices_storage_dtype())

        return QJLQuantizedTensor(
            key_quant=key_quant,
            key_outlier_quant=key_outlier_quant,
            key_inlier_norm=key_inlier_norm.to(self.store_norm_dtype),
            key_outlier_norm=key_outlier_norm.to(self.store_norm_dtype),
            outlier_indices=outlier_indices_stored,
            num_tokens=N,
            pad_tokens=pad_tokens,
            original_shape=original_shape,
            original_dtype=original_dtype,
        )

    @torch.no_grad()
    def dequantize(self, qx: QJLQuantizedTensor) -> torch.Tensor:
        """
        Explicit QJL dequantization.

        Pure case:
            k_hat = sqrt(pi/2) / m * ||k|| * S.T sign(Sk)

        Row-vector implementation:
            k_hat = sqrt(pi/2) / m * ||k|| * sign(Sk) @ S

        Split case:
            k_hat = k_inlier_hat + k_outlier_hat

        returns:
            [N, H_kv * D]
        """
        device = qx.key_quant.device

        S_in = self._proj_quant_inlier(device)  # [m, D]

        sign_inlier = qx.key_quant.to(torch.float32).mul(2.0).sub(1.0)

        coef_inlier = math.sqrt(math.pi / 2.0) / float(self.sketch_dim)

        x_inlier_hat = (
            coef_inlier
            * qx.key_inlier_norm.to(device=device, dtype=torch.float32).unsqueeze(-1)
            * torch.matmul(sign_inlier, S_in)
        )

        if qx.key_outlier_quant.shape[-1] > 0:
            S_out = self._proj_quant_outlier(device)  # [m_out, D]

            sign_outlier = qx.key_outlier_quant.to(torch.float32).mul(2.0).sub(1.0)

            coef_outlier = math.sqrt(math.pi / 2.0) / float(self.outlier_sketch_dim)

            x_outlier_hat = (
                coef_outlier
                * qx.key_outlier_norm.to(device=device, dtype=torch.float32).unsqueeze(-1)
                * torch.matmul(sign_outlier, S_out)
            )

            outlier_mask = self._make_outlier_mask(qx.outlier_indices.long(), device)
            x_outlier_hat = x_outlier_hat * outlier_mask.unsqueeze(-2)
        else:
            x_outlier_hat = torch.zeros_like(x_inlier_hat)

        x_hat_grouped = x_inlier_hat + x_outlier_hat

        return self._ungroup_x(
            x_hat_grouped,
            original_shape=qx.original_shape,
            original_dtype=qx.original_dtype,
            pad_tokens=qx.pad_tokens,
        )

import math
from collections import namedtuple

import torch

from .lloyd_max import LloydMaxCodebook


TurboQuantMSEQuantizedTensor = namedtuple(
    "TurboQuantMSEQuantizedTensor",
    [
        "indices",          # [1, H, G, group, D]
        "norms",            # [1, H, G, group]
        "num_tokens",
        "pad_tokens",
        "original_shape",
        "original_dtype",
    ],
)


TurboQuantProdQuantizedTensor = namedtuple(
    "TurboQuantProdQuantizedTensor",
    [
        "mse_state",         # TurboQuantMSEQuantizedTensor or None when bits=1
        "qjl_signs",         # bool/int8/float, [1, H, G, group, m]
        "residual_norms",    # [1, H, G, group]
        "num_tokens",
        "pad_tokens",
        "original_shape",
        "original_dtype",
    ],
)


def generate_turboquant_rotation_matrix(
    d: int,
    seed: int,
) -> torch.Tensor:
    """
    Same logic as original TurboQuant generate_rotation_matrix(d, seed).

    Returns:
        Pi: [D, D]
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    G = torch.randn(
        d,
        d,
        generator=gen,
        dtype=torch.float32,
        device="cpu",
    )

    Q, R = torch.linalg.qr(G)

    diag_sign = torch.sign(torch.diag(R))
    diag_sign[diag_sign == 0] = 1.0

    Q = Q * diag_sign.unsqueeze(0)

    return Q.contiguous()


def generate_turboquant_qjl_matrix(
    d: int,
    m: int | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """
    Same logic as original TurboQuant generate_qjl_matrix(d, m, seed).

    Returns:
        S: [m, d], iid N(0, 1)
    """
    if m is None:
        m = d

    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))

    S = torch.randn(
        int(m),
        int(d),
        generator=gen,
        dtype=torch.float32,
        device="cpu",
    )

    return S.contiguous()


def generate_rot_qjl_matrix(
    d: int,
    m: int | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """
    QJLSketch-style orthogonalized QJL matrix.

    Steps:
        P: [D, m] iid Gaussian
        Split P into D-column chunks
        QR each chunk
        P_rot = concat(Q_chunks) * sqrt(D)
        S = P_rot.T

    Returns:
        S: [m, D]
    """
    if m is None:
        m = d

    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))

    P = torch.randn(
        int(d),
        int(m),
        generator=gen,
        dtype=torch.float32,
        device="cpu",
    ).contiguous()

    blocks = []
    num_chunks = (int(m) + int(d) - 1) // int(d)

    for i in range(num_chunks):
        start = i * int(d)
        end = min((i + 1) * int(d), int(m))

        q, _ = torch.linalg.qr(
            P[:, start:end],
            mode="reduced",
        )
        blocks.append(q)

    P_rot = torch.cat(blocks, dim=-1) * math.sqrt(float(d))

    return P_rot.transpose(0, 1).contiguous()  # [m, D]


class TurboQuantMSEQuantizer(QuantizerBase):
    """
    TurboQuant MSE reconstruction quantizer.
    """

    def __init__(
        self,
        bits: int,
        head_dim: int,
        num_kv_heads: int,
        group_size: int = 32,
        seed: int = 0,
        store_norm_dtype: torch.dtype = torch.float16,
        index_dtype: torch.dtype | None = None,
        use_exact: bool = False,
    ):
        super().__init__()

        self.bits = int(bits)
        self.head_dim = int(head_dim)
        self.num_kv_heads = int(num_kv_heads)
        self.channel_size = self.head_dim * self.num_kv_heads
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.store_norm_dtype = store_norm_dtype
        self.use_exact = bool(use_exact)

        if index_dtype is None:
            if self.bits <= 8:
                index_dtype = torch.uint8
            elif self.bits <= 15:
                index_dtype = torch.int16
            else:
                index_dtype = torch.long
        self.index_dtype = index_dtype

        self._validate_args()

        self.Pi = generate_turboquant_rotation_matrix(
            d=self.head_dim,
            seed=self.seed,
        )
        self.PiT = self.Pi.transpose(0, 1).contiguous()

        self.codebook = LloydMaxCodebook(
            d=self.head_dim,
            bits=self.bits,
            use_exact=self.use_exact,
        )
        self.centroids = self.codebook.centroids.contiguous()
        self.boundaries = self.codebook.boundaries.contiguous()

    def _validate_args(self) -> None:
        if self.bits <= 0:
            raise ValueError(f"bits must be positive, got {self.bits}")

        if self.bits > 16:
            raise ValueError(f"bits > 16 is not supported here, got {self.bits}")

        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")

        if self.num_kv_heads <= 0:
            raise ValueError(
                f"num_kv_heads must be positive, got {self.num_kv_heads}"
            )

        if self.group_size <= 0:
            raise ValueError(f"group_size must be positive, got {self.group_size}")

    def _rotation(self, device: torch.device) -> torch.Tensor:
        return self.Pi.to(device=device, dtype=torch.float32)

    def _rotation_t(self, device: torch.device) -> torch.Tensor:
        return self.PiT.to(device=device, dtype=torch.float32)

    def _centroids(self, device: torch.device) -> torch.Tensor:
        return self.centroids.to(device=device, dtype=torch.float32)

    def _group_x(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        if x.ndim != 2:
            raise ValueError(f"expected x shape [N, C], got {tuple(x.shape)}")

        if x.shape[-1] != self.channel_size:
            raise ValueError(
                f"expected channel_size={self.channel_size}, got {x.shape[-1]}"
            )

        device = x.device
        N = x.shape[0]
        pad_tokens = (-N) % self.group_size

        if pad_tokens:
            pad = torch.zeros(
                pad_tokens,
                self.channel_size,
                device=device,
                dtype=x.dtype,
            )
            x = torch.cat([x, pad], dim=0)

        N_pad = x.shape[0]
        G = N_pad // self.group_size

        x_grouped = (
            x.to(torch.float32)
            .view(N_pad, self.num_kv_heads, self.head_dim)
            .view(G, self.group_size, self.num_kv_heads, self.head_dim)
            .permute(2, 0, 1, 3)
            .unsqueeze(0)
            .contiguous()
        )

        return x_grouped, N, pad_tokens

    def _ungroup_x(
        self,
        x_grouped: torch.Tensor,
        original_shape: tuple[int, ...],
        original_dtype: torch.dtype,
        pad_tokens: int,
    ) -> torch.Tensor:
        device = x_grouped.device
        _, H, G, group, D = x_grouped.shape

        x = (
            x_grouped.squeeze(0)
            .permute(1, 2, 0, 3)
            .reshape(G * group, H * D)
        )

        if pad_tokens:
            x = x[:-pad_tokens]

        return x.view(original_shape).to(dtype=original_dtype, device=device)

    @torch.no_grad()
    def quantize(self, x: torch.Tensor) -> TurboQuantMSEQuantizedTensor:
        original_shape = tuple(x.shape)
        original_dtype = x.dtype
        device = x.device

        x_grouped, N, pad_tokens = self._group_x(x)

        norms = x_grouped.norm(dim=-1)

        x_unit = x_grouped / norms.clamp_min(1e-12).unsqueeze(-1)

        PiT = self._rotation_t(device)
        centroids = self._centroids(device)

        rotated = torch.matmul(x_unit, PiT)

        diffs = rotated.unsqueeze(-1) - centroids
        indices = diffs.abs().argmin(dim=-1).to(self.index_dtype)

        return TurboQuantMSEQuantizedTensor(
            indices=indices,
            norms=norms.to(self.store_norm_dtype),
            num_tokens=N,
            pad_tokens=pad_tokens,
            original_shape=original_shape,
            original_dtype=original_dtype,
        )

    @torch.no_grad()
    def dequantize(self, qx: TurboQuantMSEQuantizedTensor) -> torch.Tensor:
        device = qx.indices.device

        Pi = self._rotation(device)
        centroids = self._centroids(device)

        rotated_hat = centroids[qx.indices.long()]
        x_unit_hat = torch.matmul(rotated_hat, Pi)

        x_hat_grouped = (
            x_unit_hat
            * qx.norms.to(device=device, dtype=torch.float32).unsqueeze(-1)
        )

        return self._ungroup_x(
            x_hat_grouped,
            original_shape=qx.original_shape,
            original_dtype=qx.original_dtype,
            pad_tokens=qx.pad_tokens,
        )


class TurboQuantProdQuantizer(QuantizerBase):
    """
    QuantizerBase-style reconstruction version of original TurboQuantProd.

    qjl_rot=False:
        S = randn(m, D), original TurboQuantProd-style QJL.

    qjl_rot=True:
        S uses QR-block orthogonalized projection, QJLSketch-style variant.

    bits=1:
        pure QJL reconstruction.

    bits>=2:
        MSE + QJL residual reconstruction.
    """

    def __init__(
        self,
        bits: int | None = None,
        head_dim: int = 128,
        num_kv_heads: int = 1,
        mse_bits: int | None = None,
        qjl_dim: int | None = None,
        group_size: int = 32,
        seed: int = 0,
        store_norm_dtype: torch.dtype = torch.float16,
        qjl_sign_dtype: torch.dtype = torch.bool,
        use_exact: bool = False,
        qjl_rot: bool = False,
    ):
        super().__init__()

        self.head_dim = int(head_dim)
        self.num_kv_heads = int(num_kv_heads)
        self.channel_size = self.head_dim * self.num_kv_heads
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.store_norm_dtype = store_norm_dtype
        self.qjl_sign_dtype = qjl_sign_dtype
        self.use_exact = bool(use_exact)
        self.qjl_rot = bool(qjl_rot)

        if mse_bits is None:
            if bits is None:
                raise ValueError("Either bits or mse_bits must be provided.")

            self.bits = int(bits)

            if self.bits == 1:
                self.mse_bits = 0
            else:
                self.mse_bits = self.bits - 1
        else:
            self.mse_bits = int(mse_bits)

            if bits is None:
                self.bits = self.mse_bits + 1 if self.mse_bits > 0 else 1
            else:
                self.bits = int(bits)

        self.use_mse = self.mse_bits > 0
        self.qjl_dim = int(qjl_dim or self.head_dim)

        self._validate_args()

        if self.use_mse:
            self.mse = TurboQuantMSEQuantizer(
                bits=self.mse_bits,
                head_dim=self.head_dim,
                num_kv_heads=self.num_kv_heads,
                group_size=self.group_size,
                seed=self.seed,
                store_norm_dtype=self.store_norm_dtype,
                use_exact=self.use_exact,
            )
        else:
            self.mse = None

        if self.qjl_rot:
            self.S = generate_rot_qjl_matrix(
                d=self.head_dim,
                m=self.qjl_dim,
                seed=self.seed + 1,
            )
        else:
            self.S = generate_turboquant_qjl_matrix(
                d=self.head_dim,
                m=self.qjl_dim,
                seed=self.seed + 1,
            )

    def _validate_args(self) -> None:
        if self.bits <= 0:
            raise ValueError(f"bits must be positive, got {self.bits}")

        if self.mse_bits < 0:
            raise ValueError(f"mse_bits must be non-negative, got {self.mse_bits}")

        if self.bits == 1 and self.mse_bits != 0:
            raise ValueError(
                f"when bits=1, mse_bits should be 0 for pure QJL mode, "
                f"got {self.mse_bits}"
            )

        if self.bits > 1 and self.mse_bits <= 0:
            raise ValueError(
                f"when bits>1, mse_bits must be positive, got {self.mse_bits}"
            )

        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")

        if self.num_kv_heads <= 0:
            raise ValueError(
                f"num_kv_heads must be positive, got {self.num_kv_heads}"
            )

        if self.qjl_dim <= 0:
            raise ValueError(f"qjl_dim must be positive, got {self.qjl_dim}")

        if self.group_size <= 0:
            raise ValueError(f"group_size must be positive, got {self.group_size}")

        if self.qjl_sign_dtype not in (
            torch.bool,
            torch.int8,
            torch.float16,
            torch.float32,
        ):
            raise ValueError(
                "qjl_sign_dtype must be torch.bool, torch.int8, torch.float16, "
                f"or torch.float32, got {self.qjl_sign_dtype}"
            )

    def _qjl_matrix(self, device: torch.device) -> torch.Tensor:
        return self.S.to(device=device, dtype=torch.float32)

    def _group_x_no_mse(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        if x.ndim != 2:
            raise ValueError(f"expected x shape [N, C], got {tuple(x.shape)}")

        if x.shape[-1] != self.channel_size:
            raise ValueError(
                f"expected channel_size={self.channel_size}, got {x.shape[-1]}"
            )

        device = x.device
        N = x.shape[0]
        pad_tokens = (-N) % self.group_size

        if pad_tokens:
            pad = torch.zeros(
                pad_tokens,
                self.channel_size,
                device=device,
                dtype=x.dtype,
            )
            x = torch.cat([x, pad], dim=0)

        N_pad = x.shape[0]
        G = N_pad // self.group_size

        x_grouped = (
            x.to(torch.float32)
            .view(N_pad, self.num_kv_heads, self.head_dim)
            .view(G, self.group_size, self.num_kv_heads, self.head_dim)
            .permute(2, 0, 1, 3)
            .unsqueeze(0)
            .contiguous()
        )

        return x_grouped, N, pad_tokens

    def _ungroup_x_no_mse(
        self,
        x_grouped: torch.Tensor,
        original_shape: tuple[int, ...],
        original_dtype: torch.dtype,
        pad_tokens: int,
    ) -> torch.Tensor:
        device = x_grouped.device
        _, H, G, group, D = x_grouped.shape

        x = (
            x_grouped.squeeze(0)
            .permute(1, 2, 0, 3)
            .reshape(G * group, H * D)
        )

        if pad_tokens:
            x = x[:-pad_tokens]

        return x.view(original_shape).to(dtype=original_dtype, device=device)

    @torch.no_grad()
    def quantize(self, x: torch.Tensor) -> TurboQuantProdQuantizedTensor:
        original_shape = tuple(x.shape)
        original_dtype = x.dtype
        device = x.device

        x_float = x.to(device=device, dtype=torch.float32)

        if self.use_mse:
            mse_state = self.mse.quantize(x)

            x_mse_hat = self.mse.dequantize(mse_state).to(
                device=device,
                dtype=torch.float32,
            )

            residual = x_float - x_mse_hat
            residual_grouped, N, pad_tokens = self.mse._group_x(residual)
        else:
            mse_state = None
            residual = x_float
            residual_grouped, N, pad_tokens = self._group_x_no_mse(residual)

        residual_norms = residual_grouped.norm(dim=-1)

        S = self._qjl_matrix(device)

        projected = torch.matmul(residual_grouped, S.transpose(0, 1))

        if self.qjl_sign_dtype == torch.bool:
            qjl_signs = projected >= 0
        else:
            qjl_signs_float = torch.sign(projected)
            qjl_signs_float[qjl_signs_float == 0] = 1.0

            if self.qjl_sign_dtype == torch.int8:
                qjl_signs = qjl_signs_float.to(torch.int8)
            else:
                qjl_signs = qjl_signs_float.to(self.qjl_sign_dtype)

        return TurboQuantProdQuantizedTensor(
            mse_state=mse_state,
            qjl_signs=qjl_signs,
            residual_norms=residual_norms.to(self.store_norm_dtype),
            num_tokens=N,
            pad_tokens=pad_tokens,
            original_shape=original_shape,
            original_dtype=original_dtype,
        )

    @torch.no_grad()
    def dequantize(self, qx: TurboQuantProdQuantizedTensor) -> torch.Tensor:
        device = qx.qjl_signs.device

        S = self._qjl_matrix(device)

        if qx.qjl_signs.dtype == torch.bool:
            signs = qx.qjl_signs.to(torch.float32).mul(2.0).sub(1.0)
        else:
            signs = qx.qjl_signs.to(torch.float32)

        coef = math.sqrt(math.pi / 2.0) / float(self.qjl_dim)

        r_hat_grouped = (
            coef
            * qx.residual_norms.to(device=device, dtype=torch.float32).unsqueeze(-1)
            * torch.matmul(signs, S)
        )

        if self.use_mse:
            x_mse_hat = self.mse.dequantize(qx.mse_state).to(
                device=device,
                dtype=torch.float32,
            )

            r_hat = self.mse._ungroup_x(
                r_hat_grouped,
                original_shape=qx.original_shape,
                original_dtype=torch.float32,
                pad_tokens=qx.pad_tokens,
            )

            x_hat = x_mse_hat + r_hat
        else:
            x_hat = self._ungroup_x_no_mse(
                r_hat_grouped,
                original_shape=qx.original_shape,
                original_dtype=torch.float32,
                pad_tokens=qx.pad_tokens,
            )

        return x_hat.to(dtype=qx.original_dtype, device=device)