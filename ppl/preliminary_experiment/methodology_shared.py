#!/usr/bin/env python3
"""Shared utilities for the Methodology preliminary experiments.

Structural experiments use full-precision fitted correction parameters.
Side-information experiments use group-wise asymmetric min--max quantization.
"""
from __future__ import annotations

import importlib.util
import math
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch


def load_common():
    p = Path(__file__).resolve().parent / "methodology_model_utils.py"
    spec = importlib.util.spec_from_file_location("prelim_common", str(p))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


COMMON = load_common()


def parse_int_list(s: str) -> List[int]:
    out = sorted(set(int(x.strip()) for x in str(s).split(",") if x.strip()))
    if not out:
        raise ValueError("Expected a non-empty integer list")
    return out


def parse_higgs_configs(s: str) -> List[Tuple[int, int]]:
    """Parse e.g. '4:4,4:16,4:64,2:16' into [(4,4), ...]."""
    out = []
    for item in str(s).split(","):
        item = item.strip()
        if not item:
            continue
        try:
            d, n = item.split(":", 1)
            d, n = int(d), int(n)
        except Exception as exc:
            raise ValueError(f"Invalid HIGGS config {item!r}; expected D:N") from exc
        if d <= 0 or n <= 1:
            raise ValueError(f"Invalid HIGGS config {item!r}")
        out.append((d, n))
    if not out:
        raise ValueError("Expected at least one HIGGS D:N configuration")
    return out


def canonical_side_dtype(s: str) -> str:
    s = str(s).lower()
    if s == "in4":
        s = "int4"
    if s not in {"int2", "int3", "int4", "int8", "fp16"}:
        raise ValueError(s)
    return s


def side_value_bits(mode: str) -> int:
    return {"int2": 2, "int3": 3, "int4": 4, "int8": 8, "fp16": 16}[canonical_side_dtype(mode)]


@torch.no_grad()
def qdq_side_vector(
    x: torch.Tensor,
    mode: str,
    group_size: int = 0,
    scale_bits: int = 16,
) -> Tuple[torch.Tensor, int]:
    """Quantize/dequantize one 1-D side-parameter vector.

    Integer modes use zero-centered group-wise quantization. ``int3`` uses seven signed symmetric levels and is accounted as a packed 3-bit payload. ``int2`` is a
    ternary {-s, 0, +s} quantizer stored with a 2-bit payload (one code unused),
    which is the most stable simple 2-bit baseline for parameters centered near
    zero. ``group_size <= 0`` uses one scale for the full vector. Returned bits
    include the stored group scales, whose precision is controlled by
    ``scale_bits`` (16 or 32).
    """
    mode = canonical_side_dtype(mode)
    if scale_bits not in {16, 32}:
        raise ValueError(f"scale_bits must be 16 or 32, got {scale_bits}")
    x = x.float().contiguous().reshape(-1)
    if mode == "fp16":
        return x.half().float(), x.numel() * 16
    g = x.numel() if int(group_size) <= 0 else int(group_size)
    chunks, nscales = [], 0
    for st in range(0, x.numel(), g):
        v = x[st:st + g]
        vmax = v.abs().amax().clamp_min(1e-8)
        if mode == "int8":
            qmax, qmin, value_bits = 127, -127, 8
            scale = vmax / qmax
            q = torch.round(v / scale).clamp(qmin, qmax)
        elif mode == "int4":
            qmax, qmin, value_bits = 7, -7, 4
            scale = vmax / qmax
            q = torch.round(v / scale).clamp(qmin, qmax)
        elif mode == "int3":
            # Signed symmetric 3-bit quantization with seven used levels
            # {-3,-2,-1,0,1,2,3}; one packed code is unused.
            qmax, qmin, value_bits = 3, -3, 3
            scale = vmax / qmax
            q = torch.round(v / scale).clamp(qmin, qmax)
        else:  # int2: ternary payload {-1, 0, +1}, stored in two bits.
            value_bits = 2
            scale = vmax
            q = torch.where(v > 0.5 * scale, torch.ones_like(v),
                            torch.where(v < -0.5 * scale, -torch.ones_like(v), torch.zeros_like(v)))
        chunks.append(q * scale)
        nscales += 1
    return torch.cat(chunks, dim=0), x.numel() * value_bits + nscales * scale_bits


@torch.no_grad()
def quantize_params(params, side_dtype, group_size: int = 0, scale_bits: int = 16):
    qparams, bits = [], 0
    for p in params:
        q, b = qdq_side_vector(p, side_dtype, group_size=group_size, scale_bits=scale_bits)
        qparams.append(q.reshape_as(p))
        bits += b
    return qparams, bits


@torch.no_grad()
def fit_bias(x: torch.Tensor, y: torch.Tensor):
    return (y.float() - x.float()).mean(dim=0)


@torch.no_grad()
def fit_scale(x: torch.Tensor, y: torch.Tensor, eps=1e-12):
    return (x.float() * y.float()).sum(0) / x.float().square().sum(0).clamp_min(eps)


def canonical_scale_representation(s: str) -> str:
    s = str(s).lower()
    if s not in {"direct", "delta"}:
        raise ValueError(f"Unknown scale representation: {s}")
    return s


@torch.no_grad()
def quantize_scale(a: torch.Tensor, side_dtype: str, representation: str = "delta", group_size: int = 0, scale_bits: int = 16):
    """Quantize affine scale either directly or around the identity.

    direct: a_hat = Q(a)
    delta:  a_hat = 1 + Q(a - 1)
    """
    representation = canonical_scale_representation(representation)
    payload = a if representation == "direct" else (a - 1.0)
    (pq,), bits = quantize_params((payload,), side_dtype, group_size=group_size, scale_bits=scale_bits)
    aq = pq if representation == "direct" else (1.0 + pq)
    return aq, bits


@torch.no_grad()
def bias_core(x, y, side_dtype, side_group_size: int = 0, side_scale_bits: int = 16):
    b = fit_bias(x.float(), y.float())
    (bq,), bits_b = quantize_params((b,), side_dtype, group_size=side_group_size, scale_bits=side_scale_bits)
    return x.float() + bq, bits_b


@torch.no_grad()
def affine_core(
    x, y, side_dtype, scale_representation: str = "delta",
    side_group_size: int = 0, refit_bias_after_scale_quantization: bool = False,
    scale_dtype: str | None = None, bias_dtype: str | None = None,
    side_scale_bits: int = 16,
):
    """Fit and quantize diagonal affine correction.

    When ``refit_bias_after_scale_quantization`` is enabled, the encoder first
    quantizes the scale and then refits the bias against the quantized scale.
    This preserves the affine coupling under low-bit side quantization.
    """
    scale_dtype = scale_dtype or side_dtype
    bias_dtype = bias_dtype or side_dtype
    a, b = COMMON.fit_affine(x.float(), y.float())
    aq, bits_a = quantize_scale(a, scale_dtype, scale_representation, side_group_size, side_scale_bits)
    if refit_bias_after_scale_quantization:
        b = (y.float() - x.float() * aq).mean(dim=0)
    (bq,), bits_b = quantize_params((b,), bias_dtype, group_size=side_group_size, scale_bits=side_scale_bits)
    return x.float() * aq + bq, bits_a + bits_b


@torch.no_grad()
def structured_core(
    x, y, correction: str, side_dtype: str, scale_representation: str = "delta",
    side_group_size: int = 0, refit_bias_after_scale_quantization: bool = False,
    side_scale_bits: int = 16,
):
    correction = str(correction).lower()
    if correction == "none":
        return x.float(), 0
    if correction == "bias":
        return bias_core(x, y, side_dtype, side_group_size, side_scale_bits)
    if correction == "affine":
        return affine_core(
            x, y, side_dtype, scale_representation, side_group_size,
            refit_bias_after_scale_quantization=refit_bias_after_scale_quantization,
            side_scale_bits=side_scale_bits,
        )
    raise ValueError(f"Unknown structured correction: {correction}")


@torch.no_grad()
def correction_family(x, y, side_dtype, scale_representation: str = "delta", side_group_size: int = 0, side_scale_bits: int = 16):
    """Quantized None/Bias/Scale/Affine results for Figure 2(a).

    Bias, Scale, and both Affine parameters use the same side dtype and scale
    granularity. Scale can be represented directly or as delta from identity.
    """
    raw_energy = (y.float() - x.float()).square().sum().item()
    D = x.shape[-1]
    rows = [("None", 0.0, 0.0)]

    b = fit_bias(x, y)
    (bq,), bits = quantize_params((b,), side_dtype, group_size=side_group_size, scale_bits=side_scale_bits)
    pred = x.float() + bq
    rows.append(("Bias", bits / D, 1.0 - (y - pred).square().sum().item() / max(raw_energy, 1e-12)))

    a = fit_scale(x, y)
    aq, bits = quantize_scale(a, side_dtype, scale_representation, side_group_size, side_scale_bits)
    pred = x.float() * aq
    rows.append(("Scale", bits / D, 1.0 - (y - pred).square().sum().item() / max(raw_energy, 1e-12)))

    a, b = COMMON.fit_affine(x.float(), y.float())
    aq, bits_a = quantize_scale(a, side_dtype, scale_representation, side_group_size, side_scale_bits)
    (bq,), bits_b = quantize_params((b,), side_dtype, group_size=side_group_size, scale_bits=side_scale_bits)
    pred = x.float() * aq + bq
    rows.append(("Affine", (bits_a + bits_b) / D, 1.0 - (y - pred).square().sum().item() / max(raw_energy, 1e-12)))
    return rows

def centered(x):
    x = x.float()
    return x - x.mean(0, keepdim=True)


@torch.no_grad()
def sparse_mixing_curve(
    x: torch.Tensor,
    y: torch.Tensor,
    affine_pred: torch.Tensor,
    num_heads: int,
    head_dim: int,
    sampled_targets: List[int],
    kmax: int,
    side_dtype: str,
    eps: float = 1e-8,
):
    """Fit quantized head-local OMP additions on top of diagonal affine.

    Returns per-k aggregate raw WBT energy and post-correction error for the
    sampled target channels. Coefficients are quantized with ``side_dtype``.
    Source indices are explicitly counted. The affine parameter rate is added
    separately by the caller because it is shared by all target channels.
    """
    T = x.shape[0]
    x3 = x.float().view(T, num_heads, head_dim)
    y3 = y.float().view(T, num_heads, head_dim)
    a3 = affine_pred.float().view(T, num_heads, head_dim)
    raw_sum = np.zeros(kmax, dtype=np.float64)
    err_sum = np.zeros(kmax, dtype=np.float64)
    mix_bits_sum = np.zeros(kmax, dtype=np.float64)
    target_count = np.zeros(kmax, dtype=np.int64)
    top1 = []
    index_bits = math.ceil(math.log2(max(head_dim - 1, 2)))

    for h in range(num_heads):
        X = centered(x3[:, h])
        for target in sampled_targets:
            target = int(target)
            raw = y3[:, h, target] - x3[:, h, target]
            residual = y3[:, h, target] - a3[:, h, target]
            raw_energy = raw.square().sum().item()
            selected = []
            pred_mix = torch.zeros_like(residual)
            for step in range(kmax):
                rem = residual - pred_mix
                scores = (X.T @ rem).abs()
                scores[target] = -1
                if selected:
                    scores[selected] = -1
                idx = int(scores.argmax().item())
                selected.append(idx)
                if step == 0:
                    top1.append((h, target, idx))

                A = X[:, selected]
                gram = A.T @ A + eps * torch.eye(len(selected), device=x.device)
                coef = torch.linalg.solve(gram, A.T @ residual)
                coef_q, coef_bits = qdq_side_vector(coef, side_dtype)
                pred_mix = A @ coef_q

                raw_sum[step] += raw_energy
                err_sum[step] += (residual - pred_mix).square().sum().item()
                # One coefficient vector scale is included in coef_bits.
                mix_bits_sum[step] += coef_bits + len(selected) * index_bits
                target_count[step] += 1

    return {
        "raw_energy": raw_sum,
        "error": err_sum,
        "mix_bits": mix_bits_sum,
        "target_count": target_count,
        "top1": top1,
        "index_bits": index_bits,
    }


def normalized_entropy(counter: Counter, support: int) -> float:
    n = sum(counter.values())
    if n <= 0 or support <= 1:
        return 0.0
    p = np.asarray(list(counter.values()), dtype=np.float64) / n
    return float(-(p * np.log2(p)).sum() / math.log2(support))


def validate_higgs_configs(configs):
    """Fail early with the exact missing D:N grids and available choices."""
    try:
        from aquakv.edenn import GRIDS
    except Exception as exc:
        raise RuntimeError("Could not import aquakv.edenn.GRIDS") from exc
    missing = [(int(d), int(n)) for d, n in configs if int(d) not in GRIDS or int(n) not in GRIDS[int(d)]]
    if missing:
        available = {int(d): sorted(int(n) for n in table.keys()) for d, table in GRIDS.items()}
        lines = [f"Missing HIGGS/EDENN grids: {missing}", "Available grids:"]
        lines += [f"  D={d}: N={ns}" for d, ns in sorted(available.items())]
        lines.append("Generate the missing grids or edit HIGGS_CONFIGS in the shell script.")
        raise ValueError("\n".join(lines))


@torch.no_grad()
def residual_qdq_and_bits(
    x: torch.Tensor,
    codec: str,
    cfg,
    *,
    higgs_d: int | None = None,
    higgs_n: int | None = None,
    higgs_groupsize: int = 1024,
    uniform_bits: int | None = None,
    scale_bits: int = 16,
):
    """Quantize/dequantize a residual and count its compressed-stream bits.

    For HIGGS, code bits are counted from the number of emitted indices and
    ``ceil(log2(N))``; scale metadata is counted from the emitted scale tensor.
    This avoids incorrectly treating PyTorch's in-memory integer dtype as the
    serialized bitstream width.
    """
    codec = codec.lower()
    if codec == "higgs":
        if higgs_d is None or higgs_n is None:
            raise ValueError("HIGGS requires higgs_d and higgs_n")
        q = COMMON.make_quantizer("higgs", cfg, higgs_d, higgs_n, higgs_groupsize, 8, torch.float16)
        orig = x.device
        xq = x.float().contiguous().to("cuda")
        packed = q.quantize(xq)
        out = q.dequantize(packed).to(orig).float().contiguous()
        code_bits = int(packed.idx.numel()) * int(math.ceil(math.log2(higgs_n)))
        metadata_bits = int(packed.scales.numel()) * int(scale_bits)
        return out, code_bits + metadata_bits, {
            "codec": "higgs", "d": higgs_d, "n": higgs_n,
            "nominal_code_bpe": math.log2(higgs_n) / higgs_d,
            "code_bits": code_bits, "metadata_bits": metadata_bits,
        }
    if codec == "uniform":
        if uniform_bits is None or uniform_bits < 2:
            raise ValueError("Uniform quantization requires integer bits >= 2")
        x = x.float()
        qmax = (1 << (uniform_bits - 1)) - 1
        scale = (x.abs().amax(dim=-1, keepdim=True) / float(qmax)).clamp_min(1e-8)
        qi = torch.round(x / scale).clamp(-qmax, qmax)
        code_bits = x.numel() * uniform_bits
        metadata_bits = scale.numel() * scale_bits
        return qi * scale, int(code_bits + metadata_bits), {
            "codec": "uniform", "bits": uniform_bits,
            "nominal_code_bpe": float(uniform_bits),
            "code_bits": int(code_bits), "metadata_bits": int(metadata_bits),
        }
    raise ValueError(f"Unknown residual codec: {codec}")


def set_ieee_style():
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "font.size": 9.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.2,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.22,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
