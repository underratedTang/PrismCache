#!/usr/bin/env python3
"""Analyze the structure of the linear WBT correction matrix.

The general affine correction for one KV head is

    Y ~= X W^T + b.

This experiment separates two design questions.

1. Sparse cross-channel trade-off. For each target channel, a greedy k-source
   affine predictor uses k source channels. We sweep a small set of k values
   and report both residual removal and the actual per-target side information.
   The k=1 point is exact (best single source); k>1 uses forward selection
   followed by joint least squares and is therefore a practical greedy upper
   reference, not an exact combinatorial sparse oracle. A dense fit using all
   source channels is always measured as a real experimental point; it is not
   extrapolated or synthesized.
2. Single-source structure.  With exactly one source per target, we compare
   the diagonal source, one calibration-selected fixed source, and the exact
   per-chunk best source.  All three use the same two affine scalars per target;
   only the source-selection rule differs.

The diagonal functional form (none/bias/scale/affine) is evaluated separately
by exp3_diagonal_affine_form.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np
import torch
import transformers

import methodology_shared as S


@torch.no_grad()
def _fp16_round(x: torch.Tensor) -> torch.Tensor:
    """Round side-information coefficients to IEEE FP16, then compute in FP32."""
    return x.to(torch.float16).to(torch.float32)


@torch.no_grad()
def all_single_source_sse(X: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Affine SSE for every single source using stored FP16 scale and bias."""
    X = X.float()
    target = target.float()
    x_mean = X.mean(0)
    y_mean = target.mean()
    Xc = X - x_mean
    yc = target - y_mean
    dots = Xc.T @ yc
    den = Xc.square().sum(0).clamp_min(eps)
    scale = _fp16_round(dots / den)
    bias = _fp16_round(y_mean - scale * x_mean)
    pred = X * scale.unsqueeze(0) + bias.unsqueeze(0)
    return (target.unsqueeze(1) - pred).square().sum(0)


@torch.no_grad()
def greedy_k_source_sse(
    X: torch.Tensor,
    target: torch.Tensor,
    requested_k: set[int],
    max_k: int,
    ridge: float = 1e-6,
    eps: float = 1e-10,
) -> dict[int, float]:
    """Forward-select sources, jointly refit, then evaluate stored FP16 coefficients.

    Source selection uses the current residual. At each requested degree, all
    selected scales and the intercept are rounded to FP16 before prediction and
    SSE evaluation, matching the actual side-information representation.
    """
    X = X.float()
    target = target.float()
    x_mean = X.mean(0)
    y_mean = target.mean()
    Xc = X - x_mean
    yc = target - y_mean
    d = Xc.shape[1]
    max_k = min(int(max_k), d)
    selected: list[int] = []
    available = torch.ones(d, dtype=torch.bool, device=X.device)
    residual = yc.clone()
    out: dict[int, float] = {}
    norms = Xc.square().sum(0).clamp_min(eps).sqrt()

    for step in range(1, max_k + 1):
        scores = (Xc.T @ residual).abs() / norms
        scores[~available] = -torch.inf
        src = int(scores.argmax().item())
        selected.append(src)
        available[src] = False

        A = Xc[:, selected]
        gram = A.T @ A
        rhs = A.T @ yc
        eye = torch.eye(len(selected), device=A.device, dtype=A.dtype)
        coef = torch.linalg.solve(gram + ridge * eye, rhs)
        residual = yc - A @ coef
        if step in requested_k:
            coef_fp16 = _fp16_round(coef)
            selected_tensor = torch.tensor(selected, device=X.device, dtype=torch.long)
            bias_fp16 = _fp16_round(y_mean - (x_mean[selected_tensor] * coef_fp16).sum())
            pred = X[:, selected_tensor] @ coef_fp16 + bias_fp16
            out[step] = float((target - pred).square().sum().item())
    return out


@torch.no_grad()
def dense_affine_sse(X: torch.Tensor, target: torch.Tensor, ridge: float = 1e-6) -> float:
    """Dense affine SSE using all source channels and stored FP16 coefficients."""
    X = X.float()
    target = target.float()
    x_mean = X.mean(0)
    y_mean = target.mean()
    Xc = X - x_mean
    yc = target - y_mean
    t, d = Xc.shape
    if d > t:
        eye = torch.eye(t, device=X.device, dtype=X.dtype)
        alpha = torch.linalg.solve(Xc @ Xc.T + ridge * eye, yc)
        coef = Xc.T @ alpha
    else:
        eye = torch.eye(d, device=X.device, dtype=X.dtype)
        coef = torch.linalg.solve(Xc.T @ Xc + ridge * eye, Xc.T @ yc)
    coef_fp16 = _fp16_round(coef)
    bias_fp16 = _fp16_round(y_mean - x_mean @ coef_fp16)
    pred = X @ coef_fp16 + bias_fp16
    return float((target - pred).square().sum().item())


def parse_degrees(text: str, hd: int) -> list[int]:
    vals: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        k = int(token)
        if 1 <= k <= hd and k not in vals:
            vals.append(k)
    if 1 not in vals:
        vals.insert(0, 1)
    return sorted(vals)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--base_predictor_pt", required=True)
    p.add_argument("--dataset_name", default="wikitext2")
    p.add_argument("--seqlen", type=int, default=1024)
    p.add_argument("--nsamples", type=int, default=8)
    p.add_argument("--calibration_samples", type=int, default=2)
    p.add_argument("--chunk_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--torch_dtype", default="bfloat16")
    p.add_argument("--mix_sample_channels", type=int, default=4)
    p.add_argument("--mix_chunk_stride", type=int, default=4)
    p.add_argument("--mix_layer_stride", type=int, default=2)
    p.add_argument("--source_degrees", default="1,2,4,8")
    p.add_argument("--ridge", type=float, default=1e-6)
    p.add_argument("--coefficient_bits", type=int, default=16, help="FP16 side-information width; must remain 16")
    p.add_argument("--include_dense", action="store_true", default=True, help=argparse.SUPPRESS)
    p.add_argument("--oracle_offload_to_cpu", action="store_true")
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()

    os.makedirs(a.output_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.calibration_samples < 1 or a.calibration_samples >= a.nsamples:
        raise ValueError("calibration_samples must be in [1, nsamples-1]")
    if a.coefficient_bits != 16:
        raise ValueError("Experiment 2 requires FP16 coefficients, so coefficient_bits must be 16.")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = transformers.AutoTokenizer.from_pretrained(a.model_name)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    cfg = transformers.AutoConfig.from_pretrained(a.model_name)
    cfg.use_cache = False
    nh, hd, _ = S.COMMON.infer_kv_layout(cfg)
    if a.mix_sample_channels < 1:
        raise ValueError("mix_sample_channels must be at least 1.")
    # Evenly sample target channels for fast experiments. Set this to head_dim
    # (for example, 128) in the run script when the complete experiment is needed.
    targets = np.linspace(
        0, hd - 1, min(a.mix_sample_channels, hd), dtype=int
    ).tolist()
    degrees = parse_degrees(a.source_degrees, hd)
    max_sparse_k = max(degrees)
    index_bits = math.ceil(math.log2(max(hd, 2)))

    model = transformers.AutoModelForCausalLM.from_pretrained(
        a.model_name,
        config=cfg,
        torch_dtype=S.COMMON.str_to_dtype(a.torch_dtype),
        low_cpu_mem_usage=True,
    ).to(dev).eval()
    predictor = S.COMMON.BasePredictorAdapter(
        torch.load(a.base_predictor_pt, map_location="cpu", weights_only=False)
    )
    seqs = S.COMMON.get_eval_seqs(a.dataset_name, a.nsamples, a.seqlen, tok, a.seed)

    def get_pairs(layer, oracle):
        return {
            "K": (predictor.predict_k(layer, oracle[layer - 1].k, oracle[layer - 1].v), oracle[layer].k),
            "V": (predictor.predict_v(layer, oracle[layer].k, oracle[layer - 1].k, oracle[layer - 1].v), oracle[layer].v),
        }

    # Select one fixed source per (path, layer, head, target) on calibration data.
    cal_sse = defaultdict(lambda: np.zeros(hd, dtype=np.float64))
    cal_count = defaultdict(int)
    for si, seq in enumerate(seqs[: a.calibration_samples]):
        print(f"[exp2-cal] sequence {si + 1}/{a.calibration_samples}", flush=True)
        oracle = S.COMMON.collect_oracle(model, seq, a.oracle_offload_to_cpu)
        if a.oracle_offload_to_cpu and dev == "cuda":
            oracle = [S.COMMON.LayerOracle(k=o.k.cuda(), v=o.v.cuda()) for o in oracle]
        for layer in range(1, len(oracle)):
            if (layer - 1) % max(a.mix_layer_stride, 1):
                continue
            for path, (x0, y0) in get_pairs(layer, oracle).items():
                for ci, st in enumerate(range(0, x0.shape[0], a.chunk_size)):
                    if ci % max(a.mix_chunk_stride, 1):
                        continue
                    x = x0[st : st + a.chunk_size].float()
                    y = y0[st : st + a.chunk_size].float()
                    if x.shape[0] < 2:
                        continue
                    x3 = x.view(x.shape[0], nh, hd)
                    y3 = y.view(y.shape[0], nh, hd)
                    for h in range(nh):
                        X = x3[:, h]
                        for t in targets:
                            key = (path, layer, h, int(t))
                            cal_sse[key] += all_single_source_sse(X, y3[:, h, t]).cpu().numpy()
                            cal_count[key] += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    fixed_source = {k: int(np.argmin(v)) for k, v in cal_sse.items() if cal_count[k] > 0}

    degree_acc = {
        path: {str(k): {"raw": 0.0, "err": 0.0, "count": 0} for k in degrees}
        for path in ("K", "V")
    }
    for path in ("K", "V"):
        degree_acc[path]["Dense"] = {"raw": 0.0, "err": 0.0, "count": 0}
    methods = ("Diagonal", "Global fixed", "Best-channel")
    method_acc = {
        path: {m: {"raw": 0.0, "err": 0.0, "count": 0} for m in methods}
        for path in ("K", "V")
    }

    eval_seqs = seqs[a.calibration_samples :]
    for si, seq in enumerate(eval_seqs):
        print(f"[exp2-eval] sequence {si + 1}/{len(eval_seqs)}", flush=True)
        oracle = S.COMMON.collect_oracle(model, seq, a.oracle_offload_to_cpu)
        if a.oracle_offload_to_cpu and dev == "cuda":
            oracle = [S.COMMON.LayerOracle(k=o.k.cuda(), v=o.v.cuda()) for o in oracle]
        for layer in range(1, len(oracle)):
            if (layer - 1) % max(a.mix_layer_stride, 1):
                continue
            for path, (x0, y0) in get_pairs(layer, oracle).items():
                for ci, st in enumerate(range(0, x0.shape[0], a.chunk_size)):
                    if ci % max(a.mix_chunk_stride, 1):
                        continue
                    x = x0[st : st + a.chunk_size].float()
                    y = y0[st : st + a.chunk_size].float()
                    if x.shape[0] < 2:
                        continue
                    x3 = x.view(x.shape[0], nh, hd)
                    y3 = y.view(y.shape[0], nh, hd)
                    for h in range(nh):
                        X = x3[:, h]
                        for t in targets:
                            target = y3[:, h, t]
                            raw_e = float((target - X[:, t]).square().sum().item())
                            key = (path, layer, h, int(t))
                            single_errs = all_single_source_sse(X, target)

                            vals = {
                                "Diagonal": float(single_errs[int(t)].item()),
                                "Global fixed": float(single_errs[fixed_source[key]].item()),
                                "Best-channel": float(single_errs.min().item()),
                            }
                            for method, err in vals.items():
                                q = method_acc[path][method]
                                q["raw"] += raw_e
                                q["err"] += err
                                q["count"] += 1

                            sparse = greedy_k_source_sse(
                                X,
                                target,
                                requested_k=set(degrees),
                                max_k=max_sparse_k,
                                ridge=a.ridge,
                            )
                            for k in degrees:
                                q = degree_acc[path][str(k)]
                                q["raw"] += raw_e
                                q["err"] += sparse[k]
                                q["count"] += 1
                            q = degree_acc[path]["Dense"]
                            q["raw"] += raw_e
                            q["err"] += dense_affine_sse(X, target, ridge=a.ridge)
                            q["count"] += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    degree_rows: list[dict] = []
    method_rows: list[dict] = []
    summary: dict[str, dict] = {}
    for path in ("K", "V"):
        path_degree = []
        for degree in [str(k) for k in degrees] + ["Dense"]:
            q = degree_acc[path][degree]
            k_num = hd if degree == "Dense" else int(degree)
            row = {
                "path": path,
                "degree": degree,
                "source_count": k_num,
                "wbt_residual_removed": 1.0 - q["err"] / max(q["raw"], 1e-12),
                "coefficient_scalars_per_target_chunk": k_num + 1,
                "source_index_bits_per_target_chunk": 0 if degree == "Dense" else k_num * index_bits,
                "side_information_bits_per_target_chunk": (
                    (k_num + 1) * a.coefficient_bits
                    + (0 if degree == "Dense" else k_num * index_bits)
                ),
                "selection": "dense ridge least squares" if degree == "Dense" else ("exact" if k_num == 1 else "greedy forward"),
            }
            degree_rows.append(row)
            path_degree.append(row)

        path_methods = []
        for method in methods:
            q = method_acc[path][method]
            row = {
                "path": path,
                "method": method,
                "wbt_residual_removed": 1.0 - q["err"] / max(q["raw"], 1e-12),
                "affine_coefficient_scalars_per_target_chunk": 2,
                "source_index_bits_per_target_chunk": index_bits if method == "Best-channel" else 0,
                "source_mapping_scope": (
                    "implicit self" if method == "Diagonal" else
                    "model-level calibration map" if method == "Global fixed" else
                    "per-target per-chunk"
                ),
            }
            method_rows.append(row)
            path_methods.append(row)
        summary[path] = {"degree_sweep": path_degree, "single_source_methods": path_methods}

    payload = {
        "config": vars(a),
        "kv_layout": {"num_kv_heads": nh, "head_dim": hd},
        "definitions": {
            "degree_sweep": "target channels selected by mix_sample_channels; set it to head_dim for the complete sweep; k=1 exact best source; k>1 greedy forward-selected sources with joint affine refit; Dense is a measured all-source ridge fit; every scale and bias is rounded to FP16 before residual evaluation",
            "diagonal": "source is the target channel",
            "calibrated": "one source selected from calibration data, self allowed; coefficients refit per chunk",
            "best_channel": "exact per-target per-chunk best single source, self allowed",
            "efficiency": "E_k = R_k / S_k, without Dense normalization or percentage scaling",
            "coefficient_precision": "all affine side-information coefficients and biases are stored and evaluated as FP16",
        },
        "summary": summary,
    }
    with open(os.path.join(a.output_dir, "cross_channel_structure.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    def write_csv(name: str, rows: list[dict]) -> None:
        with open(os.path.join(a.output_dir, name), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("cross_channel_degree.csv", degree_rows)
    write_csv("cross_channel_methods.csv", method_rows)
    print("Saved to", a.output_dir)


if __name__ == "__main__":
    main()
