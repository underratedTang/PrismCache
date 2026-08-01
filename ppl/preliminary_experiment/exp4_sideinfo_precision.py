#!/usr/bin/env python3
"""Precision sweep for diagonal-affine side information.

The affine structure and quantizer family are fixed. Both a and b are encoded
with group-wise asymmetric min--max quantization. This experiment only varies
the payload precision: INT2/INT3/INT4/INT8, with FP16 as an upper bound.

All rates include payload and per-group FP16 scale + FP16 minimum metadata.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import transformers

import methodology_shared as S


@torch.no_grad()
def qdq_asymmetric_vector(x: torch.Tensor, bits: int, group_size: int, metadata_bits: int):
    if bits not in {2, 3, 4, 8}:
        raise ValueError(f"unsupported asymmetric payload precision: {bits}")
    if metadata_bits not in {16, 32}:
        raise ValueError("metadata_bits must be 16 or 32")
    flat = x.float().contiguous().reshape(-1)
    g = flat.numel() if group_size <= 0 else int(group_size)
    qmax = (1 << bits) - 1
    chunks = []
    ngroups = 0
    for st in range(0, flat.numel(), g):
        v = flat[st:st + g]
        vmin = v.amin()
        vmax = v.amax()
        span = vmax - vmin
        if float(span) < 1e-12:
            dq = torch.full_like(v, vmin)
        else:
            scale = span / qmax
            q = torch.round((v - vmin) / scale).clamp(0, qmax)
            dq = q * scale + vmin
        chunks.append(dq)
        ngroups += 1
    bits_total = flat.numel() * bits + ngroups * 2 * metadata_bits
    return torch.cat(chunks).reshape_as(x), bits_total


@torch.no_grad()
def quantize_affine(a, b, setting: str, group_size: int, metadata_bits: int):
    setting = setting.lower()
    if setting == "fp16":
        return a.half().float(), b.half().float(), (a.numel() + b.numel()) * 16
    if not setting.startswith("int"):
        raise ValueError(setting)
    bits = int(setting[3:])
    aq, ba = qdq_asymmetric_vector(a, bits, group_size, metadata_bits)
    bq, bb = qdq_asymmetric_vector(b, bits, group_size, metadata_bits)
    return aq, bq, ba + bb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--base_predictor_pt", required=True)
    p.add_argument("--dataset_name", default="wikitext2")
    p.add_argument("--seqlen", type=int, default=1024)
    p.add_argument("--nsamples", type=int, default=8)
    p.add_argument("--chunk_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--torch_dtype", default="bfloat16")
    p.add_argument("--precisions", default="int2,int3,int4,int8,fp16")
    p.add_argument("--group_size", type=int, default=64)
    p.add_argument("--metadata_bits", type=int, default=16, choices=[16, 32])
    p.add_argument("--oracle_offload_to_cpu", action="store_true")
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()

    precisions = [x.strip().lower() for x in a.precisions.split(",") if x.strip()]
    allowed = {"int2", "int3", "int4", "int8", "fp16"}
    if not precisions or any(x not in allowed for x in precisions):
        raise ValueError(f"precisions must be a subset of {sorted(allowed)}")

    os.makedirs(a.output_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tok = transformers.AutoTokenizer.from_pretrained(a.model_name)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    cfg = transformers.AutoConfig.from_pretrained(a.model_name)
    cfg.use_cache = False
    model = transformers.AutoModelForCausalLM.from_pretrained(
        a.model_name, config=cfg, torch_dtype=S.COMMON.str_to_dtype(a.torch_dtype),
        low_cpu_mem_usage=True,
    ).to(dev).eval()
    predictor = S.COMMON.BasePredictorAdapter(
        torch.load(a.base_predictor_pt, map_location="cpu", weights_only=False)
    )
    seqs = S.COMMON.get_eval_seqs(a.dataset_name, a.nsamples, a.seqlen, tok, a.seed)

    agg: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(lambda: {
        "wbt_energy": 0.0, "corrected_error": 0.0, "fp16_error": 0.0,
        "bits": 0.0, "channels": 0.0, "chunks": 0.0,
    })
    layer_agg = defaultdict(lambda: {"wbt_energy": 0.0, "corrected_error": 0.0, "fp16_error": 0.0, "chunks": 0.0})

    for si, seq in enumerate(seqs):
        print(f"[asymmetric-precision] sequence {si+1}/{len(seqs)}", flush=True)
        oracle = S.COMMON.collect_oracle(model, seq, a.oracle_offload_to_cpu)
        if a.oracle_offload_to_cpu and dev == "cuda":
            oracle = [S.COMMON.LayerOracle(k=o.k.cuda(), v=o.v.cuda()) for o in oracle]
        for layer in range(1, len(oracle)):
            pairs = {
                "K": (predictor.predict_k(layer, oracle[layer-1].k, oracle[layer-1].v), oracle[layer].k),
                "V": (predictor.predict_v(layer, oracle[layer].k, oracle[layer-1].k, oracle[layer-1].v), oracle[layer].v),
            }
            for path, (x0, y0) in pairs.items():
                for st in range(0, x0.shape[0], a.chunk_size):
                    x = x0[st:st+a.chunk_size].float()
                    y = y0[st:st+a.chunk_size].float()
                    if x.shape[0] < 2:
                        continue
                    wbt_energy = (y-x).square().sum().item()
                    if wbt_energy <= 1e-12:
                        continue
                    aa, bb = S.COMMON.fit_affine(x, y)
                    af, bf, _ = quantize_affine(aa, bb, "fp16", a.group_size, a.metadata_bits)
                    fp16_err = (y - (x*af + bf)).square().sum().item()
                    d = int(x.shape[-1])
                    for setting in precisions:
                        aq, bq, side_bits = quantize_affine(aa, bb, setting, a.group_size, a.metadata_bits)
                        err = (y - (x*aq + bq)).square().sum().item()
                        z = agg[(path, setting)]
                        z["wbt_energy"] += wbt_energy
                        z["corrected_error"] += err
                        z["fp16_error"] += fp16_err
                        z["bits"] += side_bits
                        z["channels"] += d
                        z["chunks"] += 1
                        zl = layer_agg[(layer, path, setting)]
                        zl["wbt_energy"] += wbt_energy
                        zl["corrected_error"] += err
                        zl["fp16_error"] += fp16_err
                        zl["chunks"] += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def make_row(path, setting, z):
        removed = 1.0 - z["corrected_error"] / max(z["wbt_energy"], 1e-12)
        fp16_removed = 1.0 - z["fp16_error"] / max(z["wbt_energy"], 1e-12)
        retained = removed / max(fp16_removed, 1e-12)
        bpc = z.get("bits", 0.0) / max(z.get("channels", 1.0), 1.0)
        return {
            "path": path, "precision": setting,
            "payload_bits": 16 if setting == "fp16" else int(setting[3:]),
            "quantizer": "fp16" if setting == "fp16" else "groupwise_asymmetric_minmax",
            "group_size": 0 if setting == "fp16" else a.group_size,
            "metadata_bits_per_value": 0 if setting == "fp16" else a.metadata_bits,
            "wbt_residual_removed": removed,
            "fp16_wbt_residual_removed": fp16_removed,
            "retained_fp16_gain": retained,
            "side_bits_per_channel_per_chunk": bpc,
            "side_bits_per_cache_scalar": bpc / a.chunk_size,
            "num_chunks": int(z["chunks"]),
        }

    rows = [make_row(path, setting, z) for (path, setting), z in agg.items()]
    order = {q: i for i, q in enumerate(precisions)}
    rows.sort(key=lambda r: (r["path"], order[r["precision"]]))

    layer_rows = []
    for (layer, path, setting), z in layer_agg.items():
        removed = 1.0 - z["corrected_error"] / max(z["wbt_energy"], 1e-12)
        fp16_removed = 1.0 - z["fp16_error"] / max(z["wbt_energy"], 1e-12)
        layer_rows.append({
            "layer": layer, "path": path, "precision": setting,
            "wbt_residual_removed": removed,
            "fp16_wbt_residual_removed": fp16_removed,
            "retained_fp16_gain": removed / max(fp16_removed, 1e-12),
            "num_chunks": int(z["chunks"]),
        })
    layer_rows.sort(key=lambda r: (r["layer"], r["path"], order[r["precision"]]))

    with open(os.path.join(a.output_dir, "precision_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.output_dir, "precision_sweep_layerwise.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(layer_rows[0])); w.writeheader(); w.writerows(layer_rows)
    with open(os.path.join(a.output_dir, "precision_sweep.json"), "w") as f:
        json.dump({
            "config": vars(a),
            "rate_accounting": "For each of a and b: payload + one FP metadata scale + one FP metadata minimum per channel group; FP16 stores both vectors directly.",
            "results": rows,
        }, f, indent=2)

    S.set_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55))
    xs = np.arange(len(precisions))
    for path, marker, linestyle in [("K", "o", "-"), ("V", "s", "--")]:
        by = {r["precision"]: r for r in rows if r["path"] == path}
        axes[0].plot(xs, [100*by[q]["retained_fp16_gain"] for q in precisions], marker=marker, linestyle=linestyle, label=path)
    axes[0].set_xticks(xs, [q.upper() for q in precisions])
    axes[0].set_ylabel("Retained FP16 DiagAffine gain (%)")
    axes[0].set_title("Correction quality")
    axes[0].grid(True)
    axes[0].legend(frameon=False)

    # Rate is identical for K and V under the fixed format.
    by = {r["precision"]: r for r in rows if r["path"] == "K"}
    axes[1].plot(xs, [by[q]["side_bits_per_cache_scalar"] for q in precisions], marker="o")
    axes[1].set_xticks(xs, [q.upper() for q in precisions])
    axes[1].set_ylabel("Side bits / cache scalar / path")
    axes[1].set_title("Stored rate including metadata")
    axes[1].grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(a.output_dir, "precision_sweep.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(a.output_dir, "precision_sweep.png"), dpi=300, bbox_inches="tight")
    print("Saved to", a.output_dir)


if __name__ == "__main__":
    main()
