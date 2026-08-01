#!/usr/bin/env python3
"""Figure 2(c): are diagonal side-information bits worthwhile?

Residual-only and diagonal-affine + residual are evaluated with the same
compressed-stream bit accounting. Affine a and b use group-wise asymmetric
min--max quantization with per-group scale and minimum metadata. HIGGS D:N configurations provide low-rate
operating points; the x-axis is total stored bits per KV scalar, not the
residual quantizer's nominal bit width.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import transformers

import methodology_shared as S



@torch.no_grad()
def qdq_asymmetric_vector(x, side_dtype: str, group_size: int, metadata_bits: int):
    mode = str(side_dtype).lower()
    if mode == "fp16":
        flat = x.float().contiguous().reshape(-1)
        return flat.half().float().reshape_as(x), flat.numel() * 16
    if mode not in {"int2", "int3", "int4", "int8"}:
        raise ValueError(mode)
    bits = int(mode[3:])
    flat = x.float().contiguous().reshape(-1)
    g = flat.numel() if int(group_size) <= 0 else int(group_size)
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
    return torch.cat(chunks).reshape_as(x), flat.numel() * bits + ngroups * 2 * metadata_bits


@torch.no_grad()
def asymmetric_structured_core(x, y, correction: str, side_dtype: str, group_size: int, metadata_bits: int):
    correction = str(correction).lower()
    if correction == "none":
        return x.float(), 0
    if correction == "bias":
        b = S.fit_bias(x, y)
        bq, bits = qdq_asymmetric_vector(b, side_dtype, group_size, metadata_bits)
        return x.float() + bq, bits
    if correction == "affine":
        aa, bb = S.COMMON.fit_affine(x.float(), y.float())
        aq, bits_a = qdq_asymmetric_vector(aa, side_dtype, group_size, metadata_bits)
        bq, bits_b = qdq_asymmetric_vector(bb, side_dtype, group_size, metadata_bits)
        return x.float() * aq + bq, bits_a + bits_b
    raise ValueError(f"Unknown correction: {correction}")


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
    p.add_argument("--side_dtype", default="int4", choices=["int2", "int3", "int4", "int8", "fp16"])
    p.add_argument("--side_quantizer", default="asymmetric_minmax", choices=["asymmetric_minmax"])
    p.add_argument("--side_group_size", type=int, default=64, help="0=tensor-wise; otherwise channels per side scale")
    p.add_argument("--side_scale_bits", type=int, default=16, choices=[16, 32])
    p.add_argument("--k_correction", default="affine", choices=["none", "bias", "affine"])
    p.add_argument("--v_correction", default="affine", choices=["none", "bias", "affine"])
    p.add_argument("--residual_codec", default="higgs", choices=["higgs", "uniform"])
    p.add_argument("--higgs_configs", default="4:4,4:8,4:16,4:32,4:64,2:16")
    p.add_argument("--higgs_hadamard_groupsize", type=int, default=1024)
    p.add_argument("--uniform_bits", default="2,3,4")
    p.add_argument("--residual_scale_bits", type=int, default=16, choices=[16, 32])
    p.add_argument("--oracle_offload_to_cpu", action="store_true")
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()

    os.makedirs(a.output_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.residual_codec == "higgs" and dev != "cuda":
        raise RuntimeError("HIGGS evaluation requires CUDA")

    if a.residual_codec == "higgs":
        configs = [{"d": d, "n": n, "nominal_bits_per_scalar": float(np.log2(n) / d), "label": f"HIGGS {np.log2(n)/d:g}b (D={d}, N={n})"} for d, n in S.parse_higgs_configs(a.higgs_configs)]
        S.validate_higgs_configs([(c["d"], c["n"]) for c in configs])
    else:
        configs = [{"bits": b, "label": f"Uniform {b}-bit"} for b in S.parse_int_list(a.uniform_bits)]

    tok = transformers.AutoTokenizer.from_pretrained(a.model_name)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    cfg = transformers.AutoConfig.from_pretrained(a.model_name)
    cfg.use_cache = False
    model = transformers.AutoModelForCausalLM.from_pretrained(
        a.model_name,
        config=cfg,
        torch_dtype=S.COMMON.str_to_dtype(a.torch_dtype),
        low_cpu_mem_usage=True,
    ).to(dev).eval()
    pred = S.COMMON.BasePredictorAdapter(torch.load(a.base_predictor_pt, map_location="cpu", weights_only=False))
    seqs = S.COMMON.get_eval_seqs(a.dataset_name, a.nsamples, a.seqlen, tok, a.seed)

    rd = {
        path: {
            mode: [{"err": 0.0, "signal": 0.0, "res_bits": 0, "side_bits": 0, "elements": 0, "codec_meta": None} for _ in configs]
            for mode in ("residual_only", "structured_residual")
        }
        for path in ("K", "V")
    }

    for si, seq in enumerate(seqs):
        print(f"[2c] sequence {si + 1}/{len(seqs)}", flush=True)
        oracle = S.COMMON.collect_oracle(model, seq, a.oracle_offload_to_cpu)
        if a.oracle_offload_to_cpu and dev == "cuda":
            oracle = [S.COMMON.LayerOracle(k=o.k.cuda(), v=o.v.cuda()) for o in oracle]

        for layer in range(1, len(oracle)):
            pairs = {
                "K": (pred.predict_k(layer, oracle[layer - 1].k, oracle[layer - 1].v), oracle[layer].k),
                "V": (pred.predict_v(layer, oracle[layer].k, oracle[layer - 1].k, oracle[layer - 1].v), oracle[layer].v),
            }
            for path, (x0, y0) in pairs.items():
                for st in range(0, x0.shape[0], a.chunk_size):
                    x = x0[st:st + a.chunk_size].float()
                    y = y0[st:st + a.chunk_size].float()
                    if x.numel() == 0:
                        continue
                    raw = y - x
                    correction = a.k_correction if path == "K" else a.v_correction
                    structured, side_bits = asymmetric_structured_core(
                        x, y, correction, a.side_dtype, a.side_group_size, a.side_scale_bits
                    )
                    structured_residual = y - structured

                    for ci, codec_cfg in enumerate(configs):
                        kwargs = {
                            "codec": a.residual_codec,
                            "cfg": cfg,
                            "higgs_groupsize": a.higgs_hadamard_groupsize,
                            "scale_bits": a.residual_scale_bits,
                        }
                        if a.residual_codec == "higgs":
                            kwargs.update(higgs_d=codec_cfg["d"], higgs_n=codec_cfg["n"])
                        else:
                            kwargs.update(uniform_bits=codec_cfg["bits"])

                        qraw, bits_raw, meta_raw = S.residual_qdq_and_bits(raw, **kwargs)
                        z = rd[path]["residual_only"][ci]
                        z["err"] += (x + qraw - y).square().sum().item()
                        z["signal"] += y.square().sum().item()
                        z["res_bits"] += bits_raw
                        z["elements"] += y.numel()
                        z["codec_meta"] = meta_raw

                        qar, bits_ar, meta_ar = S.residual_qdq_and_bits(structured_residual, **kwargs)
                        z = rd[path]["structured_residual"][ci]
                        z["err"] += (structured + qar - y).square().sum().item()
                        z["signal"] += y.square().sum().item()
                        z["res_bits"] += bits_ar
                        z["side_bits"] += side_bits
                        z["elements"] += y.numel()
                        z["codec_meta"] = meta_ar

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = {}
    for path in ("K", "V"):
        out[path] = {}
        for mode in ("residual_only", "structured_residual"):
            rows = []
            for codec_cfg, z in zip(configs, rd[path][mode]):
                total_bits = z["res_bits"] + z["side_bits"]
                rows.append({
                    "codec_label": codec_cfg["label"],
                    "codec_config": codec_cfg,
                    "codec_metadata": z["codec_meta"],
                    "residual_stream_bits_per_element": z["res_bits"] / max(z["elements"], 1),
                    "diagonal_side_bits_per_element": z["side_bits"] / max(z["elements"], 1),
                    "total_bits_per_kv_scalar": total_bits / max(z["elements"], 1),
                    "relative_mse": z["err"] / max(z["signal"], 1e-12),
                })
            rows.sort(key=lambda r: r["total_bits_per_kv_scalar"])
            out[path][mode] = rows

    flat_rd_rows = []
    for path in ("K", "V"):
        for mode in ("residual_only", "structured_residual"):
            for row in out[path][mode]:
                flat_rd_rows.append({
                    "path": path,
                    "mode": mode,
                    "codec_label": row["codec_label"],
                    "residual_stream_bits_per_element": row["residual_stream_bits_per_element"],
                    "diagonal_side_bits_per_element": row["diagonal_side_bits_per_element"],
                    "total_bits_per_kv_scalar": row["total_bits_per_kv_scalar"],
                    "relative_mse": row["relative_mse"],
                })
    with open(os.path.join(a.output_dir, "sideinfo_overhead_rd.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_rd_rows[0]))
        w.writeheader()
        w.writerows(flat_rd_rows)

    # Equal-total-rate interpolation for internal verification.  Distortion is
    # interpolated in log space over the overlap of the two measured RD curves.
    equal_rate_rows = []
    for path in ("K", "V"):
        ro = out[path]["residual_only"]
        sr = out[path]["structured_residual"]
        ro_x = np.asarray([r["total_bits_per_kv_scalar"] for r in ro], dtype=float)
        ro_y = np.asarray([r["relative_mse"] for r in ro], dtype=float)
        sr_x = np.asarray([r["total_bits_per_kv_scalar"] for r in sr], dtype=float)
        sr_y = np.asarray([r["relative_mse"] for r in sr], dtype=float)
        lo = max(float(ro_x.min()), float(sr_x.min()))
        hi = min(float(ro_x.max()), float(sr_x.max()))
        if hi > lo:
            rates = np.unique(np.concatenate([ro_x[(ro_x >= lo) & (ro_x <= hi)], sr_x[(sr_x >= lo) & (sr_x <= hi)]]))
            for rate in rates:
                d_ro = float(np.exp(np.interp(rate, ro_x, np.log(np.maximum(ro_y, 1e-30)))))
                d_sr = float(np.exp(np.interp(rate, sr_x, np.log(np.maximum(sr_y, 1e-30)))))
                equal_rate_rows.append({
                    "path": path,
                    "total_bits_per_kv_scalar": float(rate),
                    "residual_only_relative_mse": d_ro,
                    "structured_residual_relative_mse": d_sr,
                    "relative_mse_reduction": 1.0 - d_sr / max(d_ro, 1e-30),
                })
    if equal_rate_rows:
        with open(os.path.join(a.output_dir, "figure2c_equal_total_rate.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(equal_rate_rows[0]))
            w.writeheader()
            w.writerows(equal_rate_rows)

    payload = {
        "config": vars(a),
        "rate_definition": "residual code indices + residual scale metadata + asymmetric side-parameter payload + per-group scale/minimum metadata, divided by current-layer KV scalars",
        "structured_correction": {"K": a.k_correction, "V": a.v_correction, "side_quantizer": a.side_quantizer},
        "note": "WBT predictor weights and previous-layer cache are shared by both compared systems and are therefore excluded from both curves.",
        "summary": out,
    }
    with open(os.path.join(a.output_dir, "figure2c_sideinfo_vs_residual.json"), "w") as f:
        json.dump(payload, f, indent=2)

    S.set_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.35), sharey=True)
    for ax, path in zip(axes, ("K", "V")):
        for mode, ls, label in [
            ("residual_only", "--", "Residual only"),
            # ("structured_residual", "-", f"{(a.k_correction if path == 'K' else a.v_correction).capitalize()} + residual"),
            (
                "structured_residual",
                "-",
                "DiagAffine + residual"
                if (a.k_correction if path == "K" else a.v_correction) == "affine"
                else f"{(a.k_correction if path == 'K' else a.v_correction).capitalize()} + residual",
            ),
        ]:
            rows = out[path][mode]
            ax.plot(
                [r["total_bits_per_kv_scalar"] for r in rows],
                [100.0 * r["relative_mse"] for r in rows],
                ls=ls,
                marker="o",
                label=label,
            )
        ax.set_yscale("log")
        ax.set_xlabel("Total stored bits / KV scalar")
        ax.set_title(path)
        ax.grid(True)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Relative MSE (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.output_dir, "figure2c_sideinfo_vs_residual.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(a.output_dir, "figure2c_sideinfo_vs_residual.png"), dpi=300, bbox_inches="tight")
    print("Saved to", a.output_dir)


if __name__ == "__main__":
    main()
