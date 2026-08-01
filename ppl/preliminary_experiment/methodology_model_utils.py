import os
import json
import math
import random
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import transformers
from datasets import load_dataset

from aquakv.quantizers import HiggsQuantizer


# ============================================================
# Utilities copied from the existing recursive test route
# ============================================================


def safe_mean(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(sum(xs) / len(xs)) if xs else float("nan")


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return float(obj.item())
        return obj.detach().cpu().tolist()
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    return str(obj)


def str_to_dtype(s: str):
    m = {
        "float16": torch.float16, "fp16": torch.float16,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float32": torch.float32, "fp32": torch.float32,
    }
    s = str(s).lower()
    if s not in m:
        raise ValueError(f"Unsupported dtype: {s}")
    return m[s]


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("Cannot locate transformer layers")


def get_kv_proj(layer):
    attn = layer.self_attn if hasattr(layer, "self_attn") else getattr(layer, "attn", None)
    if attn is None:
        raise AttributeError("Cannot locate attention module")
    if hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
        return attn.k_proj, attn.v_proj
    if hasattr(attn, "key_proj") and hasattr(attn, "value_proj"):
        return attn.key_proj, attn.value_proj
    raise AttributeError("Cannot locate k/v projection modules")


def infer_kv_layout(cfg) -> Tuple[int, int, int]:
    head_dim = (
        getattr(cfg, "qk_head_dim", None)
        or getattr(cfg, "head_dim", None)
        or (cfg.hidden_size // cfg.num_attention_heads)
    )
    kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    return int(kv_heads), int(head_dim), int(kv_heads) * int(head_dim)


def call_linear(linear: nn.Linear, x: torch.Tensor):
    w = linear.weight.detach().to(x.device, dtype=x.dtype)
    b = linear.bias.detach().to(x.device, dtype=x.dtype) if linear.bias is not None else None
    return torch.nn.functional.linear(x, w, b)


class BasePredictorAdapter:
    def __init__(self, ckpt_obj: Any):
        self.ckpt = ckpt_obj
        assert isinstance(self.ckpt, dict)
        assert "key_predictors" in self.ckpt and "value_predictors" in self.ckpt

    def predict_k(self, layer_idx: int, k_prev: torch.Tensor, v_prev: torch.Tensor):
        x = torch.cat([k_prev, v_prev], dim=-1)
        return call_linear(self.ckpt["key_predictors"][layer_idx], x.float()).float()

    def predict_v(self, layer_idx: int, k_cur: torch.Tensor, k_prev: torch.Tensor, v_prev: torch.Tensor):
        x = torch.cat([k_cur, k_prev, v_prev], dim=-1)
        return call_linear(self.ckpt["value_predictors"][layer_idx], x.float()).float()


class SimpleUniformQuantizer:
    def __init__(self, num_bits: int):
        self.qmax = (2 ** (num_bits - 1)) - 1
        self.qdtype = torch.int8 if num_bits <= 8 else torch.int16

    def quantize(self, x):
        x = x.float()
        scale = torch.clamp(x.abs().amax(dim=-1, keepdim=True) / self.qmax, min=1e-8)
        q = torch.round(x / scale).clamp(-self.qmax, self.qmax).to(self.qdtype)
        return q, scale

    def dequantize(self, packed):
        q, scale = packed
        return q.float() * scale.float()


class FakeQuantizer:
    def __init__(self, storage_dtype=torch.float16):
        self.storage_dtype = storage_dtype

    def quantize(self, x):
        return x.to(self.storage_dtype)

    def dequantize(self, packed):
        return packed.float()


def make_quantizer(qtype, cfg, edenn_d, edenn_n, hadamard_groupsize, num_bits, fake_dtype):
    if qtype == "higgs":
        _, _, channel_size = infer_kv_layout(cfg)
        return HiggsQuantizer(
            edenn_d=edenn_d,
            edenn_n=edenn_n,
            hadamard_groupsize=hadamard_groupsize,
            channel_size=channel_size,
        )
    if qtype == "uniform":
        return SimpleUniformQuantizer(num_bits)
    if qtype == "fake":
        return FakeQuantizer(fake_dtype)
    raise ValueError(qtype)


@torch.no_grad()
def qdq(quantizer, x: torch.Tensor) -> torch.Tensor:
    if quantizer is None:
        return x.float()
    orig_device = x.device
    x = x.float().contiguous()
    if isinstance(quantizer, HiggsQuantizer):
        xq = x.to("cuda", non_blocking=True).contiguous()
        packed = quantizer.quantize(xq)
        packed = type(packed)(idx=packed.idx.to("cuda"), scales=packed.scales.to("cuda"))
        out = quantizer.dequantize(packed)
        return out.to(orig_device).float().contiguous()
    return quantizer.dequantize(quantizer.quantize(x)).to(orig_device).float().contiguous()


@torch.no_grad()
def reconstruct(true_x, core_x, residual_quantizer):
    return core_x.float() + qdq(residual_quantizer, true_x.float() - core_x.float())


# ============================================================
# Dataset and oracle collection
# ============================================================


def get_wikitext2(nsamples, seqlen, tokenizer, seed=0):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ids = tokenizer("\n\n".join(ds["text"]), return_tensors="pt").input_ids
    rng = random.Random(seed)
    max_start = ids.shape[1] - seqlen - 1
    return [ids[:, rng.randint(0, max_start):][:, :seqlen] for _ in range(nsamples)]


def get_eval_seqs(name, nsamples, seqlen, tokenizer, seed=0):
    if name.lower() != "wikitext2":
        raise NotImplementedError("This diagnostic script currently supports wikitext2 only")
    return get_wikitext2(nsamples, seqlen, tokenizer, seed)


@dataclass
class LayerOracle:
    k: torch.Tensor
    v: torch.Tensor


class IOCatcher(nn.Module):
    def __init__(self, inner: nn.Module, offload_to_cpu=False):
        super().__init__()
        self.inner = inner
        self.offload_to_cpu = offload_to_cpu
        self.outputs = []

    def forward(self, x, **kwargs):
        out = self.inner(x)
        self.outputs.append(out.detach().cpu() if self.offload_to_cpu else out.detach())
        return out


@torch.no_grad()
def collect_oracle(model, seq, offload_to_cpu=False) -> List[LayerOracle]:
    device = next(model.parameters()).device
    seq = seq.to(device)
    mask = torch.ones_like(seq, device=device)
    catchers = []
    for layer in get_layers(model):
        kp, vp = get_kv_proj(layer)
        kc, vc = IOCatcher(kp, offload_to_cpu), IOCatcher(vp, offload_to_cpu)
        layer.self_attn.k_proj, layer.self_attn.v_proj = kc, vc
        catchers.append((layer, kc, vc, kp, vp))
    try:
        model(input_ids=seq, attention_mask=mask, use_cache=False)
    finally:
        for layer, kc, vc, kp, vp in catchers:
            layer.self_attn.k_proj, layer.self_attn.v_proj = kp, vp
    return [LayerOracle(k=kc.outputs[0][0].float(), v=vc.outputs[0][0].float()) for _, kc, vc, _, _ in catchers]


# ============================================================
# Affine fitting and structural diagnostics
# ============================================================


@torch.no_grad()
def fit_affine(B: torch.Tensor, Y: torch.Tensor, eps=1e-12):
    mb, my = B.mean(0), Y.mean(0)
    bc, yc = B - mb, Y - my
    a = (bc * yc).sum(0) / (bc.square().sum(0) + eps)
    b = my - a * mb
    return a, b


@torch.no_grad()
def center_and_normalize(X: torch.Tensor, eps=1e-12):
    Xc = X.float() - X.float().mean(0, keepdim=True)
    norm = torch.sqrt(Xc.square().sum(0, keepdim=True) + eps)
    return Xc / norm


@torch.no_grad()
def corr_matrix(A: torch.Tensor, B: torch.Tensor):
    # columns are variables; output [A_channels, B_channels]
    return center_and_normalize(A).T @ center_and_normalize(B)


@torch.no_grad()
def omp_explained_fraction(X: torch.Tensor, r: torch.Tensor, kmax: int, eps=1e-10):
    """Exact greedy OMP R^2 for one output residual and one head."""
    Xc = X.float() - X.float().mean(0, keepdim=True)
    rc = r.float() - r.float().mean()
    base_energy = rc.square().sum().item()
    if base_energy <= eps:
        return [0.0] * kmax
    selected = []
    residual = rc.clone()
    out = []
    for _ in range(kmax):
        scores = (Xc.T @ residual).abs()
        if selected:
            scores[selected] = -1
        idx = int(scores.argmax().item())
        selected.append(idx)
        XS = Xc[:, selected]
        sol = torch.linalg.lstsq(XS, rc.unsqueeze(1)).solution.squeeze(1)
        residual = rc - XS @ sol
        out.append(max(0.0, min(1.0, 1.0 - residual.square().sum().item() / base_energy)))
    return out


@torch.no_grad()
def analyze_chunk(
    B: torch.Tensor,
    Y: torch.Tensor,
    num_heads: int,
    head_dim: int,
    omp_k: int,
    omp_channels_per_head: int,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """
    Analyze both raw residual R0=Y-B and affine residual R1=Y-(B*a+b).
    Correlation analysis is head-local, matching the current KV-head structure.
    """
    a, b = fit_affine(B, Y, eps)
    Y_aff = B * a.unsqueeze(0) + b.unsqueeze(0)
    R0 = Y - B
    R1 = Y - Y_aff

    T, D = B.shape
    B3 = B.view(T, num_heads, head_dim)
    R03 = R0.view(T, num_heads, head_dim)
    R13 = R1.view(T, num_heads, head_dim)

    raw_diag_abs, aff_diag_abs = [], []
    raw_max_offdiag, aff_max_offdiag = [], []
    raw_top1_r2, aff_top1_r2 = [], []
    raw_offdiag_energy_ratio, aff_offdiag_energy_ratio = [], []
    aff_best_offsets = []
    omp_r2 = {f"top{k}": [] for k in range(1, omp_k + 1)}

    for h in range(num_heads):
        C0 = corr_matrix(B3[:, h], R03[:, h])
        C1 = corr_matrix(B3[:, h], R13[:, h])
        eye = torch.eye(head_dim, device=B.device, dtype=torch.bool)

        raw_diag_abs.extend(C0.diag().abs().tolist())
        aff_diag_abs.extend(C1.diag().abs().tolist())

        C0off = C0.abs().masked_fill(eye, -1)
        C1off = C1.abs().masked_fill(eye, -1)
        v0, i0 = C0off.max(dim=0)
        v1, i1 = C1off.max(dim=0)
        raw_max_offdiag.extend(v0.tolist())
        aff_max_offdiag.extend(v1.tolist())
        raw_top1_r2.extend(v0.square().tolist())
        aff_top1_r2.extend(v1.square().tolist())

        raw_offdiag_energy_ratio.append(
            float(C0.masked_fill(eye, 0).square().sum() / (C0.square().sum() + eps))
        )
        aff_offdiag_energy_ratio.append(
            float(C1.masked_fill(eye, 0).square().sum() / (C1.square().sum() + eps))
        )
        out_idx = torch.arange(head_dim, device=B.device)
        offsets = ((i1 - out_idx) % head_dim).tolist()
        aff_best_offsets.extend(int(x) for x in offsets)

        n_omp = min(omp_channels_per_head, head_dim)
        if n_omp > 0 and omp_k > 0:
            # deterministic evenly spaced output channels to control runtime
            js = torch.linspace(0, head_dim - 1, steps=n_omp, device=B.device).round().long().unique()
            for j in js.tolist():
                vals = omp_explained_fraction(B3[:, h], R13[:, h, j], omp_k)
                for k, val in enumerate(vals, 1):
                    omp_r2[f"top{k}"].append(val)

    offset_hist = torch.bincount(torch.tensor(aff_best_offsets), minlength=head_dim).float()
    offset_prob = offset_hist / offset_hist.sum().clamp_min(1)
    offset_concentration_top1 = float(offset_prob.max())
    offset_concentration_top4 = float(torch.topk(offset_prob, min(4, head_dim)).values.sum())

    y_energy = Y.square().sum().item() + eps
    r0_energy = R0.square().sum().item()
    r1_energy = R1.square().sum().item()

    return {
        "raw_residual_rel_energy": r0_energy / y_energy,
        "affine_residual_rel_energy": r1_energy / y_energy,
        "affine_removed_fraction_of_raw_residual": 1.0 - r1_energy / (r0_energy + eps),
        "raw_diag_abs_corr_mean": safe_mean(raw_diag_abs),
        "affine_diag_abs_corr_mean": safe_mean(aff_diag_abs),
        "raw_max_offdiag_abs_corr_mean": safe_mean(raw_max_offdiag),
        "affine_max_offdiag_abs_corr_mean": safe_mean(aff_max_offdiag),
        "raw_best_single_mix_r2_mean": safe_mean(raw_top1_r2),
        "affine_best_single_mix_r2_mean": safe_mean(aff_top1_r2),
        "raw_offdiag_corr_energy_ratio": safe_mean(raw_offdiag_energy_ratio),
        "affine_offdiag_corr_energy_ratio": safe_mean(aff_offdiag_energy_ratio),
        "affine_best_offset_top1_concentration": offset_concentration_top1,
        "affine_best_offset_top4_concentration": offset_concentration_top4,
        "affine_omp_r2": {k: safe_mean(v) for k, v in omp_r2.items()},
    }


@torch.no_grad()
def analyze_tensor_pair(B, Y, chunk_size, num_heads, head_dim, omp_k, omp_channels_per_head):
    chunks = []
    for i in range(0, B.shape[0], chunk_size):
        j = min(i + chunk_size, B.shape[0])
        if j - i < 4:
            continue
        chunks.append(analyze_chunk(
            B[i:j], Y[i:j], num_heads, head_dim, omp_k, omp_channels_per_head
        ))
    keys = [k for k in chunks[0].keys() if k != "affine_omp_r2"] if chunks else []
    out = {k: safe_mean([c[k] for c in chunks]) for k in keys}
    out["affine_omp_r2"] = {
        f"top{k}": safe_mean([c["affine_omp_r2"][f"top{k}"] for c in chunks])
        for k in range(1, omp_k + 1)
    }
    out["num_chunks"] = len(chunks)
    return out


# ============================================================
# Recursive diagnostic route
# ============================================================


@torch.no_grad()
def run_sequence(
    oracle,
    base_pred,
    chunk_size,
    num_heads,
    head_dim,
    trajectory,
    residual_quantizer,
    first_layer_quantizer,
    quantize_first_layer,
    omp_k,
    omp_channels_per_head,
):
    true_k = [o.k.float() for o in oracle]
    true_v = [o.v.float() for o in oracle]

    k_prev = true_k[0].clone()
    v_prev = true_v[0].clone()
    if quantize_first_layer:
        k_prev = qdq(first_layer_quantizer, k_prev)
        v_prev = qdq(first_layer_quantizer, v_prev)

    records = []
    for l in range(1, len(oracle)):
        k_base = base_pred.predict_k(l, k_prev, v_prev)
        k_diag = torch.empty_like(k_base)
        for i in range(0, k_base.shape[0], chunk_size):
            j = min(i + chunk_size, k_base.shape[0])
            a, b = fit_affine(k_base[i:j], true_k[l][i:j])
            k_diag[i:j] = k_base[i:j] * a + b

        records.append({
            "layer": l, "path": "K",
            **analyze_tensor_pair(k_base, true_k[l], chunk_size, num_heads, head_dim, omp_k, omp_channels_per_head),
        })

        if trajectory == "oracle":
            k_cur = true_k[l]
        elif trajectory == "recursive_base":
            k_cur = reconstruct(true_k[l], k_base, residual_quantizer)
        elif trajectory == "recursive_affine":
            k_cur = reconstruct(true_k[l], k_diag, residual_quantizer)
        else:
            raise ValueError(trajectory)

        v_base = base_pred.predict_v(l, k_cur, k_prev, v_prev)
        v_diag = torch.empty_like(v_base)
        for i in range(0, v_base.shape[0], chunk_size):
            j = min(i + chunk_size, v_base.shape[0])
            a, b = fit_affine(v_base[i:j], true_v[l][i:j])
            v_diag[i:j] = v_base[i:j] * a + b

        records.append({
            "layer": l, "path": "V",
            **analyze_tensor_pair(v_base, true_v[l], chunk_size, num_heads, head_dim, omp_k, omp_channels_per_head),
        })

        if trajectory == "oracle":
            k_prev, v_prev = true_k[l], true_v[l]
        elif trajectory == "recursive_base":
            k_prev = k_cur
            v_prev = reconstruct(true_v[l], v_base, residual_quantizer)
        else:
            k_prev = k_cur
            v_prev = reconstruct(true_v[l], v_diag, residual_quantizer)

    return records


def aggregate_records(all_records):
    out = {}
    for path in ("K", "V"):
        recs = [r for r in all_records if r["path"] == path]
        scalar_keys = [
            "raw_residual_rel_energy", "affine_residual_rel_energy",
            "affine_removed_fraction_of_raw_residual",
            "raw_diag_abs_corr_mean", "affine_diag_abs_corr_mean",
            "raw_max_offdiag_abs_corr_mean", "affine_max_offdiag_abs_corr_mean",
            "raw_best_single_mix_r2_mean", "affine_best_single_mix_r2_mean",
            "raw_offdiag_corr_energy_ratio", "affine_offdiag_corr_energy_ratio",
            "affine_best_offset_top1_concentration", "affine_best_offset_top4_concentration",
        ]
        out[path] = {k: safe_mean([r[k] for r in recs]) for k in scalar_keys}
        if recs:
            out[path]["affine_omp_r2"] = {
                k: safe_mean([r["affine_omp_r2"][k] for r in recs])
                for k in recs[0]["affine_omp_r2"]
            }
    return out


def print_summary(summary):
    print("=" * 120)
    print("Structural diagnosis summary")
    print("=" * 120)
    for path, s in summary.items():
        print(f"[{path}]")
        print(f"  raw residual / Y energy          : {s['raw_residual_rel_energy']:.6e}")
        print(f"  affine residual / Y energy       : {s['affine_residual_rel_energy']:.6e}")
        print(f"  affine removed from raw residual : {s['affine_removed_fraction_of_raw_residual']:.4%}")
        print(f"  raw diag |corr|                  : {s['raw_diag_abs_corr_mean']:.6f}")
        print(f"  affine diag |corr|               : {s['affine_diag_abs_corr_mean']:.6f}  (should be near 0)")
        print(f"  raw max offdiag |corr|           : {s['raw_max_offdiag_abs_corr_mean']:.6f}")
        print(f"  affine max offdiag |corr|        : {s['affine_max_offdiag_abs_corr_mean']:.6f}")
        print(f"  affine best single-channel R^2   : {s['affine_best_single_mix_r2_mean']:.4%}")
        print(f"  affine offdiag corr energy ratio : {s['affine_offdiag_corr_energy_ratio']:.4%}")
        print(f"  best-offset top1 concentration   : {s['affine_best_offset_top1_concentration']:.4%}")
        print(f"  best-offset top4 concentration   : {s['affine_best_offset_top4_concentration']:.4%}")
        print("  affine OMP explained R^2         : " + ", ".join(
            f"{k}={v:.4%}" for k, v in s["affine_omp_r2"].items()
        ))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--base_predictor_pt", required=True)
    p.add_argument("--dataset_name", default="wikitext2")
    p.add_argument("--seqlen", type=int, default=1024)
    p.add_argument("--nsamples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk_size", type=int, default=64)
    p.add_argument("--torch_dtype", default="bfloat16")
    p.add_argument("--trajectory", choices=["oracle", "recursive_base", "recursive_affine"], default="recursive_affine")
    p.add_argument("--omp_k", type=int, default=4)
    p.add_argument("--omp_channels_per_head", type=int, default=16)
    p.add_argument("--use_residual_quantizer", action="store_true")
    p.add_argument("--residual_quantizer_type", choices=["higgs", "uniform", "fake"], default="higgs")
    p.add_argument("--residual_edenn_d", type=int, default=2)
    p.add_argument("--residual_edenn_n", type=int, default=16)
    p.add_argument("--residual_hadamard_groupsize", type=int, default=1024)
    p.add_argument("--residual_num_bits", type=int, default=8)
    p.add_argument("--quantize_first_layer", action="store_true")
    p.add_argument("--first_layer_quantizer_type", choices=["higgs", "uniform", "fake"], default="higgs")
    p.add_argument("--first_layer_edenn_d", type=int, default=2)
    p.add_argument("--first_layer_edenn_n", type=int, default=256)
    p.add_argument("--first_layer_hadamard_groupsize", type=int, default=1024)
    p.add_argument("--first_layer_num_bits", type=int, default=8)
    p.add_argument("--fake_storage_dtype", default="float16")
    p.add_argument("--oracle_offload_to_cpu", action="store_true")
    p.add_argument("--output_json", required=True)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = str_to_dtype(args.torch_dtype)
    fake_dtype = str_to_dtype(args.fake_storage_dtype)

    tok = transformers.AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    cfg = transformers.AutoConfig.from_pretrained(args.model_name)
    cfg.use_cache = False
    H, dh, D = infer_kv_layout(cfg)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_name, config=cfg, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device).eval()

    base_pred = BasePredictorAdapter(torch.load(args.base_predictor_pt, map_location="cpu", weights_only=False))
    residual_q = None
    if args.use_residual_quantizer:
        residual_q = make_quantizer(
            args.residual_quantizer_type, cfg, args.residual_edenn_d, args.residual_edenn_n,
            args.residual_hadamard_groupsize, args.residual_num_bits, fake_dtype
        )
    first_q = None
    if args.quantize_first_layer:
        first_q = make_quantizer(
            args.first_layer_quantizer_type, cfg, args.first_layer_edenn_d, args.first_layer_edenn_n,
            args.first_layer_hadamard_groupsize, args.first_layer_num_bits, fake_dtype
        )

    seqs = get_eval_seqs(args.dataset_name, args.nsamples, args.seqlen, tok, args.seed)
    all_records = []
    for si, seq in enumerate(seqs):
        print(f"[sequence {si}] len={seq.shape[1]}")
        oracle = collect_oracle(model, seq, args.oracle_offload_to_cpu)
        recs = run_sequence(
            oracle, base_pred, args.chunk_size, H, dh, args.trajectory,
            residual_q, first_q, args.quantize_first_layer,
            args.omp_k, args.omp_channels_per_head,
        )
        for r in recs:
            r["sequence"] = si
        all_records.extend(recs)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = aggregate_records(all_records)
    print_summary(summary)
    result = {
        "config": vars(args),
        "layout": {"num_kv_heads": H, "head_dim": dh, "channel_size": D},
        "definitions": {
            "raw_residual": "R0 = Y_true - X_WBT",
            "affine_residual": "R1 = Y_true - (X_WBT * a + b)",
            "correlation_scope": "within each KV head",
            "best_single_mix_r2": "max_i corr(X_i, R_j)^2 after excluding self channel",
            "omp_r2": "greedy exact least-squares explained fraction of affine residual using k WBT channels",
        },
        "summary": summary,
        "per_layer_sequence": all_records,
    }
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(result), f, indent=2, ensure_ascii=False)
    print("Saved:", args.output_json)


if __name__ == "__main__":
    main()
