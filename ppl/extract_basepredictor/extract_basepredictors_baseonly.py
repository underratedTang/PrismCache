# extract_basepredictors_baseonly.py
# [K_l-1,V_l-1] -> K_l;
# [K_l,K_l-1,V_l-1] -> V_l predictors from model weights
import os
import argparse
from typing import Tuple, List, Dict

import torch
import torch.nn as nn
import transformers


# -----------------------------
# Utilities: locate layers + kv proj
# -----------------------------
def _get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("Cannot locate transformer layers (expected model.model.layers or model.layers).")


def _get_kv_proj(layer):
    attn = layer.self_attn if hasattr(layer, "self_attn") else getattr(layer, "attn", None)
    if attn is None:
        raise AttributeError("Cannot locate attention module on this layer.")
    if hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
        return attn.k_proj, attn.v_proj
    if hasattr(attn, "key_proj") and hasattr(attn, "value_proj"):
        return attn.key_proj, attn.value_proj
    raise AttributeError("Cannot find k/v projection modules (k_proj/v_proj or key_proj/value_proj).")


def str_to_dtype(s: str):
    if s is None:
        return None
    s = str(s).lower()
    mapping = {
        "float16": torch.float16, "fp16": torch.float16, "half": torch.float16,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float32": torch.float32, "fp32": torch.float32,
        "auto": None
    }
    return mapping.get(s, None)


@torch.no_grad()
def compute_wbase_from_model(
    model, *, pinv_rcond: float = 0.0, ridge_lambda: float = 0.0
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """
    Returns CPU float32 tensors:

      W_base_K[l]: (2C, C)    # maps [k_{l-1}; v_{l-1}] -> k_l
      b_base_K[l]: (C,)

      W_base_V[l]: (3C, C)    # maps [k_l; k_{l-1}; v_{l-1}] -> v_l   (paper-consistent)
      b_base_V[l]: (C,)
    """
    layers = _get_layers(model)
    L = len(layers)

    # def pinv(x: torch.Tensor) -> torch.Tensor:
    #     return torch.linalg.pinv(x, rcond=pinv_rcond)
    def pinv(x: torch.Tensor) -> torch.Tensor:
        if pinv_rcond >= 0:
            return torch.linalg.pinv(x, rcond=pinv_rcond)
        else:
            print(f"automatic threshold")
            return torch.linalg.pinv(x)   # automatic threshold

    # Keep this helper if you want future experiments, but the paper-consistent
    # implementation below uses Moore-Penrose pseudoinverse everywhere.
    def ridge_pinv_auto(A: torch.Tensor, alpha: float = 1e-3, eps: float = 1e-12) -> torch.Tensor:
        m = A.shape[1]
        At = A.transpose(0, 1)
        G = At @ A
        scale = torch.trace(G) / m
        lam = alpha * (scale + eps)
        G = G + lam * torch.eye(m, dtype=A.dtype, device=A.device)
        return torch.linalg.solve(G, At)

    # Collect per-layer Wk^T, Wv^T, bk, bv in float32 on CPU
    WkT_list, WvT_list, bk_list, bv_list = [], [], [], []
    for l in range(L):
        k_proj, v_proj = _get_kv_proj(layers[l])

        # HF Linear: y = x @ W^T + b ; weight stored as [out, in]
        WkT = k_proj.weight.detach().to(dtype=torch.float32, device="cpu").T  # (d_model, C)
        WvT = v_proj.weight.detach().to(dtype=torch.float32, device="cpu").T  # (d_model, C)

        bk = (
            torch.zeros(WkT.shape[1], dtype=torch.float32, device="cpu")
            if k_proj.bias is None
            else k_proj.bias.detach().to(dtype=torch.float32, device="cpu")
        )
        bv = (
            torch.zeros(WvT.shape[1], dtype=torch.float32, device="cpu")
            if v_proj.bias is None
            else v_proj.bias.detach().to(dtype=torch.float32, device="cpu")
        )

        WkT_list.append(WkT)
        WvT_list.append(WvT)
        bk_list.append(bk)
        bv_list.append(bv)

    C = WkT_list[0].shape[1]
    d_model = WkT_list[0].shape[0]

    I_C = torch.eye(C, dtype=torch.float32, device="cpu")
    Z_C = torch.zeros((C, C), dtype=torch.float32, device="cpu")
    I_dm = torch.eye(d_model, dtype=torch.float32, device="cpu")

    # layer 0 placeholders
    W_base_K = [torch.zeros((2 * C, C), dtype=torch.float32, device="cpu")]
    b_base_K = [torch.zeros((C,), dtype=torch.float32, device="cpu")]
    W_base_V = [torch.zeros((3 * C, C), dtype=torch.float32, device="cpu")]
    b_base_V = [torch.zeros((C,), dtype=torch.float32, device="cpu")]

    for l in range(1, L):
        WkT_l = WkT_list[l]         # (d_model, C)
        WkT_lm1 = WkT_list[l - 1]   # (d_model, C)
        WvT_l = WvT_list[l]         # (d_model, C)
        WvT_lm1 = WvT_list[l - 1]   # (d_model, C)

        bk_l, bk_lm1 = bk_list[l], bk_list[l - 1]
        bv_l, bv_lm1 = bv_list[l], bv_list[l - 1]

        # =========================================================
        # K base (UNCHANGED)
        #   A_{l-1} = [WkT_{l-1}, WvT_{l-1}]                  (d_model, 2C)
        #   W^K_base = [I;0] + A_{l-1}^+ (WkT_l - WkT_{l-1})  (2C, C)
        #   b^K_base = bK_l - [bK_{l-1}, bV_{l-1}] W^K_base   (C,)
        # =========================================================
        dWk = WkT_l - WkT_lm1  # (d_model, C)

        A_lm1 = torch.cat([WkT_lm1, WvT_lm1], dim=1)  # (d_model, 2C)
        A_lm1_dag = pinv(A_lm1)                       # (2C, d_model)

        Wk_base = torch.cat([I_C, Z_C], dim=0) + (A_lm1_dag @ dWk)  # (2C, C)

        b_in_lm1 = torch.cat([bk_lm1, bv_lm1], dim=0)               # (2C,)
        bk_base = bk_l - (b_in_lm1 @ Wk_base)                       # (C,)

        # =========================================================
        # V base (PAPER-CONSISTENT UPDATED VERSION)
        #
        #   W^V_base =
        #       [ (WkT_l)^+ WvT_l ;
        #         A_{l-1}^+ (I - WkT_l (WkT_l)^+) WvT_l ]            (3C, C)
        #
        #   b^V_base =
        #       bV_l
        #       - bK_l (WkT_l)^+ WvT_l
        #       - [bK_{l-1}, bV_{l-1}] A_{l-1}^+ (I - WkT_l (WkT_l)^+) WvT_l
        # =========================================================
        WkT_l_dag = pinv(WkT_l)                                       # (C, d_model)
        Wk_visible_to_v = WkT_l_dag @ WvT_l                           # (C, C)

        projector_null_k = I_dm - (WkT_l @ WkT_l_dag)                 # (d_model, d_model)
        prev_kv_to_v = A_lm1_dag @ projector_null_k @ WvT_l           # (2C, C)

        Wv_base = torch.cat([Wk_visible_to_v, prev_kv_to_v], dim=0)   # (3C, C)

        bV_base = (
            bv_l
            - (bk_l @ Wk_visible_to_v)
            - (b_in_lm1 @ prev_kv_to_v)
        )  # (C,)

        W_base_K.append(Wk_base)
        b_base_K.append(bk_base)
        W_base_V.append(Wv_base)
        b_base_V.append(bV_base)

    return W_base_K, b_base_K, W_base_V, b_base_V


def build_predictors_from_wbase(
    W_base_K: List[torch.Tensor], b_base_K: List[torch.Tensor],
    W_base_V: List[torch.Tensor], b_base_V: List[torch.Tensor],
    device: torch.device, dtype: torch.dtype,
    skip_layer0: bool = True
) -> Tuple[Dict[int, nn.Module], Dict[int, nn.Module]]:
    """
    Build nn.Linear predictors consistent with W_base shapes.

      key_predictors[l]:   Linear(in_K -> C), where in_K = W_base_K[l].shape[0]   (= 2C)
      value_predictors[l]: Linear(in_V -> C), where in_V = W_base_V[l].shape[0]   (= 3C)

    NOTE:
      nn.Linear stores weight as [out, in], while our W_base_* is [in, out],
      so we transpose when copying.
    """
    key_predictors: Dict[int, nn.Module] = {}
    value_predictors: Dict[int, nn.Module] = {}

    L = len(W_base_K)
    C = W_base_K[0].shape[1]

    start = 1 if skip_layer0 else 0
    for l in range(start, L):
        # ----- K predictor -----
        in_K = W_base_K[l].shape[0]   # 2C
        out_K = W_base_K[l].shape[1]  # C
        assert out_K == C, f"Layer {l}: W_base_K out dim {out_K} != C {C}"

        lin_k = nn.Linear(in_K, out_K, bias=True)
        lin_k.weight.data.copy_(W_base_K[l].to(torch.float32).T)  # (C, in_K)
        lin_k.bias.data.copy_(b_base_K[l].to(torch.float32))      # (C,)
        key_predictors[l] = lin_k.to(device=device, dtype=dtype).eval()

        # ----- V predictor -----
        in_V = W_base_V[l].shape[0]   # 3C
        out_V = W_base_V[l].shape[1]  # C
        assert out_V == C, f"Layer {l}: W_base_V out dim {out_V} != C {C}"

        lin_v = nn.Linear(in_V, out_V, bias=True)
        lin_v.weight.data.copy_(W_base_V[l].to(torch.float32).T)  # (C, in_V)
        lin_v.bias.data.copy_(b_base_V[l].to(torch.float32))      # (C,)
        value_predictors[l] = lin_v.to(device=device, dtype=dtype).eval()

    return key_predictors, value_predictors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True,
                        help="Path or HF name for AutoModelForCausalLM.from_pretrained")
    parser.add_argument("--torch_dtype", type=str, default="auto",
                        choices=["auto", "float16", "float32", "bfloat16"],
                        help="dtype to load the model")
    parser.add_argument("--device", type=str, default=None,
                        help="cuda:0 / cpu ; default: cuda if available else cpu")
    parser.add_argument("--local_files_only", action="store_true",
                        help="Load model/config from local files only (offline).")
    parser.add_argument("--trust_remote_code", action="store_true",
                        help="trust_remote_code for transformers")

    parser.add_argument("--pinv_rcond", type=float, default=0.0,
                        help="rcond for torch.linalg.pinv")
    parser.add_argument("--ridge_lambda", type=float, default=1e-3)

    parser.add_argument("--output_path", type=str, required=True,
                        help="Where to save predictors pt. Structure matches training output.")
    parser.add_argument("--skip_layer0", action="store_true",
                        help="Match training script: do not save layer0 predictor. (recommended)")
    args = parser.parse_args()

    dtype = str_to_dtype(args.torch_dtype)

    if args.device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.local_files_only:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

    config = transformers.AutoConfig.from_pretrained(
        args.model_name,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    config.use_cache = False

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_name,
        config=config,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        device_map=None,
    )

    model = model.to(device)
    model.eval()

    W_base_K, b_base_K, W_base_V, b_base_V = compute_wbase_from_model(
        model,
        pinv_rcond=args.pinv_rcond,
        ridge_lambda=args.ridge_lambda,
    )

    pred_dtype = next(model.parameters()).dtype
    key_predictors, value_predictors = build_predictors_from_wbase(
        W_base_K, b_base_K, W_base_V, b_base_V,
        device=device, dtype=pred_dtype,
        skip_layer0=args.skip_layer0
    )

    torch.save(
        dict(
            key_predictors={l: m.cpu() for l, m in key_predictors.items()},
            value_predictors={l: m.cpu() for l, m in value_predictors.items()},
        ),
        args.output_path
    )
    print("Saved weight-constructed predictors to:", args.output_path)
    print("key_predictors layers:", (min(key_predictors.keys()), max(key_predictors.keys())) if key_predictors else "EMPTY")
    print("value_predictors layers:", (min(value_predictors.keys()), max(value_predictors.keys())) if value_predictors else "EMPTY")


if __name__ == "__main__":
    main()
