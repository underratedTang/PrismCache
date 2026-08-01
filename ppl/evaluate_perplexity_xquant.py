# evaluate_perplexity_xquant.py
from typing import Optional, Callable, Tuple
from types import SimpleNamespace
import argparse
import importlib
import random
import numpy as np
import os
from pathlib import Path
import sys

XQUANT_ROOT = str(Path(__file__).resolve().parent / "xquant")

if XQUANT_ROOT not in sys.path:
    sys.path.insert(0, XQUANT_ROOT)

import torch
import transformers
from torch import nn as nn
from tqdm import tqdm
from transformers import DynamicCache
from datasets import load_dataset


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    data: torch.Tensor,
    seqlen: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    step_size: Optional[int] = None,
    cache_factory: Optional[Callable[[], DynamicCache]] = None,
) -> float:
    
    if step_size is None:
        step_size = seqlen

    inps = [
        data[:, start : start + seqlen]
        for start in range(0, data.shape[1], seqlen)
        if start + seqlen < data.shape[1]
    ]  # ignore last incomplete sequence as in the GPTQ paper

    # m = 3
    # inps = inps[:m]

    num_sequences_without_padding = len(inps)
    if num_sequences_without_padding == 0:
        raise ValueError(
            f"No complete sequence found: data length={data.shape[1]}, seqlen={seqlen}. "
            "Use a smaller --model_seqlen or a larger evaluation dataset."
        )

    total_nll_and_tokens = torch.tensor([0.0, 0.0], dtype=torch.float64, device=device)
    total_nll, total_tokens = total_nll_and_tokens[0], total_nll_and_tokens[1]

    for sequence_index, input_ids in enumerate(tqdm(inps, desc="Evaluating perplexity")):
        input_ids = input_ids.to(device)
        with torch.amp.autocast(
            "cuda",
            enabled=amp_dtype is not None and device.type == "cuda",
            dtype=amp_dtype or torch.float32,
        ):
            cache = DynamicCache() if cache_factory is None else cache_factory()
            dtype = amp_dtype or next(model.parameters()).dtype
            lm_logits = torch.zeros(
                (
                    input_ids.shape[0],
                    input_ids.shape[1],
                    model.get_output_embeddings().out_features,
                ),
                device=device,
                dtype=dtype,
            )
            for i in range(0, input_ids.shape[1], step_size):
                out = model(
                    input_ids[:, i : i + step_size],
                    use_cache=True,
                    past_key_values=cache,
                )
                assert out.past_key_values is cache
                lm_logits[:, i : i + step_size, ...] = out.logits

        if sequence_index < num_sequences_without_padding:
            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:]
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            total_nll += loss.float() * shift_labels.numel()
            total_tokens += shift_labels.numel()
        else:
            raise RuntimeError

    ppl = torch.exp(total_nll / total_tokens)
    return ppl.item()


class XQuantCacheAdapter:
    """
    XQuant official implementation returns and consumes legacy list/tuple cache.
    This adapter lets evaluate_perplexity() keep using
    `assert out.past_key_values is cache` without changing the evaluator.
    """

    def __init__(self):
        self.legacy_cache = None

    def reset(self):
        self.legacy_cache = None


class XQuantModelForPPLWrapper(nn.Module):
    """Interface adapter only. It does not change XQuant attention / quantization."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    @property
    def config(self):
        return self.model.config

    def get_output_embeddings(self):
        return self.model.get_output_embeddings()

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = True,
        past_key_values=None,
        **kwargs,
    ):
        if isinstance(past_key_values, XQuantCacheAdapter):
            cache_adapter = past_key_values
            xquant_past_key_values = cache_adapter.legacy_cache
        else:
            cache_adapter = None
            xquant_past_key_values = past_key_values

        out = self.model(
            input_ids=input_ids,
            use_cache=use_cache,
            past_key_values=xquant_past_key_values,
            **kwargs,
        )

        if cache_adapter is not None:
            cache_adapter.legacy_cache = out.past_key_values
            return SimpleNamespace(
                loss=getattr(out, "loss", None),
                logits=out.logits,
                past_key_values=cache_adapter,
                hidden_states=getattr(out, "hidden_states", None),
                attentions=getattr(out, "attentions", None),
            )

        return out


def str_to_torch_dtype(dtype: Optional[str]):
    if dtype is None:
        return None
    if dtype == "auto":
        return "auto"
    if dtype == "float16":
        return torch.float16
    if dtype == "float32":
        return torch.float32
    if dtype == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {dtype}")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def import_xquant_model_class(model_type: str):
    """
    Supports the official XQuant repo layout:
        models/qwen2_xquant.py -> Qwen2ForCausalLM_XQuant
    If you add llama_xquant.py locally, this loader will also try it.
    """
    if model_type == "qwen2":
        candidates = [
            ("models.qwen2_xquant", "Qwen2ForCausalLM_XQuant"),
            ("xquant.models.qwen2_xquant", "Qwen2ForCausalLM_XQuant"),
        ]
    elif model_type == "llama":
        candidates = [
            ("models.llama_xquant", "LlamaForCausalLM_XQuant"),
            ("xquant.models.llama_xquant", "LlamaForCausalLM_XQuant"),
        ]
    else:
        raise ValueError(f"Unsupported model_type={model_type}. Use qwen2 or llama.")

    errors = []
    for module_name, class_name in candidates:
        try:
            module = importlib.import_module(module_name)
            return getattr(module, class_name)
        except Exception as exc:
            errors.append(f"{module_name}.{class_name}: {repr(exc)}")

    raise ImportError(
        "Cannot import XQuant model class. Run this script at the XQuant repo root, "
        "or add the repo root to PYTHONPATH. Tried:\n" + "\n".join(errors)
    )


def parse_annotation(annotation: str) -> Tuple[int, int, int, int, int, int]:
    parts = annotation.split("_")
    if len(parts) != 6:
        raise ValueError(
            "XQuant annotation must have 6 fields: "
            "kq_vq_km_vm_eta1_idx_eta2_idx. "
            f"Got {annotation!r}."
        )
    try:
        kq, vq, km, vm, eta1_idx, eta2_idx = [int(x) for x in parts]
    except ValueError as exc:
        raise ValueError(
            "XQuant annotation fields must be integers: "
            "kq_vq_km_vm_eta1_idx_eta2_idx. "
            f"Got {annotation!r}."
        ) from exc
    return kq, vq, km, vm, eta1_idx, eta2_idx


def build_or_validate_annotation(args, num_layers: int) -> str:
    if args.annotation is None:
        annotation = (
            f"{args.kq}_{args.vq}_{args.km}_{args.vm}_"
            f"{args.eta1_idx}_{args.eta2_idx}"
        )
    else:
        annotation = args.annotation

    kq, vq, km, vm, eta1_idx, eta2_idx = parse_annotation(annotation)

    for name, value in [("kq", kq), ("vq", vq), ("km", km), ("vm", vm)]:
        if value < 0 or value > num_layers:
            raise ValueError(f"{name}={value} out of range [0, {num_layers}].")
        if value % 2 != 0:
            raise ValueError(
                f"{name}={value} should be even. The current XQuant code uses "
                "G=2, k=0 sharing; odd split points can make a layer decode a "
                "previous layer's packed cache with the wrong bit-width."
            )

    if eta1_idx not in (0, 1, 2):
        raise ValueError("eta1_idx must be one of {0, 1, 2}: 0->0.0, 1->1/6, 2->0.2.")
    if eta2_idx not in (0, 1, 2):
        raise ValueError("eta2_idx must be one of {0, 1, 2}: 0->0.0, 1->0.045, 2->0.05.")

    return annotation


def make_arg_parser():
    parser = argparse.ArgumentParser(add_help=True)

    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Path or HF name of the model.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="qwen2",
        choices=["qwen2", "llama"],
        help="XQuant model implementation to import.",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="float16",
        choices=["auto", "float16", "float32", "bfloat16"],
    )
    parser.add_argument(
        "--model_seqlen",
        type=int,
        default=8192,
        help="Sequence length for GPTQ-style PPL chunks.",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=32,
        help="Tokens processed per forward pass; matches KIVI/XQuant PPL style.",
    )

    # XQuant uses paper-style mixed 1-bit/2-bit KV quantization.
    # Actual per-layer bit-width is controlled by kq/vq, not by global bit flags.
    parser.add_argument(
        "--group_size",
        type=int,
        default=32,
        help="Quantization group size. XQuant/KIVI paper setting is 32.",
    )
    parser.add_argument(
        "--residual_length",
        type=int,
        default=128,
        help="Recent full-precision KV residual length. XQuant/KIVI paper setting is 128.",
    )
    parser.add_argument(
        "--kq",
        type=int,
        default=30,
        help="Lower kq K layers use 2-bit; higher K layers use 1-bit.",
    )
    parser.add_argument(
        "--vq",
        type=int,
        default=2,
        help="Lower vq V layers use 2-bit; higher V layers use 1-bit.",
    )
    parser.add_argument(
        "--km",
        type=int,
        default=32,
        help="Start layer for K cross-layer compression. num_layers disables K sharing.",
    )
    parser.add_argument(
        "--vm",
        type=int,
        default=16,
        help="Start layer for V cross-layer compression. num_layers disables V sharing.",
    )
    parser.add_argument(
        "--eta1_idx",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Calibration index for 1-bit: 0->0.0, 1->1/6, 2->0.2.",
    )
    parser.add_argument(
        "--eta2_idx",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Calibration index for 2-bit: 0->0.0, 1->0.045, 2->0.05.",
    )
    parser.add_argument(
        "--annotation",
        type=str,
        default=None,
        help=(
            "Raw XQuant annotation string in the 6-field format "
            "kq_vq_km_vm_eta1_idx_eta2_idx. If omitted, the script builds "
            "it from --kq --vq --km --vm --eta1_idx --eta2_idx."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="wikitext2",
        choices=["wikitext2", "c4"],
        help="Use wikitext2 to match standard quantization PPL scripts; c4 is optional.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--amp_dtype",
        type=str,
        default=None,
        choices=[None, "float16", "bfloat16"],
        help="Optional autocast dtype during evaluation.",
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument(
        "--no_quant",
        action="store_true",
        help="Use vanilla AutoModelForCausalLM with DynamicCache for full-cache baseline.",
    )

    return parser


def load_eval_tokens(args, tokenizer):
    if args.dataset == "wikitext2":
        testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(testdata["text"])
        return tokenizer(text, return_tensors="pt")["input_ids"]

    if args.dataset == "c4":
        testdata = load_dataset(
            "allenai/c4",
            "en",
            split="validation",
            streaming=False,
        )
        text = "\n\n".join(testdata[:1100]["text"])
        return tokenizer(text, return_tensors="pt")["input_ids"]

    raise ValueError(f"Unsupported dataset: {args.dataset}")


def main():
    args = make_arg_parser().parse_args()
    seed_everything(args.seed)

    torch.set_num_threads(min(16, torch.get_num_threads()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = str_to_torch_dtype(args.torch_dtype)

    config = transformers.AutoConfig.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
    )

    num_layers = getattr(config, "num_hidden_layers", None)
    if num_layers is None:
        raise ValueError("Model config has no num_hidden_layers; cannot validate XQuant annotation.")

    annotation = build_or_validate_annotation(args, num_layers=num_layers)

    # XQuant/KIVI config fields used by the model code.
    # Per-layer K/V bit-width is controlled by config.annotation (kq/vq split).
    config.group_size = args.group_size
    config.residual_length = args.residual_length
    config.use_cache = True
    config.use_flash = True
    config._attn_implementation = "flash_attention_2"
    config.annotation = annotation

    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads
    if head_dim % args.group_size != 0:
        raise ValueError(
            f"group_size={args.group_size} must divide head_dim={head_dim}. "
            f"Use a divisor of {head_dim}."
        )

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=False,
        trust_remote_code=args.trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.no_quant:
        base_model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_name,
            config=config,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            device_map="auto",
            trust_remote_code=args.trust_remote_code,
        )
        model = base_model
        cache_factory = None
    else:
        XQuantForCausalLM = import_xquant_model_class(args.model_type)
        base_model = XQuantForCausalLM.from_pretrained(
            pretrained_model_name_or_path=args.model_name,
            config=config,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
        model = XQuantModelForPPLWrapper(base_model)
        cache_factory = XQuantCacheAdapter

    base_model.eval()
    model.eval()

    testenc = load_eval_tokens(args, tokenizer)

    amp_dtype = None if args.amp_dtype is None else str_to_torch_dtype(args.amp_dtype)

    ppl = evaluate_perplexity(
        model=model,
        data=testenc,
        seqlen=args.model_seqlen,
        device=device,
        amp_dtype=amp_dtype,
        step_size=args.chunk_size,
        cache_factory=cache_factory,
    )

    print(
        "\n"
        f"Dataset: {args.dataset}\n"
        f"Model: {args.model_name}\n"
        f"Model type: {args.model_type}\n"
        f"Quantized: {not args.no_quant}\n"
        f"Group size: {args.group_size}\n"
        f"Residual length: {args.residual_length}\n"
        f"Annotation: {config.annotation}\n"
        f"Model seqlen: {args.model_seqlen}\n"
        f"Chunk size: {args.chunk_size}\n"
        f"{args.dataset} perplexity: {ppl}\n"
    )


if __name__ == "__main__":
    main()
