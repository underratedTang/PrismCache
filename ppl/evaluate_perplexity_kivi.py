# evaluate_perplexity_kivi.py
from typing import Optional, Callable
from types import SimpleNamespace
import argparse
import random
import numpy as np

import torch
import transformers
from torch import nn as nn
from tqdm import tqdm
from transformers import DynamicCache
from datasets import load_dataset

from kivi.models.llama_kivi import LlamaForCausalLM_KIVI # llama
from kivi.models.qwen_kivi import Qwen2ForCausalLM_KIVI # qwen


@torch.no_grad()
def evaluate_perplexity(
        model: nn.Module, data: torch.Tensor, seqlen: int, device: torch.device,
        amp_dtype: Optional[torch.dtype] = None, step_size: Optional[int] = None,
        cache_factory: Optional[Callable[[], DynamicCache]] = None
        ) -> float:
    
    if step_size is None:
        step_size = seqlen
    inps = [data[:, start : start + seqlen]
            for start in range(0, data.shape[1], seqlen) if start + seqlen < data.shape[1]
            ]  # ignore last incomplete sequence as in the GPTQ paper
    # m = 3
    # inps = inps[:m]

    num_sequences_without_padding = len(inps)

    total_nll_and_tokens = torch.tensor([0.0, 0.0], dtype=torch.float64, device=device)
    total_nll, total_tokens = total_nll_and_tokens[0], total_nll_and_tokens[1]

    for sequence_index, input_ids in enumerate(tqdm(inps, desc="Evaluating perplexity")):
        input_ids = input_ids.to(device)
        with torch.amp.autocast("cuda", enabled=amp_dtype is not None, dtype=amp_dtype or torch.float32):
            if cache_factory is None:
                cache = DynamicCache()
            else:
                cache = cache_factory()
            dtype = amp_dtype or next(model.parameters()).dtype
            lm_logits = torch.zeros(
                    (input_ids.shape[0], input_ids.shape[1], model.get_output_embeddings().out_features), device=device, dtype=dtype)
            for i in range(0, input_ids.shape[1], step_size):
                out = model(input_ids[:, i: i + step_size], use_cache=True, past_key_values=cache)
                assert out.past_key_values is cache

                if not torch.isfinite(out.logits).all():
                    print(

                        f"[bad logits] seq={sequence_index}, chunk_start={i}, "

                        f"nan={torch.isnan(out.logits).any().item()}, "

                        f"inf={torch.isinf(out.logits).any().item()}, "

                        f"min={out.logits.nan_to_num().min().item()}, "

                        f"max={out.logits.nan_to_num().max().item()}"

                    )

                    raise RuntimeError("KIVI produced non-finite logits")

                lm_logits[:, i: i + step_size, ...] = out.logits

        if sequence_index < num_sequences_without_padding:
            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:]
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            total_nll += loss.float() * shift_labels.numel()
            total_tokens += shift_labels.numel()
        else:
            raise RuntimeError

    ppl = torch.exp(total_nll / total_tokens)
    return ppl.item()


class KIVICacheAdapter:
    """
    KIVI The official implementation uses legacy tuple cache：

        past_key_values = tuple(layer_cache)

    but AquaKV evaluate_perplexity() requires:

        out.past_key_values is cache

    Use an external cache object to hold the KIVI legacy cache.
    The wrapper updates cache.legacy_cache in-place after each forward,
    and returns the same cache object as out.past_key_values.
    """

    def __init__(self):
        self.legacy_cache = None

    def reset(self):
        self.legacy_cache = None


class KIVIModelForPPLWrapper(nn.Module):
    """
    Adapt the KIVI model to the AquaKV-style evaluate_perplexity().

    Note:
    - Do not change KIVI attention / quantization logic;
    - Only convert cache input/output interfaces;
    - get_output_embeddings() forward to the underlying model。
    """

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
        if isinstance(past_key_values, KIVICacheAdapter):
            cache_adapter = past_key_values
            kivi_past_key_values = cache_adapter.legacy_cache
        else:
            cache_adapter = None
            kivi_past_key_values = past_key_values

        out = self.model(
            input_ids=input_ids,
            use_cache=use_cache,
            past_key_values=kivi_past_key_values,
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


def str_to_torch_dtype(dtype: str):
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
    torch.cuda.manual_seed_all(seed)


def make_arg_parser():
    parser = argparse.ArgumentParser(add_help=True)

    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Path or HF name of the LLaMA model.",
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
        help=(
            "Tokens processed per forward pass. "
            "For stricter cache-only evaluation use 1; "
            "32 matches KIVI residual_length commonly used in the repo."
        ),
    )
    parser.add_argument(
        "--k_bits",
        type=int,
        default=2,
        choices=[2, 4],
        help="KIVI key bits.",
    )
    parser.add_argument(
        "--v_bits",
        type=int,
        default=2,
        choices=[2, 4],
        help="KIVI value bits.",
    )
    parser.add_argument(
        "--group_size",
        type=int,
        default=32,
        help="KIVI quantization group size.",
    )
    parser.add_argument(
        "--residual_length",
        type=int,
        default=32,
        help="Number of recent full-precision KV tokens retained by KIVI.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="wikitext2",
        choices=["wikitext2", "c4"],
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--amp_dtype",
        type=str,
        default=None,
        choices=[None, "float16", "bfloat16"],
        help="Optional autocast dtype during evaluation.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
    )
    parser.add_argument(
        "--prefix_size",
        type=int,
        default=0,
        help="Number of initial tokens kept in full precision.",
    )

    return parser


def load_eval_tokens(args, tokenizer):
    if args.dataset == "wikitext2":
        testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(testdata["text"])
        testenc = tokenizer(text, return_tensors="pt")["input_ids"]
        return testenc

    if args.dataset == "c4":
        testdata = load_dataset(
            "allenai/c4",
            "en",
            split="validation",
            streaming=False,
        )
        text = "\n\n".join(testdata[:1100]["text"])
        testenc = tokenizer(text, return_tensors="pt")["input_ids"]
        return testenc

    raise ValueError(f"Unsupported dataset: {args.dataset}")


def main():
    args = make_arg_parser().parse_args()
    seed_everything(args.seed)

    torch.set_num_threads(min(16, torch.get_num_threads()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = str_to_torch_dtype(args.torch_dtype)

    config = transformers.LlamaConfig.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
    ) # llama
    # config = transformers.AutoConfig.from_pretrained(
    #     args.model_name,
    #     trust_remote_code=args.trust_remote_code,
    # )# qwen

    config.k_bits = args.k_bits
    config.v_bits = args.v_bits
    config.group_size = args.group_size
    config.residual_length = args.residual_length
    config.use_flash = True

    config.prefix_size = args.prefix_size
    
    # Add automatic group_size check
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

    base_model = LlamaForCausalLM_KIVI.from_pretrained(
        pretrained_model_name_or_path=args.model_name,
        config=config,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        device_map="auto",
    ) # llama
    # base_model = Qwen2ForCausalLM_KIVI.from_pretrained(
    #     pretrained_model_name_or_path=args.model_name,
    #     config=config,
    #     torch_dtype=torch_dtype,
    #     low_cpu_mem_usage=True,
    #     device_map="auto",
    # ) # qwen
    base_model.eval()

    model = KIVIModelForPPLWrapper(base_model)
    print(model)
    model.eval()

    testenc = load_eval_tokens(args, tokenizer)

    if args.amp_dtype is None:
        amp_dtype = None
    else:
        amp_dtype = str_to_torch_dtype(args.amp_dtype)

    cache_factory = KIVICacheAdapter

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
        f"K bits: {args.k_bits}\n"
        f"V bits: {args.v_bits}\n"
        f"Group size: {args.group_size}\n"
        f"Residual length: {args.residual_length}\n"
        f"Model seqlen: {args.model_seqlen}\n"
        f"Chunk size: {args.chunk_size}\n"
        f"WikiText-2 perplexity: {ppl}\n"
    )


if __name__ == "__main__":
    main()