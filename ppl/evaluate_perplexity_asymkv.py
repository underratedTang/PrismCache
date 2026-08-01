# evaluate_perplexity_asymkv.py
from typing import Optional, Callable
from functools import partial

import torch
import transformers
from torch import nn
from tqdm import tqdm
from datasets import load_dataset
from transformers import DynamicCache

from asymkv.cache_utils_asymkv import (
    TreatPrefixSeparately,
    AsymKVRecentBufferCache,
    AsymKVQuantizedChunkCache,
)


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
    """
    Perplexity evaluation as per GPTQ-style quantization evaluation.
    Keep this function identical to the AquaKV evaluation path.
    """

    if step_size is None:
        step_size = seqlen

    inps = [
        data[:, start: start + seqlen]
        for start in range(0, data.shape[1], seqlen)
        if start + seqlen < data.shape[1]
    ]

    # m = 3
    # inps = inps[:m]

    num_sequences_without_padding = len(inps)

    total_nll_and_tokens = torch.tensor(
        [0.0, 0.0],
        dtype=torch.float64,
        device=device,
    )
    total_nll, total_tokens = total_nll_and_tokens[0], total_nll_and_tokens[1]

    for sequence_index, input_ids in enumerate(tqdm(inps, desc="Evaluating perplexity")):
        input_ids = input_ids.to(device)

        with torch.amp.autocast(
            "cuda",
            enabled=amp_dtype is not None,
            dtype=amp_dtype or torch.float32,
        ):
            if cache_factory is None:
                cache = DynamicCache()
            else:
                cache = cache_factory()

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
                    input_ids[:, i: i + step_size],
                    use_cache=True,
                    past_key_values=cache,
                )
                assert out.past_key_values is cache
                lm_logits[:, i: i + step_size, ...] = out.logits

        if sequence_index < num_sequences_without_padding:
            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:]

            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
            )

            total_nll += loss.float() * shift_labels.numel()
            total_tokens += shift_labels.numel()
        else:
            raise RuntimeError

    ppl = torch.exp(total_nll / total_tokens)
    return ppl.item()


def str_to_torch_dtype(dtype: str):
    if dtype == "auto":
        return "auto"
    if dtype == "float16":
        return torch.float16
    if dtype == "float32":
        return torch.float32
    if dtype == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported torch_dtype: {dtype}")


def make_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(add_help=True)

    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Path or HF name of the Llama-style causal LM.",
    )

    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "float32", "bfloat16"],
    )

    parser.add_argument(
        "--model_seqlen",
        type=int,
        default=2048,
        help="Sequence length for PPL evaluation.",
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=32,
        help="Number of tokens processed in one forward pass.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="wikitext2",
        choices=["wikitext2"],
    )

    # AsymKV core parameters
    parser.add_argument(
        "--high_bits",
        type=int,
        default=2,
        help="Higher-bit quantization. Paper default: 2.",
    )

    parser.add_argument(
        "--low_bits",
        type=int,
        default=1,
        help="Lower-bit quantization. Paper default: 1.",
    )

    parser.add_argument(
        "--lk",
        type=int,
        default=16,
        help="First lk layers use high_bits for K. Remaining layers use low_bits.",
    )

    parser.add_argument(
        "--lv",
        type=int,
        default=0,
        help="First lv layers use high_bits for V. Remaining layers use low_bits.",
    )

    parser.add_argument(
        "--group_size",
        type=int,
        default=32,
        help="Quantization group size. Paper default: 32.",
    )

    # Fair comparison with AquaKV / attention sink / residual buffer
    parser.add_argument(
        "--prefix_size",
        type=int,
        default=4,
        help="First prefix tokens are kept in full precision.",
    )

    parser.add_argument(
        "--recent_buffer_size",
        type=int,
        default=128,
        help=(
            "Recent full-precision buffer size. "
            "Paper normal context: 128. Long context: 512."
        ),
    )

    parser.add_argument(
        "--no_quantize_k_residual",
        action="store_true",
        help="Keep K suffix chunks full precision.",
    )

    parser.add_argument(
        "--no_quantize_v_residual",
        action="store_true",
        help="Keep V suffix chunks full precision.",
    )

    parser.add_argument(
        "--no_quant",
        action="store_true",
        help="Disable KV quantization; use DynamicCache.",
    )

    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
    )

    return parser


def load_wikitext2(tokenizer):
    testdata = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="test",
    )
    testenc = tokenizer(
        "\n\n".join(testdata["text"]),
        return_tensors="pt",
    )["input_ids"]
    return testenc


def main():
    parser = make_arg_parser()
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(min(16, torch.get_num_threads()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch_dtype = str_to_torch_dtype(args.torch_dtype)

    config = transformers.AutoConfig.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
    )

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_name,
        config=config,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )
    print(model)
    model.eval()

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_name,
        config=config,
        padding_side="left",
        trust_remote_code=args.trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.dataset == "wikitext2":
        testenc = load_wikitext2(tokenizer)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    quantize_key_residual = not args.no_quantize_k_residual
    quantize_value_residual = not args.no_quantize_v_residual

    if args.no_quant:
        cache_factory = None
        print("KV cache: full precision DynamicCache")
    else:
        print(
            "KV cache: AsymKV\n"
            f"  high_bits={args.high_bits}, low_bits={args.low_bits}\n"
            f"  lk={args.lk}, lv={args.lv}\n"
            f"  group_size={args.group_size}\n"
            f"  prefix_size={args.prefix_size}\n"
            f"  recent_buffer_size={args.recent_buffer_size}\n"
            f"  quantize_key_residual={quantize_key_residual}\n"
            f"  quantize_value_residual={quantize_value_residual}\n"
            "  K quantization: per-channel, group over token dimension\n"
            "  V quantization: per-token, group over channel dimension"
        )

        cache_factory = lambda: TreatPrefixSeparately(
            prefix_size=args.prefix_size,
            prefix_cache=transformers.DynamicCache(),
            suffix_cache=AsymKVRecentBufferCache(
                config=model.config,
                min_buffer_size=args.recent_buffer_size,
                make_quantized_cache=partial(
                    AsymKVQuantizedChunkCache,
                    high_bits=args.high_bits,
                    low_bits=args.low_bits,
                    lk=args.lk,
                    lv=args.lv,
                    group_size=args.group_size,
                    quantize_key_residual=quantize_key_residual,
                    quantize_value_residual=quantize_value_residual,
                ),
            ),
        )

    ppl = evaluate_perplexity(
        model=model,
        data=testenc,
        seqlen=args.model_seqlen,
        device=device,
        amp_dtype=None,
        step_size=args.chunk_size,
        cache_factory=cache_factory,
    )

    print(f"WikiText-2 perplexity: {ppl}\n")


if __name__ == "__main__":
    main()