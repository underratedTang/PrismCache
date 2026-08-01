import os
import sys
import json
import time
import random
import argparse
import importlib
import socket

import numpy as np
import torch
from tqdm import tqdm
from datasets import load_dataset

import transformers
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    LlamaTokenizer,
    LlamaForCausalLM,
)
import torch.distributed as dist
import torch.multiprocessing as mp

from LongBench.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
from LongBench.eval import collect_all_results

from pathlib import Path

QUANT_BITS = 1  # kept for consistency with evaluate_longbench_aquakv.py

DATASETS = [
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "passage_retrieval_en",
    "2wikimqa",
    "musique",
    "gov_report",
    "qmsum",
    "multi_news",
    "trec",
    "triviaqa",
    "samsum",
    "passage_count",
    "hotpotqa",
]

MODELS = [
    "llama2-7b-chat-4k",
    "llama2-13b-chat-4k",
    "longchat-v1.5-7b-32k",
    "xgen-7b-8k",
    "internlm-7b-8k",
    "chatglm2-6b",
    "chatglm2-6b-32k",
    "chatglm3-6b-32k",
    "vicuna-v1.5-7b-16k",
    "llama-3.2-1B",
    "llama-3.2-3B-test",
    "llama-3.2-3B",
    "llama-3.1-8B",
    "llama-3.1-70B",
    "llama-3.2-1B-Instruct",
    "llama-3.2-3B-Instruct",
    "llama-3.1-8B-Instruct",
    "llama-3.1-70B-Instruct",
    "Qwen2.5-0.5B-Instruct",
    "Qwen2.5-3B-Instruct",
    "Qwen2.5-7B-Instruct",
    "Qwen2.5-72B-Instruct",
]


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None, choices=MODELS)
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--out_path", type=str, default="./pred", help="save predictions to this path")

    # XQuant settings.
    parser.add_argument(
        "--xquant_root",
        type=str,
        default=os.environ.get(
            "XQUANT_ROOT",
            str(Path(__file__).resolve().parent / "xquant"),
        ),
        help="Path to the local XQuant directory.",
    )
    parser.add_argument("--k_bits", type=int, default=2)
    parser.add_argument("--v_bits", type=int, default=2)
    parser.add_argument("--group_size", type=int, default=32)
    parser.add_argument(
        "--residual_length",
        type=int,
        default=128,
        help="Accumulate at least this many recent/residual tokens before quantizing.",
    )
    parser.add_argument(
        "--prefix_size",
        type=int,
        default=4,
        help="The number of first tokens that will not be quantized, because of attention sink.",
    )
    parser.add_argument(
        "--annotation",
        type=str,
        default="0_0_0_0_0_0",
        help="XQuant annotation: kq_vq_km_vm_eta1_idx_eta2_idx",
    )
    parser.add_argument(
        "--no_flash_attn",
        action="store_true",
        help="Disable flash attention. Do not use this for llama_xquant.py.",
    )

    parser.add_argument("-e", dest="e", action="store_true")
    parser.add_argument("-a", dest="all", action="store_true", help="Evaluate on slow tasks as well")
    parser.add_argument("--datasets", type=str, default=None)

    return parser.parse_args(args)


# This is the customized building prompt for chat models
def build_chat(tokenizer, prompt, model_name):
    if "chatglm3" in model_name:
        prompt = tokenizer.build_chat_input(prompt)
    elif "chatglm" in model_name:
        prompt = tokenizer.build_prompt(prompt)
    elif "llama2" in model_name:
        prompt = f"[INST]{prompt}[/INST]"
    elif "xgen" in model_name:
        header = (
            "A chat between a curious human and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the human's questions.\n\n"
        )
        prompt = header + f" ### Human: {prompt}\n###"
    elif "internlm" in model_name:
        prompt = f"<|User|>:{prompt}<eoh>\n<|Bot|>:"
    elif model_name.lower().endswith("instruct"):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

        bos = tokenizer.bos_token
        if bos is not None and prompt.startswith(bos):
            prompt = prompt[len(bos):]

    return prompt


def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def _add_xquant_to_syspath(xquant_root):
    if not os.path.isdir(xquant_root):
        raise FileNotFoundError(
            f"XQuant repo not found: {xquant_root}."
        )
    if xquant_root not in sys.path:
        sys.path.insert(0, xquant_root)


def _infer_xquant_family(model_name, config):
    model_type = str(getattr(config, "model_type", "")).lower()
    name = model_name.lower()

    if "qwen" in model_type or "qwen" in name:
        return "qwen2"
    if "llama" in model_type or "llama" in name:
        return "llama"

    raise NotImplementedError(
        f"Could not infer XQuant model family for model_name={model_name!r}, "
        f"config.model_type={model_type!r}"
    )


def _import_xquant_model_class(xquant_root, family):
    _add_xquant_to_syspath(xquant_root)

    if family == "llama":
        module = importlib.import_module("models.llama_xquant")
        return getattr(module, "LlamaForCausalLM_XQuant")

    if family == "qwen2":
        module = importlib.import_module("models.qwen2_xquant")

        # Prefer the explicit XQuant class name when present.
        if hasattr(module, "Qwen2ForCausalLM_XQuant"):
            return getattr(module, "Qwen2ForCausalLM_XQuant")

        # Some local XQuant forks keep the original class name.
        if hasattr(module, "Qwen2ForCausalLM"):
            return getattr(module, "Qwen2ForCausalLM")

        raise AttributeError(
            "models.qwen2_xquant has neither Qwen2ForCausalLM_XQuant nor Qwen2ForCausalLM"
        )

    raise NotImplementedError(f"Unknown XQuant family: {family}")


def _prepare_xquant_config(path, model_name, args):
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)

    # XQuant model files read these fields from config.
    config.k_bits = args.k_bits
    config.v_bits = args.v_bits
    config.group_size = args.group_size
    config.residual_length = args.residual_length
    config.prefix_size = args.prefix_size
    config.annotation = str(args.annotation).strip()
    config.use_cache = True
    config.output_attentions = False
    config.output_hidden_states = False

    config.use_cache = True
    config.output_attentions = False
    config.output_hidden_states = False

    # llama_xquant.py uses config._flash_attn_2_enabled to avoid huge 4D masks.
    config.use_flash = not args.no_flash_attn
    config._flash_attn_2_enabled = not args.no_flash_attn
    if not args.no_flash_attn:
        config._attn_implementation = "flash_attention_2"

    return config



def _make_xquant_logits_trim_wrapper(base_cls):
    """Return an XQuant subclass that returns only last-token logits during generation.

    This avoids the LongBench OOM in transformers.generate():
        outputs.logits.clone()[:, -1, :]

    We do NOT chunk the prefill. Full prefill should stay inside XQuant's own
    flash-attention path. Chunking with past_key_values forces llama_xquant.py
    into its decode path, where it materializes [heads, q_len, kv_len]
    attention weights and can OOM.
    """

    class XQuantWithLastLogitsOnly(base_cls):
        def forward(self, *args, **kwargs):
            outputs = super().forward(*args, **kwargs)
            logits = getattr(outputs, "logits", None)
            if logits is not None and logits.dim() == 3 and logits.shape[1] > 1:
                outputs.logits = logits[:, -1:, :].contiguous()
            return outputs

    return XQuantWithLastLogitsOnly

def load_model_and_tokenizer(path, model_name, device, args):
    if args.quantize:
        config = _prepare_xquant_config(path, model_name, args)
        family = _infer_xquant_family(model_name, config)

        if family == "llama" and args.no_flash_attn:
            raise ValueError(
                "llama_xquant.py requires flash attention. Remove --no_flash_attn."
            )

        XQuantBaseForCausalLM = _import_xquant_model_class(args.xquant_root, family)
        XQuantForCausalLM = _make_xquant_logits_trim_wrapper(XQuantBaseForCausalLM)

        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs = dict(
            config=config,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        if not args.no_flash_attn:
            load_kwargs["attn_implementation"] = "flash_attention_2"

        model = XQuantForCausalLM.from_pretrained(path, **load_kwargs).to(device)

    elif "chatglm" in model_name or "internlm" in model_name or "xgen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(device)
    elif "llama2" in model_name:
        replace_llama_attn_with_flash_attn()
        tokenizer = LlamaTokenizer.from_pretrained(path)
        model = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(device)
    elif "llama-3.1" in model_name or "llama-3.2" in model_name or "Qwen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(device)
    else:
        raise NotImplementedError(f"Could not load {model_name}")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model = model.eval()
    return model, tokenizer


def get_pred(rank, world_size, data, max_length, max_gen, prompt_format, dataset, model_name, model2path, out_path, args):
    free_port = find_free_port()
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(free_port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    device = torch.device(f"cuda:{rank}")
    model, tokenizer = load_model_and_tokenizer(model2path[model_name], model_name, device, args)

    for json_obj in tqdm(data):
        torch.cuda.empty_cache()

        prompt = prompt_format.format(**json_obj)

        # truncate to fit max_length
        # We truncate in the middle, since the left and right side may contain crucial instructions.
        tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        if "chatglm3" in model_name:
            tokenized_prompt = tokenizer(
                prompt,
                truncation=False,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids[0]

        if len(tokenized_prompt) > max_length:
            half = int(max_length / 2)
            prompt = tokenizer.decode(
                tokenized_prompt[:half],
                skip_special_tokens=True,
            ) + tokenizer.decode(
                tokenized_prompt[-half:],
                skip_special_tokens=True,
            )

        if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]:
            prompt = build_chat(tokenizer, prompt, model_name)

        if "chatglm3" in model_name:
            if dataset in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]:
                input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
            else:
                input = prompt.to(device)
        else:
            input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)

        context_length = input.input_ids[0].shape[-1]

        if dataset == "samsum":
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                min_length=context_length + 1,
                eos_token_id=[
                    tokenizer.eos_token_id,
                    tokenizer.encode("\n", add_special_tokens=False)[-1],
                ],
                use_cache=True,
            )[0]
        else:
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                use_cache=True,
            )[0]

        pred = tokenizer.decode(output[context_length:], skip_special_tokens=True)
        pred = post_process(pred, model_name)

        with open(out_path, "a", encoding="utf-8") as f:
            json.dump(
                {
                    "pred": pred,
                    "answers": json_obj["answers"],
                    "all_classes": json_obj["all_classes"],
                    "length": json_obj["length"],
                },
                f,
                ensure_ascii=False,
            )
            f.write("\n")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    time_started = time.time()
    seed_everything(42)
    args = parse_args()

    world_size = 1
    mp.set_start_method("spawn", force=True)

    model2path = json.load(open("LongBench/config/model2path.json", "r"))
    model2maxlen = json.load(open("LongBench/config/model2maxlen.json", "r"))

    model_name = args.model
    max_length = model2maxlen[model_name]

    if args.all:
        datasets = DATASETS
    else:
        assert args.datasets is not None
        datasets = [ds.strip() for ds in args.datasets.split(",")]
        for dataset in datasets:
            if dataset not in DATASETS:
                raise ValueError(f"dataset {dataset} not supported")

    # We design specific prompt format and max generation length for each task.
    dataset2prompt = json.load(open("LongBench/config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("LongBench/config/dataset2maxlen.json", "r"))

    # args.out_path should be set by shell:
    #   normal LongBench: eval_longbench_out/xquant/{model}/pred
    #   LongBench-E:     eval_longbench_out/xquant/{model}/pred_e
    os.makedirs(args.out_path, exist_ok=True)

    for dataset in datasets:
        print(f"\n===== Running dataset: {dataset} =====", flush=True)
        t0 = time.time()

        out_path = f"{args.out_path}/{dataset}.jsonl"
        if os.path.exists(out_path):
            print(f"===== Skip {dataset}, already exists =====", flush=True)
            continue

        if args.e:
            data = load_dataset(
                "THUDM/LongBench",
                f"{dataset}_e",
                split="test",
                trust_remote_code=True,
            )
        else:
            data = load_dataset(
                "THUDM/LongBench",
                dataset,
                split="test",
                trust_remote_code=True,
            )

        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        data_all = [data_sample for data_sample in data]
        data_subsets = [data_all[i::world_size] for i in range(world_size)]
        processes = []

        for rank in range(world_size):
            p = mp.Process(
                target=get_pred,
                args=(
                    rank,
                    world_size,
                    data_subsets[rank],
                    max_length,
                    max_gen,
                    prompt_format,
                    dataset,
                    model_name,
                    model2path,
                    out_path,
                    args,
                ),
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        for p in processes:
            assert p.exitcode == 0

        print(f"===== Done {dataset}, time: {time.time() - t0:.1f}s =====", flush=True)

    print("Total time took: ", time.time() - time_started)

    result_name = "result_e.json" if args.e else "result.json"
    result_inp_path = f"{args.out_path}/"
    result_out_path = f"{args.out_path}/../{result_name}"
    collect_all_results(result_inp_path, result_out_path, args_e=args.e)
