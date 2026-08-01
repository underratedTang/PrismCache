import os
import json
import socket
import time
import random
import argparse

from datasets import load_dataset
import torch
import transformers
import torch.distributed as dist
import torch.multiprocessing as mp

from transformers import (
    AutoTokenizer,
    LlamaTokenizer,
    LlamaForCausalLM,
    AutoModelForCausalLM,
)

from tqdm import tqdm
import numpy as np

from LongBench.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
from LongBench.eval import collect_all_results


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
    parser.add_argument(
        "--out_path",
        type=str,
        default="./pred",
        help="save predictions to this path",
    )

    parser.add_argument(
        "--dtype",
        type=str,
        default="fp16",
        choices=["fp16", "bf16"],
        help="dtype for no-quant baseline",
    )

    parser.add_argument(
        "-e",
        dest="e",
        action="store_true",
        help="Evaluate on LongBench-E",
    )
    parser.add_argument(
        "-a",
        dest="all",
        action="store_true",
        help="Evaluate on all tasks",
    )
    parser.add_argument("--datasets", type=str, default=None)

    # Kept only for compatibility with old AquaKV shell scripts.
    # They are ignored in this no-quant baseline script.
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--edenn_d", type=int, default=None)
    parser.add_argument("--edenn_n", type=int, default=None)
    parser.add_argument("--hadamard_groupsize", type=int, default=None)
    parser.add_argument("--prefix_size", type=int, default=4)
    parser.add_argument("--recent_buffer_size", type=int, default=128)
    parser.add_argument("--not_quantize_first_layer", action="store_true")
    parser.add_argument("--predictors_input_path", type=str, default=None)

    return parser.parse_args(args)


def get_torch_dtype(dtype_name):
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {dtype_name}")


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


def load_model_and_tokenizer(path, model_name, device, torch_dtype):
    if "chatglm" in model_name or "internlm" in model_name or "xgen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        ).to(device)

    elif "llama2" in model_name:
        replace_llama_attn_with_flash_attn()
        tokenizer = LlamaTokenizer.from_pretrained(path)
        model = LlamaForCausalLM.from_pretrained(
            path,
            torch_dtype=torch_dtype,
        ).to(device)

    elif "llama-3.1" in model_name or "llama-3.2" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        ).to(device)

    elif "Qwen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        ).to(device)

    else:
        raise NotImplementedError(f"Could not load {model_name}")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model = model.eval()

    return model, tokenizer


def get_pred(
    rank,
    world_size,
    data,
    max_length,
    max_gen,
    prompt_format,
    dataset,
    model_name,
    model2path,
    out_path,
    dtype_name,
):
    free_port = find_free_port()
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(free_port)

    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
    )

    device = torch.device(f"cuda:{rank}")
    torch_dtype = get_torch_dtype(dtype_name)

    model, tokenizer = load_model_and_tokenizer(
        model2path[model_name],
        model_name,
        device,
        torch_dtype,
    )

    for json_obj in tqdm(data):
        torch.cuda.empty_cache()

        prompt = prompt_format.format(**json_obj)

        tokenized_prompt = tokenizer(
            prompt,
            truncation=False,
            return_tensors="pt",
        ).input_ids[0]

        if "chatglm3" in model_name:
            tokenized_prompt = tokenizer(
                prompt,
                truncation=False,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids[0]

        if len(tokenized_prompt) > max_length:
            half = int(max_length / 2)
            prompt = (
                tokenizer.decode(
                    tokenized_prompt[:half],
                    skip_special_tokens=True,
                )
                + tokenizer.decode(
                    tokenized_prompt[-half:],
                    skip_special_tokens=True,
                )
            )

        # Chat models are better off without build prompts on these tasks.
        if dataset not in [
            "trec",
            "triviaqa",
            "samsum",
            "lsht",
            "lcc",
            "repobench-p",
        ]:
            prompt = build_chat(tokenizer, prompt, model_name)

        if "chatglm3" in model_name:
            if dataset in [
                "trec",
                "triviaqa",
                "samsum",
                "lsht",
                "lcc",
                "repobench-p",
            ]:
                inputs = tokenizer(
                    prompt,
                    truncation=False,
                    return_tensors="pt",
                ).to(device)
            else:
                inputs = prompt.to(device)
        else:
            inputs = tokenizer(
                prompt,
                truncation=False,
                return_tensors="pt",
            ).to(device)

        context_length = inputs.input_ids[0].shape[-1]

        with torch.no_grad():
            if dataset == "samsum":
                # Prevent illegal output on samsum.
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_gen,
                    num_beams=1,
                    do_sample=False,
                    temperature=1.0,
                    min_length=context_length + 1,
                    eos_token_id=[
                        tokenizer.eos_token_id,
                        tokenizer.encode(
                            "\n",
                            add_special_tokens=False,
                        )[-1],
                    ],
                    use_cache=True,
                )[0]
            else:
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_gen,
                    num_beams=1,
                    do_sample=False,
                    temperature=1.0,
                    use_cache=True,
                )[0]

        pred = tokenizer.decode(
            output[context_length:],
            skip_special_tokens=True,
        )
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


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    time_started = time.time()

    seed_everything(42)

    args = parse_args()
    world_size = 1

    mp.set_start_method("spawn", force=True)

    if args.quantize:
        print(
            "[Warning] --quantize is ignored in evaluate_perplexity_noquant.py",
            flush=True,
        )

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

    dataset2prompt = json.load(open("LongBench/config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("LongBench/config/dataset2maxlen.json", "r"))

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
                    args.dtype,
                ),
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        for p in processes:
            assert p.exitcode == 0

        print(
            f"===== Done {dataset}, time: {time.time() - t0:.1f}s =====",
            flush=True,
        )

    print("Total time took: ", time.time() - time_started)

    result_name = "result_e.json" if args.e else "result.json"
    result_inp_path = f"{args.out_path}/"
    result_out_path = f"{args.out_path}/../{result_name}"

    collect_all_results(
        result_inp_path,
        result_out_path,
        args_e=args.e,
    )