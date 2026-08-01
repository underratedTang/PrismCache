import os

from datasets import load_dataset
import torch
import json
import socket
import time

from transformers import AutoTokenizer, LlamaTokenizer, LlamaForCausalLM, AutoModelForCausalLM
import transformers
from tqdm import tqdm
import numpy as np
import random
import argparse
from functools import partial
import torch.distributed as dist
import torch.multiprocessing as mp

from LongBench.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
from LongBench.custom_cache_asymkv import get_asymkv_cache
from LongBench.eval import collect_all_results

from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2ForCausalLM,
    CausalLMOutputWithPast as Qwen2CausalLMOutputWithPast,
) # Write Qwen-specific wrapper, currently unused

QUANT_BITS = 1 # kept for compatibility; AsymKV bit-width is controlled by --high_bits/--low_bits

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
    "hotpotqa"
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
    "Qwen2.5-72B-Instruct"
]


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None, choices=MODELS)
    parser.add_argument('--quantize', action='store_true')
    parser.add_argument('--out_path', type=str, default="./pred", help="save predictions to this path")
    # AsymKV cache parameters.
    parser.add_argument("--prefix_size", type=int, default=4,
                        help="The number of first tokens kept in full precision, because of attention sink.")
    parser.add_argument("--residual_length", type=int, default=128,
                        help="Number of recent/residual tokens kept before compressing them into an AsymKV quantized cache.")
    parser.add_argument("--recent_buffer_size", type=int, default=None,
                        help="Alias of --residual_length, kept only for compatibility with older local scripts.")
    parser.add_argument("--high_bits", type=int, default=2,
                        help="Bit width for high-precision AsymKV layers.")
    parser.add_argument("--low_bits", type=int, default=1,
                        help="Bit width for low-precision AsymKV layers.")
    parser.add_argument("--lk", type=int, default=16,
                        help="Layers with index < lk use high_bits for K; later layers use low_bits.")
    parser.add_argument("--lv", type=int, default=0,
                        help="Layers with index < lv use high_bits for V; later layers use low_bits.")
    parser.add_argument("--group_size", type=int, default=32,
                        help="AsymKV affine quantization group size.")
    parser.add_argument("--no_quantize_k_residual", action="store_true",
                        help="Disable key residual quantization in AsymKV chunks.")
    parser.add_argument("--no_quantize_v_residual", action="store_true",
                        help="Disable value residual quantization in AsymKV chunks.")

    parser.add_argument('-e', dest='e', action='store_true')
    parser.add_argument('-a', dest='all', action='store_true', help="Evaluate on slow tasks as well")
    parser.add_argument('--datasets', type=str, default=None)

    parsed = parser.parse_args(args)
    if parsed.recent_buffer_size is not None:
        parsed.residual_length = parsed.recent_buffer_size
    return parsed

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
    # elif model_name.lower().endswith("instruct"):
    #     prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
    #                                    tokenize=False, add_generation_prompt=True)
    #     if prompt.startswith(tokenizer.bos_token):  # BOS will be added again in tokenization
    #         prompt = prompt[len(tokenizer.bos_token):]
    elif model_name.lower().endswith("instruct"):
        prompt = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}],
            tokenize=False,
            add_generation_prompt=True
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


def get_pred(rank, world_size, data, max_length, max_gen, prompt_format, dataset, model_name, model2path, out_path, cache):
    free_port = find_free_port()
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(free_port)
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    device = torch.device(f'cuda:{rank}')
    model, tokenizer = load_model_and_tokenizer(model2path[model_name], model_name, device)
    for json_obj in tqdm(data):
        torch.cuda.empty_cache()
        prompt = prompt_format.format(**json_obj)
        # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
        tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        if "chatglm3" in model_name:
            tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]
        if len(tokenized_prompt) > max_length:
            half = int(max_length/2)
            prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
        if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]: # chat models are better off without build prompts on these tasks
            prompt = build_chat(tokenizer, prompt, model_name)
        if "chatglm3" in model_name:
            if dataset in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]:
                input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
            else:
                input = prompt.to(device)
        else:
            input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        context_length = input.input_ids[0].shape[-1]
        if dataset == "samsum": # prevent illegal output on samsum (model endlessly repeat "\nDialogue"), might be a prompting issue
            generation_kwargs = dict(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                min_length=context_length+1,
                eos_token_id=[tokenizer.eos_token_id, tokenizer.encode("\n", add_special_tokens=False)[-1]],
                use_cache=True,
            )
            if cache is not None:
                generation_kwargs["past_key_values"] = cache(device)
            output = model.generate(**generation_kwargs)[0]
        else:
            generation_kwargs = dict(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                use_cache=True,
            )
            if cache is not None:
                generation_kwargs["past_key_values"] = cache(device)
            output = model.generate(**generation_kwargs)[0]
        pred = tokenizer.decode(output[context_length:], skip_special_tokens=True)
        pred = post_process(pred, model_name)
        with open(out_path, "a", encoding="utf-8") as f:
            json.dump({"pred": pred, "answers": json_obj["answers"], "all_classes": json_obj["all_classes"], "length": json_obj["length"]}, f, ensure_ascii=False)
            f.write('\n')
    if dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(path, model_name, device):
    if "chatglm" in model_name or "internlm" in model_name or "xgen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16)
    elif "llama2" in model_name:
        replace_llama_attn_with_flash_attn()
        tokenizer = LlamaTokenizer.from_pretrained(path)
        model = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16)
    # elif "llama-3.1" in model_name or "llama-3.2" in model_name or "Qwen" in model_name:
    #     model = LlamaForCausalLMWithInputPartitioningForGenerationOnly.from_pretrained(
    #         path,
    #         trust_remote_code=True,
    #         torch_dtype=torch.bfloat16  # float16
    #     ).to(device)
    #     tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    elif "llama-3.1" in model_name or "llama-3.2" in model_name:
        model = LlamaForCausalLMWithInputPartitioningForGenerationOnly.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        ).to(device)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    elif "Qwen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(device)
    # elif "Qwen" in model_name:
    #     tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    #     model = Qwen2ForCausalLMWithInputPartitioningForGenerationOnly.from_pretrained(
    #         path,
    #         trust_remote_code=True,
    #         torch_dtype=torch.bfloat16,
    #     ).to(device)
    else:
        raise NotImplementedError(f"Could not load {model_name}")

    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model = model.eval()
    return model, tokenizer


class LlamaForCausalLMWithInputPartitioningForGenerationOnly(transformers.LlamaForCausalLM):
    """Llama wrapper that processes long prompts in chunks to save on peak memory usage; returns last chunk logits"""
    chunk_size_tokens = 8192
    TENSOR_KEYS = {'input_ids', 'attention_mask', 'cache_position'}  # <-- only these keys are tensors

    def forward(self, *args, **kwargs):
        assert not torch.is_grad_enabled()
        assert kwargs['past_key_values'] is not None and kwargs['use_cache'], kwargs
        assert not args, args
        for key, value in kwargs.items():
            assert (key in self.TENSOR_KEYS) == isinstance(value, torch.Tensor), (key, kwargs)
        input_len = kwargs['input_ids'].shape[1]
        start_position = kwargs['cache_position'][0].item()
        last_logits = None
        for chunk_start in range(0, input_len, self.chunk_size_tokens):
            chunk_kwargs = dict(kwargs)
            chunk_kwargs['input_ids'] = kwargs['input_ids'][
                                        :, chunk_start: chunk_start + self.chunk_size_tokens]
            chunk_kwargs['attention_mask'] = kwargs['attention_mask'][
                                             :, 0: start_position + chunk_start + self.chunk_size_tokens]
            chunk_kwargs['cache_position'] = kwargs['cache_position'][
                                             ..., chunk_start: chunk_start + self.chunk_size_tokens]
            last_logits = super().forward(**chunk_kwargs).logits

        return transformers.models.llama.modeling_llama.CausalLMOutputWithPast(
            logits=last_logits, past_key_values=kwargs['past_key_values']
        )
class Qwen2ForCausalLMWithInputPartitioningForGenerationOnly(Qwen2ForCausalLM):
    """Qwen2 wrapper: process long prompts in chunks to reduce peak memory."""
    chunk_size_tokens = 8192
    TENSOR_KEYS = {"input_ids", "attention_mask", "cache_position", "position_ids"}

    def forward(self, *args, **kwargs):
        assert not torch.is_grad_enabled()
        assert kwargs["past_key_values"] is not None and kwargs["use_cache"], kwargs
        assert not args, args

        for key, value in kwargs.items():
            assert (key in self.TENSOR_KEYS) == isinstance(value, torch.Tensor), (key, kwargs)

        input_len = kwargs["input_ids"].shape[1]

        cache_position = kwargs.get("cache_position", None)
        if cache_position is None:
            start_position = 0
        else:
            start_position = cache_position[0].item()

        last_logits = None

        for chunk_start in range(0, input_len, self.chunk_size_tokens):
            chunk_end = min(chunk_start + self.chunk_size_tokens, input_len)

            chunk_kwargs = dict(kwargs)

            chunk_kwargs["input_ids"] = kwargs["input_ids"][:, chunk_start:chunk_end]

            if "attention_mask" in kwargs and kwargs["attention_mask"] is not None:
                chunk_kwargs["attention_mask"] = kwargs["attention_mask"][
                    :, : start_position + chunk_end
                ]

            if "cache_position" in kwargs and kwargs["cache_position"] is not None:
                chunk_kwargs["cache_position"] = kwargs["cache_position"][
                    ..., chunk_start:chunk_end
                ]

            if "position_ids" in kwargs and kwargs["position_ids"] is not None:
                chunk_kwargs["position_ids"] = kwargs["position_ids"][
                    ..., chunk_start:chunk_end
                ]

            last_logits = super().forward(**chunk_kwargs).logits

        return Qwen2CausalLMOutputWithPast(
            logits=last_logits,
            past_key_values=kwargs["past_key_values"],
        )

if __name__ == '__main__':
    time_started = time.time()
    seed_everything(42)
    args = parse_args()
    world_size = 1
    mp.set_start_method('spawn', force=True)

    model2path = json.load(open("LongBench/config/model2path.json", "r"))
    model2maxlen = json.load(open("LongBench/config/model2maxlen.json", "r"))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_name = args.model
    # define your model
    max_length = model2maxlen[model_name]
    if args.all:
        datasets = DATASETS
    else:
        assert args.datasets is not None
        datasets = [ds.strip() for ds in args.datasets.split(",")]
        for dataset in datasets:
            if dataset not in DATASETS:
                raise ValueError(f"dataset {dataset} not supported")
    # we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
    dataset2prompt = json.load(open("LongBench/config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("LongBench/config/dataset2maxlen.json", "r"))
    # predict on each dataset
    # suffix = ''
    # if not os.path.exists(args.out_path + suffix):
    #     os.makedirs(args.out_path + suffix)
    # if not os.path.exists("pred_e" + suffix):
    #     os.makedirs("pred_e" + suffix)
    # for dataset in datasets:
    #     if args.e:
    #         data = load_dataset('THUDM/LongBench', f"{dataset}_e", split='test',  trust_remote_code=True)
    #         if not os.path.exists(f"pred_e/{model_name + suffix}"):
    #             os.makedirs(f"pred_e/{model_name + suffix}")
    #         out_path = f"pred_e/{model_name + suffix}/{dataset}.jsonl"
    #     else:
    #         data = load_dataset('THUDM/LongBench', dataset, split='test',  trust_remote_code=True)
    #         if not os.path.exists(f"{args.out_path}/{model_name + suffix}"):
    #             os.makedirs(f"{args.out_path}/{model_name + suffix}")
    #         # out_path = f"{args.out_path}/{model_name + suffix}/{dataset}.jsonl"
    #         out_path = f"{args.out_path}/{dataset}.jsonl"
    
    suffix = ''
    # args.out_path [text] shell [text]：
    #   Standard LongBench:   eval_longbench_out/asymkv/{model}/pred
    #   LongBench-E:     eval_longbench_out/asymkv/{model}/pred_e
    os.makedirs(args.out_path, exist_ok=True)
    for dataset in datasets:
        print(f"\n===== Running dataset: {dataset} =====", flush=True) #
        t0 = time.time()

        out_path = f"{args.out_path}/{dataset}.jsonl"
        if os.path.exists(out_path):
            print(f"===== Skip {dataset}, already exists =====", flush=True)
            continue

        if args.e:
            data = load_dataset(
                'THUDM/LongBench',
                f"{dataset}_e",
                split='test',
                trust_remote_code=True,
            )
        else:
            data = load_dataset(
                'THUDM/LongBench',
                dataset,
                split='test',
                trust_remote_code=True,
            )

        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        data_all = [data_sample for data_sample in data]
        data_subsets = [data_all[i::world_size] for i in range(world_size)]
        processes = []

        if args.quantize:
            custom_quantization = True
            cache = partial(
                get_asymkv_cache,
                residual_length=args.residual_length,
                prefix_size=args.prefix_size,
                config=transformers.AutoConfig.from_pretrained(model2path[model_name], trust_remote_code=True),
                high_bits=args.high_bits,
                low_bits=args.low_bits,
                lk=args.lk,
                lv=args.lv,
                group_size=args.group_size,
                quantize_key_residual=not args.no_quantize_k_residual,
                quantize_value_residual=not args.no_quantize_v_residual,
            )
        else:
            custom_quantization = False
            cache = None

        for rank in range(world_size):
            p = mp.Process(target=get_pred, args=(
                rank, world_size, data_subsets[rank], max_length, max_gen, prompt_format, dataset,
                model_name, model2path, out_path, cache))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()

        for p in processes:
            assert p.exitcode == 0
        print(f"===== Done {dataset}, time: {time.time() - t0:.1f}s =====", flush=True) #

    print("Total time took: ", time.time() - time_started)
    # result_inp_path = f"{args.out_path}/{model_name + suffix}/"
    # result_out_path = f"{args.out_path}/{model_name + suffix}/result.json"
    result_name = "result_e.json" if args.e else "result.json"
    result_inp_path = f"{args.out_path}/"
    result_out_path = f"{args.out_path}/../{result_name}"
    collect_all_results(result_inp_path, result_out_path, args_e=args.e)
