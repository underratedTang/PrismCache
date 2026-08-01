import os
import random
from itertools import chain
from typing import Optional, Sequence

import numpy as np
import torch
import torch.distributed
from datasets import load_dataset, DownloadConfig
from torch import nn
from tqdm import trange
from tqdm.auto import tqdm
from transformers import AutoTokenizer


def set_seed(seed: Optional[int]):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)


# def get_wikipedia(nsamples, seqlen, tokenizer, eval_mode=False):
#     # Small sample long sequence collection (no padding)
    
#     split = "train" if not eval_mode else "validation"

#     ds = load_dataset(
#         "wikipedia", "20220301.en",
#         split=split, streaming=True, trust_remote_code=True
#     )

#     eos = tokenizer.eos_token or "\n"
#     trainloader, buf_text, buf_len = [], [], 0

#     for ex in ds:
#         txt = ex.get("text", "")
#         if not txt or not txt.strip():
#             continue
#         buf_text.append(txt)
#         if len("".join(buf_text)) < 2000 and buf_len < seqlen//4:
#             continue

#         tmp = eos.join(buf_text)
#         ids = tokenizer.encode(tmp, add_special_tokens=False)
#         buf_len = len(ids)

#         if buf_len >= seqlen:
#             # Cut to seqlen (or use previous min/max packing strategy)
#             ids = ids[:seqlen]
#             trainloader.append(torch.tensor(ids).unsqueeze(0))
#             buf_text, buf_len = [], 0
#             if len(trainloader) >= nsamples:
#                 break

#     if not trainloader and buf_text:
#         ids = tokenizer.encode(eos.join(buf_text), add_special_tokens=False)[:seqlen]
#         trainloader.append(torch.tensor(ids).unsqueeze(0))

#     print(f"Loaded Wikipedia (stream). {len(trainloader)=}")
#     return trainloader
def get_wikipedia(nsamples, seqlen, tokenizer, eval_mode=False, config="20231101.en"):
    """
    Wikipedia English via wikimedia/wikipedia (streaming).
    Keep function name get_wikipedia for compatibility with get_loaders(name="wikipedia")
    """
    # wikimedia/wikipedia May not have validation; use train first
    split = "train"
    if eval_mode:
        # Change to "validation" if the validation split is confirmed
        split = "train"

    print(f"Loading wikipedia (wikimedia/wikipedia:{config}) split={split} streaming=True")

    ds = load_dataset(
        "wikimedia/wikipedia",
        config,
        split=split,
        streaming=True,
        trust_remote_code=True,
    )

    eos = tokenizer.eos_token or "\n"
    trainloader = []
    buf_ids = []

    for ex in ds:
        txt = ex.get("text", "")
        if not txt or not str(txt).strip():
            continue

        buf_ids.extend(tokenizer.encode(str(txt) + eos, add_special_tokens=False))

        while len(buf_ids) >= seqlen:
            # [text]“[text]”，[text]“truncate from the beginning”
            chunk = buf_ids[:seqlen]
            trainloader.append(torch.tensor(chunk).unsqueeze(0))

            # Discard used portion
            buf_ids = buf_ids[seqlen:]

            if len(trainloader) >= nsamples:
                print(f"Loaded wikipedia. len(trainloader)={len(trainloader)}")
                return trainloader

    # Fallback: provide one sample even if shorter than seqlen
    if buf_ids and len(trainloader) < nsamples:
        trainloader.append(torch.tensor(buf_ids[:seqlen]).unsqueeze(0))

    print(f"Loaded wikipedia. len(trainloader)={len(trainloader)}")
    return trainloader

import random
import torch
from datasets import load_dataset


def get_wikipedia_ja(nsamples, seqlen, tokenizer, eval_mode=False, config="20231101.ja"):
    """
    Wikipedia Japanese (wikimedia/wikipedia, config=20231101.ja) -> list[tensor(1, seqlen)]
    Follow get_red_pajama：
      - Read data in streaming mode
      - Append text tokens into buffer
      - Randomly slice seqlen when buffer is sufficient
      - Remove used tokens to prevent unlimited buffer growth

    Note:
      - A wiki sample is an article (possibly long); append text directly into the buffer.
      - eval_mode is unsupported by default because this dataset usually has only train or unstable validation.
        Change the split if a validation split is confirmed.
    """
    assert not eval_mode, "Only train split is supported in wikipedia_ja (adjust if you have validation)"

    print(f"Loading wikipedia_ja from wikimedia/wikipedia/{config} (streaming)")

    ds = load_dataset(
        "wikimedia/wikipedia",
        config,
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    # Use tokenizer eos; use newline if unavailable
    eos = tokenizer.eos_token if getattr(tokenizer, "eos_token", None) else "\n"

    trainloader = []
    buf_ids = []

    for ex in ds:
        txt = ex.get("text", "")
        if not txt or not txt.strip():
            continue

        # Append to token buffer
        buf_ids.extend(tokenizer.encode(txt + eos, add_special_tokens=False))

        # Randomly slice a seqlen chunk when buffer is sufficient
        while len(buf_ids) >= seqlen:
            start = random.randint(0, len(buf_ids) - seqlen)
            chunk = buf_ids[start:start + seqlen]
            trainloader.append(torch.tensor(chunk).unsqueeze(0))

            # [text]，[text]
            buf_ids = buf_ids[start + seqlen:]

            if len(trainloader) >= nsamples:
                return trainloader

    return trainloader


# def get_red_pajama(nsamples, seqlen, tokenizer, eval_mode=False):
#     print("Loading red_pajama from togethercomputer/RedPajama-Data-1T-Sample")
#     assert not eval_mode, "Only train set is supported in RedPajama"
#     # traindata = load_dataset("togethercomputer/RedPajama-Data-1T-Sample", split="train")
#     traindata = load_dataset("togethercomputer/RedPajama-Data-1T", "wikipedia", trust_remote_code=True, split="train")

#     tokenizer.bos_token_id = 1
#     tokenizer.eos_token_id = 2
#     trainloader = []
#     for _ in trange(nsamples, desc="Making red_pajama calibration set", leave=False):
#         while True:
#             i = random.randint(0, len(traindata) - 1)
#             trainenc = tokenizer(traindata[i]["text"], return_tensors="pt")
#             if trainenc.input_ids.shape[1] > seqlen:
#                 break
#         i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
#         j = i + seqlen
#         inp = trainenc.input_ids[:, i:j]
#         assert inp.shape[1] == seqlen
#         trainloader.append(inp)
#     return trainloader
# streaming 
def get_red_pajama(nsamples, seqlen, tokenizer, eval_mode=False, config="default"):
    assert not eval_mode, "Only train set is supported in RedPajama"

    print(f"Loading red_pajama from togethercomputer/RedPajama-Data-1T/{config} (streaming)")

    ds = load_dataset(
        "togethercomputer/RedPajama-Data-1T",
        config,
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    eos = tokenizer.eos_token or "\n"
    trainloader = []
    buf_ids = []

    for ex in ds:
        txt = ex.get("text", "")
        if not txt or not txt.strip():
            continue

        # Append to token buffer
        buf_ids.extend(tokenizer.encode(txt + eos, add_special_tokens=False))

        # Randomly slice a seqlen chunk whenever buffer is sufficient
        while len(buf_ids) >= seqlen:
            start = random.randint(0, len(buf_ids) - seqlen)
            chunk = buf_ids[start:start + seqlen]
            trainloader.append(torch.tensor(chunk).unsqueeze(0))

            # [text]，[text]
            buf_ids = buf_ids[start + seqlen:]

            if len(trainloader) >= nsamples:
                return trainloader

    return trainloader
def get_open_subtitles_japanese(nsamples, seqlen, tokenizer, eval_mode=False):
    """
    OpenSubtitlesJapanese (Nan-Do/OpenSubtitlesJapanese) -> list[tensor(1, seqlen)]
    - The `Sentences` field is a list[str] sequence and needs flattening.
    - Only train-like sampling is performed: randomly slice seqlen token chunks.
    """
    assert not eval_mode, "Only train set is supported in OpenSubtitlesJapanese"

    print("Loading OpenSubtitlesJapanese from Nan-Do/OpenSubtitlesJapanese (streaming)")

    ds = load_dataset(
        "Nan-Do/OpenSubtitlesJapanese",
        split="train",
        streaming=True,
    )

    # [text] tokenizer [text] eos；[text]
    eos = tokenizer.eos_token if getattr(tokenizer, "eos_token", None) else "\n"

    trainloader = []
    buf_ids = []

    for ex in ds:
        # The key field is usually "Sentences" (list[str])
        sents = ex.get("Sentences", None)

        # Support possible field name changes
        if sents is None:
            sents = ex.get("sentences", None)

        if not sents:
            continue

        # Flatten: write each subtitle sentence as text into buffer
        # （Avoid concatenating the whole list into one sample causing invalid PPL interpretation）
        for s in sents:
            if not s or not str(s).strip():
                continue
            buf_ids.extend(tokenizer.encode(str(s) + eos, add_special_tokens=False))

        # Randomly slice seqlen when buffer is sufficient
        while len(buf_ids) >= seqlen:
            start = random.randint(0, len(buf_ids) - seqlen)
            chunk = buf_ids[start:start + seqlen]
            trainloader.append(torch.tensor(chunk).unsqueeze(0))

            # [text]，[text]
            buf_ids = buf_ids[start + seqlen:]

            if len(trainloader) >= nsamples:
                return trainloader

    return trainloader
def get_the_stack(nsamples, seqlen, tokenizer, eval_mode=False, language=None):
    """
    Follow get_red_pajama：[text] bigcode/the-stack [text]，[text] token buffer，
    Randomly slice fixed-length samples (nsamples samples, each with seqlen tokens).

    Arguments:
    - nsamples: number of required samples
    - seqlen: token length per sample
    - tokenizer: HuggingFace tokenizer
    - eval_mode: same as original function, train only
    - language: optional language subset, such as "python" / "cpp" / "dockerfile" [text]
                corresponding HF data_dir="data/<language>"
    """
    assert not eval_mode, "Only train set is supported in The Stack"

    data_dir = f"data/{language}" if language else None
    if data_dir:
        print(f'Loading the-stack from bigcode/the-stack (streaming), data_dir="{data_dir}"')
        ds = load_dataset(
            "bigcode/the-stack",
            data_dir=data_dir,
            split="train",
            streaming=True,
        )
    else:
        print("Loading the-stack from bigcode/the-stack (streaming), full dataset")
        ds = load_dataset(
            "bigcode/the-stack",
            split="train",
            streaming=True,
        )

    eos = tokenizer.eos_token or "\n"
    trainloader = []
    buf_ids = []

    for ex in ds:
        txt = ex.get("content", "")
        if not txt or not str(txt).strip():
            continue

        # Append to token buffer
        buf_ids.extend(tokenizer.encode(str(txt) + eos, add_special_tokens=False))

        # Randomly slice a seqlen chunk whenever buffer is sufficient
        while len(buf_ids) >= seqlen:
            start = random.randint(0, len(buf_ids) - seqlen)
            chunk = buf_ids[start:start + seqlen]
            trainloader.append(torch.tensor(chunk).unsqueeze(0))

            # [text]，[text]（[text]）
            buf_ids = buf_ids[start + seqlen:]

            if len(trainloader) >= nsamples:
                return trainloader

    return trainloader

def get_im2latex_100k(nsamples, seqlen, tokenizer, eval_mode=False):
    """
    Follow get_red_pajama:
    - Stream yuntian-deng/im2latex-100k
    - Use formula field as plain text (LaTeX formulas)
    - token buffer + [text]
    """
    assert not eval_mode, "Only train set is supported in im2latex-100k"

    print("Loading yuntian-deng/im2latex-100k (streaming)")

    ds = load_dataset(
        "yuntian-deng/im2latex-100k",
        split="train",
        streaming=True,
    )

    eos = tokenizer.eos_token or "\n"
    trainloader = []
    buf_ids = []

    for ex in ds:
        txt = ex.get("formula", "")
        if not txt or not txt.strip():
            continue

        # Append to token buffer（LaTeX [text]）
        buf_ids.extend(tokenizer.encode(txt + eos, add_special_tokens=False))

        # Randomly cut a seqlen segment when buffer is sufficient
        while len(buf_ids) >= seqlen:
            start = random.randint(0, len(buf_ids) - seqlen)
            chunk = buf_ids[start:start + seqlen]
            trainloader.append(torch.tensor(chunk).unsqueeze(0))

            # Discard used portion，[text] buffer [text]
            buf_ids = buf_ids[start + seqlen:]

            if len(trainloader) >= nsamples:
                return trainloader

    return trainloader

def get_wikitext2(nsamples, seqlen, tokenizer, eval_mode=False):
    if not eval_mode:
        traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        trainenc = tokenizer("\n\n".join(traindata["text"]), return_tensors="pt")
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            trainloader.append(inp)
        return trainloader
    else:
        testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")
        return testenc


def get_ptb(nsamples, seqlen, tokenizer, eval_mode=False):
    if not eval_mode:
        traindata = load_dataset("ptb_text_only", "penn_treebank", split="train")
        trainenc = tokenizer("\n\n".join(traindata["sentence"]), return_tensors="pt")
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            trainloader.append(inp)
        return trainloader
    else:
        valdata = load_dataset("ptb_text_only", "penn_treebank", split="validation")
        testenc = tokenizer("\n\n".join(valdata["sentence"]), return_tensors="pt")
    return testenc


def get_c4(nsamples, seqlen, tokenizer, eval_mode=False):
    if not eval_mode:
        traindata = load_dataset(
            "allenai/c4",
            "default",
            data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
            split="train",
            revision="607bd4c8450a42878aa9ddc051a65a055450ef87",
        )
        trainloader = []
        for _ in range(nsamples):
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]["text"], return_tensors="pt")
                if trainenc.input_ids.shape[1] >= seqlen:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            trainloader.append(inp)
        return trainloader

    else:
        valdata = load_dataset(
            "allenai/c4",
            "default",
            data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
            split="validation",
            revision="607bd4c8450a42878aa9ddc051a65a055450ef87",
        )
        random.seed(0)
        valenc = []
        for _ in range(256):
            while True:
                i = random.randint(0, len(valdata) - 1)
                tmp = tokenizer(valdata[i]["text"], return_tensors="pt")
                if tmp.input_ids.shape[1] >= seqlen:
                    break
            if tmp.input_ids.shape[1] == seqlen:
                # rare case, discovered with Yi tokenizer
                valenc.append(tmp.input_ids)
            else:
                i = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
                j = i + seqlen
                valenc.append(tmp.input_ids[:, i:j])
        valenc = torch.hstack(valenc)
        return valenc


def get_ptb_new(nsamples, seqlen, tokenizer, eval_mode=False):
    if not eval_mode:
        traindata = load_dataset("ptb_text_only", "penn_treebank", split="train")
        trainenc = tokenizer(" ".join(traindata["sentence"]), return_tensors="pt")
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            trainloader.append(inp)
        return trainloader
    else:
        testdata = load_dataset("ptb_text_only", "penn_treebank", split="test")
        testenc = tokenizer(" ".join(testdata["sentence"]), return_tensors="pt")
        return testenc


def get_c4_new(nsamples, seqlen, tokenizer, eval_mode=False):
    if not eval_mode:
        traindata = load_dataset(
            "allenai/c4",
            "default",
            data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
            split="train",
            revision="607bd4c8450a42878aa9ddc051a65a055450ef87",
        )
        trainloader = []
        for _ in range(nsamples):
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]["text"], return_tensors="pt")
                if trainenc.input_ids.shape[1] >= seqlen:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            trainloader.append(inp)
        return trainloader
    else:
        valdata = load_dataset(
            "allenai/c4",
            "default",
            data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
            split="validation",
            revision="607bd4c8450a42878aa9ddc051a65a055450ef87",
        )
        valenc = tokenizer(" ".join(valdata[:1100]["text"]), return_tensors="pt")
        valenc = valenc.input_ids[:, : (256 * seqlen)]
        return valenc


def get_mc4_zh(nsamples, seqlen, tokenizer, eval_mode=False):
    """
    Chinese mC4 (mc4/zh), stream and pack fixed-length sequences.
    - Avoid wiki snapshot mirrors to prevent 404
    - Support train / validation
    """
    split = "validation" if eval_mode else "train"
    ds = load_dataset(
        "mc4",
        "zh",
        split=split,
        streaming=True,
        trust_remote_code=True
    )

    eos = tokenizer.eos_token or "\n"
    trainloader, buf_text, buf_len = [], [], 0

    for ex in ds:
        txt = ex.get("text", "")
        if not txt or not txt.strip():
            continue
        buf_text.append(txt)

        # Keep consistent with the wikipedia sampling logic above
        if len("".join(buf_text)) < 2000 and buf_len < seqlen // 4:
            continue

        tmp = eos.join(buf_text)
        ids = tokenizer.encode(tmp, add_special_tokens=False)
        buf_len = len(ids)

        if buf_len >= seqlen:
            ids = ids[:seqlen]
            trainloader.append(torch.tensor(ids).unsqueeze(0))
            buf_text, buf_len = [], 0
            if len(trainloader) >= nsamples:
                break

    if not trainloader and buf_text:
        ids = tokenizer.encode(eos.join(buf_text), add_special_tokens=False)[:seqlen]
        trainloader.append(torch.tensor(ids).unsqueeze(0))

    print(f"Loaded mC4 zh (stream). {len(trainloader)=}")
    return trainloader

def get_garbage_dataset(nsamples, seqlen, tokenizer, eval_mode=False, config="default"):
    """
    Generate synthetic junk token training samples:
    - Repeated digits/letters/punctuation/CJK characters (examples removed).
    - [text]: List[torch.Tensor]，[text] shape = (1, seqlen)
    - Guarantee nsamples samples if tokenizer can encode normal characters
    """
    assert not eval_mode, "Only train set is supported in garbage dataset"
    print(f"Using junk dataset")
    eos = tokenizer.eos_token or "\n"

    # These strings are the junk pattern library.
    # garbage_strings = [
    #     "111111111111111111111111111111111111",
    #     "222222222222222222222222222222222222",
    #     "000000000000000000000000000000000000",
    #     "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    #     ".........................",
    #     "-------------------------",
    #     "_________________________",
    #     "?????????????????????????",
    #     "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!",
    #     "。。。。。。。。。。。。。。。。。。。。。。。。",
    #     "laugh pattern",
    #     "chuckle pattern",
    #     "233333333333333333333333333333333333",
    #     "kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk",
    #     "lololololololololololololololololol",
    #     "NULL NULL NULL NULL NULL NULL NULL ",
    #     "NaN NaN NaN NaN NaN NaN NaN NaN ",
    #     "fapodghaoierhgaiodhgaopiefhjpaidejfgpaerghjpaoidhjgfpaiderhp",
    #     "qewfddddddddjjjjjvvvvvvvvvvvbbbbbbbbbbttttttttttttllllllllllvvvvvvvvv",
    # ]
    garbage_strings = [
        "111111111111111111111111111111111111",
        
    ]

    # [text]“[text]”[text] encode [text] token id [text]（Note:[text] token，[text]）
    pattern_ids = []
    for s in garbage_strings:
        ids = tokenizer.encode(s + eos, add_special_tokens=False)
        if ids:  # filter empty
            pattern_ids.append(ids)

    if not pattern_ids:
        raise ValueError("Tokenizer cannot encode the provided garbage strings (pattern_ids is empty).")

    trainloader = []
    buf_ids = []

    # Generate until enough tokens for 8192*300 are collected
    while len(trainloader) < nsamples:
        # 1) Append junk tokens to buffer
        pat = random.choice(pattern_ids)

        # Randomly increase repetition count for noisier token distribution
        rep = random.randint(16, 256)
        buf_ids.extend(pat * rep)

        # 2) Randomly slice seqlen when buffer is sufficient
        while len(buf_ids) >= seqlen and len(trainloader) < nsamples:
            start = random.randint(0, len(buf_ids) - seqlen)
            chunk = buf_ids[start:start + seqlen]
            trainloader.append(torch.tensor(chunk, dtype=torch.long).unsqueeze(0))

            # [text]，[text]（[text]）
            buf_ids = buf_ids[start + seqlen:]

    return trainloader


def get_loaders(
    name,
    nsamples=128,
    seed=0,
    seqlen=2048,
    eval_mode=False,
    model_path=None,
    use_fast_tokenizer=False,
    trust_remote_code=None,
):
    """
    Loads and prepares data for a Transformers model.
    Args:
        name (str): The name of the dataset to load.
        This can be one of 'wikitext2', 'c4', 'ptb','pajama' for datasets loaded from Huggingface datasets,
        or 'none' for cases where a dataset is not needed, like RTN. It can also accept data path to custom file.
        nsamples (int, optional): The number of samples to load from the dataset. Defaults to 128.
        seed (int, optional): The random seed value for data shuffling and splitting. Defaults to 0.
        seqlen (int, optional): The maximum sequence length for input tokenization. Defaults to 2048.
        model_path (str, optional): The path to the pretrained model weights or full model name.
            used to detect llama to call proper tokenizer.
        eval_mode (bool, optional). defines slice selection for 'wikitext2', 'c4', 'ptb' datasets.
        leave False for train slice.
        use_fast_tokenizer: whether to use fast tokenizer
        trust_remote_code: whether to trust remote code
    Returns:
        data (torch.utils.data.DataLoader or iterable): Data iterable for the dataset.
    Note:
        the popular decapoda-research Llama models have errors in tokenizer config, specifically
        incorrect token ids for BOS, EOS. This gets corrected to ensure compatibility with transformers
        of versions 4.29 and above.
    """
    set_seed(seed)

    # for pre-tokenized datasets

    if name.lower() == "none":
        print("Not loading any dataset. (OK if you use no compression or methods like RTN.)")
        return None
    elif os.path.isfile(name):
        try:
            data = torch.load(name)[:nsamples]
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Failed to load custom data from {name}.",
                "Check data path or use one of [c4, wikitext2, ptb, pajama, none]",
            )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, use_fast=use_fast_tokenizer, trust_remote_code=trust_remote_code
        )

        if name.lower() == "wikitext2":
            data = get_wikitext2(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "pajama":
            data = get_red_pajama(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "ptb":
            data = get_ptb(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "ptb_new":
            data = get_ptb_new(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "c4":
            data = get_c4(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "c4_new":
            data = get_c4_new(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "wikipedia":
            data = get_wikipedia(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "wikipedia_ja":
            data = get_wikipedia_ja(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "mc4_zh":
            data = get_mc4_zh(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "garbage":
            data = get_garbage_dataset(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "the_stack":
            data = get_the_stack(nsamples, seqlen, tokenizer, eval_mode=eval_mode, language="c++")
        elif name.lower() == "im2latex":
            data = get_im2latex_100k(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "open_subtitles_japanese":
            data = get_open_subtitles_japanese(nsamples, seqlen, tokenizer, eval_mode=eval_mode)     
        else:
            raise ValueError(
                f"Failed to load data from {name}.",
                "Check dataset name or path or use one of [c4, wikitext2, ptb, pajama, none]",
            )

    if hasattr(data, "input_ids"):
        data = data.input_ids

    print(f"Loaded data from {name}; {len(data)=} sequences")
    return data


def split_long_texts(inputs: Sequence[str], split_max_length: int):
    """Split examples that exceed split_max_length into multiple sub-examples"""
    outputs = []
    for index, input_str in enumerate(inputs):
        while True:
            truncation_index = input_str.find("\n", split_max_length)
            if truncation_index == -1:
                outputs.append(input_str)
                break
            outputs.append(input_str[:truncation_index])
            input_str = input_str[truncation_index + 1 :]  # continue after \n
    return outputs


def group_texts(examples: Sequence[Sequence[int]], block_size: int, add_labels: bool = True):
    """Group tokenized examples together and split them into blocks of up to block_size tokens"""
    # Concatenate all texts.
    concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
    total_length = len(concatenated_examples[list(examples.keys())[0]])
    # We drop the small remainder, and if the total_length < block_size  we exclude this batch and return an empty dict.
    # We could add padding if the model supported it instead of this drop, you can customize this part to your needs.
    total_length = (total_length // block_size) * block_size
    # Split by chunks of max_len.
    result = {
        k: [t[i : i + block_size] for i in range(0, total_length, block_size)] for k, t in concatenated_examples.items()
    }
    if add_labels:
        result["labels"] = result["input_ids"].copy()
    return result


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module, data: torch.Tensor, seqlen: int, device: torch.device, amp_dtype: Optional[torch.dtype] = None
) -> float:
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    inps = [
        data[:, start : start + seqlen] for start in range(0, data.shape[1], seqlen) if start + seqlen < data.shape[1]
    ]  # ignore last incomplete sequence as in the GPTQ paper
    num_sequences_without_padding = len(inps)

    # pad sequences to be divisible by world_size for DDP/FSDP compatibility
    num_padding_sequences = -len(inps) % world_size
    inps.extend([inps[-1]] * num_padding_sequences)

    total_nll_and_tokens = torch.tensor([0.0, 0.0], dtype=torch.float64, device=device)
    total_nll, total_tokens = total_nll_and_tokens[0], total_nll_and_tokens[1]

    for sequence_index, input_ids in enumerate(tqdm(inps, desc="Evaluating perplexity") if rank == 0 else inps):
        if sequence_index % world_size != rank:
            continue
        input_ids = input_ids.to(device)
        with torch.cuda.amp.autocast(enabled=amp_dtype is not None, dtype=amp_dtype or torch.float32):
            lm_logits = model(input_ids).logits

        if sequence_index < num_sequences_without_padding:
            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:]
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            total_nll += loss.float() * shift_labels.numel()
            total_tokens += shift_labels.numel()

    if world_size > 1:
        torch.distributed.all_reduce(total_nll_and_tokens, op=torch.distributed.ReduceOp.SUM)
    ppl = torch.exp(total_nll / total_tokens)
    return ppl.item()