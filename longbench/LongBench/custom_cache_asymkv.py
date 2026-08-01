import importlib.util
import sys
from functools import partial
from pathlib import Path

import transformers


def _load_asymkv_cache_module():
    """
    Load cache_utils_asymkv.py robustly for the local experiment layout.

    This also works if cache_utils_asymkv.py is placed directly under

    """
    try:
        from asymkv import cache_utils_asymkv
        return cache_utils_asymkv
    except ModuleNotFoundError:
        pass

    this_file = Path(__file__).resolve()
    experiment_root = this_file.parents[1]
    candidates = [
        experiment_root / "asymkv" / "cache_utils_asymkv.py",
        experiment_root / "cache_utils_asymkv.py",
        this_file.parent / "cache_utils_asymkv.py",
        Path.cwd() / "asymkv" / "cache_utils_asymkv.py",
        Path.cwd() / "cache_utils_asymkv.py",
    ]

    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("cache_utils_asymkv", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules.setdefault("cache_utils_asymkv", module)
            spec.loader.exec_module(module)
            return module

    searched = "\n".join(str(p) for p in candidates)
    raise ModuleNotFoundError(
        "Cannot find cache_utils_asymkv.py. Expected it at one of:\n" + searched
    )


_asymkv_cache_utils = _load_asymkv_cache_module()
TreatPrefixSeparately = _asymkv_cache_utils.TreatPrefixSeparately
AsymKVRecentBufferCache = _asymkv_cache_utils.AsymKVRecentBufferCache
AsymKVQuantizedChunkCache = _asymkv_cache_utils.AsymKVQuantizedChunkCache


def get_asymkv_cache(
    device,
    residual_length: int,
    config: transformers.PretrainedConfig,
    prefix_size: int = 4,
    high_bits: int = 2,
    low_bits: int = 1,
    lk: int = 16,
    lv: int = 0,
    group_size: int = 32,
    quantize_key_residual: bool = True,
    quantize_value_residual: bool = True,
):
    """
    Build an AsymKV cache compatible with HuggingFace
    generate(..., past_key_values=cache).

    Layout:
        first prefix_size tokens -> full-precision DynamicCache
        next residual_length tokens -> full-precision residual/recent buffer
        once the residual buffer reaches residual_length -> quantized AsymKV chunk

    AsymKV bit policy:
        K layer_idx < lk -> high_bits, else low_bits
        V layer_idx < lv -> high_bits, else low_bits
    """
    _ = device

    if high_bits <= 0 or low_bits <= 0:
        raise ValueError(f"high_bits and low_bits must be positive, got {high_bits=} {low_bits=}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size=}")
    if residual_length <= 0:
        raise ValueError(f"residual_length must be positive, got {residual_length=}")
    if prefix_size < 0:
        raise ValueError(f"prefix_size must be non-negative, got {prefix_size=}")

    return TreatPrefixSeparately(
        prefix_size=prefix_size,
        prefix_cache=transformers.DynamicCache(),
        suffix_cache=AsymKVRecentBufferCache(
            config=config,
            min_buffer_size=residual_length,
            make_quantized_cache=partial(
                AsymKVQuantizedChunkCache,
                high_bits=high_bits,
                low_bits=low_bits,
                lk=lk,
                lv=lv,
                group_size=group_size,
                quantize_key_residual=quantize_key_residual,
                quantize_value_residual=quantize_value_residual,
            ),
        ),
    )
