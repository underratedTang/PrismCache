import torch

import torch.nn as nn
import transformers
from typing import Optional, Dict
from aquakv.quantizers import HiggsQuantizer, QuantoQuantizer, FSQQuantizer, QJLQuantizer, TurboQuantMSEQuantizer, TurboQuantProdQuantizer
from prismcache.cache_utils_basediagaffine import TreatPrefixSeparately, PredictorHiggsCache, SingleChunkQuantizedCacheWithBaseDiagAffinePredictors
from functools import partial


def get_basediagaffine_cache(device, hadamard_groupsize: int, edenn_n: int, edenn_d: int,
                   recent_buffer_size: int, config: transformers.PretrainedConfig,
                   prefix_size: int = 4,
                   key_predictors: Optional[Dict[int, nn.Module]] = None,
                   value_predictors: Optional[Dict[int, nn.Module]] = None,
                   quantizer_type: str = "higgs",
                   not_quantize_first_layer: bool = False,
                   use_diagaffine_correction: bool = True,
                   diagaffine_chunk_size: int = 64,
                   side_info_dtype: str = "int4",
                   side_info_group_size: int = 64,
                   diagaffine_eps: float = 1e-6):


    # transfering predictors on to correct device
    if key_predictors:
        # maybe need to clone if several devices acceptable
        for i in key_predictors:
            key_predictors[i].to(device)
    if value_predictors:
        # maybe need to clone if several devices acceptable
        for i in value_predictors:
            value_predictors[i].to(device)

    # creating higgs quantizer
    # common_quantizer_kwargs = dict(
    #     hadamard_groupsize=hadamard_groupsize,
    #     channel_size=config.head_dim * config.num_key_value_heads
    # )
    # compatible with LlamaConfig / Qwen2Config
    if hasattr(config, "head_dim") and getattr(config, "head_dim") is not None:
        head_dim = config.head_dim
    else:
        num_attention_heads = getattr(config, "num_attention_heads")
        hidden_size = getattr(config, "hidden_size")
        head_dim = hidden_size // num_attention_heads

    num_kv_heads = getattr(config, "num_key_value_heads", getattr(config, "num_attention_heads"))
    common_quantizer_kwargs = dict(
        hadamard_groupsize=hadamard_groupsize,
        channel_size=head_dim * num_kv_heads,
    )

    if quantizer_type == "higgs":
        print("higgs")
        quantizer = HiggsQuantizer(
            edenn_d=edenn_d, 
            edenn_n=edenn_n,
            **common_quantizer_kwargs
        )
    elif quantizer_type == "quanto":
        print("quanto")
        quantizer = QuantoQuantizer(nbits=2, q_group_size=64, axis=0)
    elif quantizer_type == "fsq":
        print("fsq")
        # around 1 bit/value
        quantizer = FSQQuantizer(levels=[2])

        # # around 1.5 bit/value
        # # actual bits/value = log2(3) = 1.585
        # quantizer = FSQQuantizer(levels=[3])

        # # around 2 bit/value
        # quantizer = FSQQuantizer(levels=[4])
    elif quantizer_type == "TurboQuantMSE":
        print("TurboQuantMSE")
        quantizer = TurboQuantMSEQuantizer(
                    bits=1,
                    head_dim=head_dim,
                    num_kv_heads=num_kv_heads,
                    group_size=32,
                    # seed=args.seed,
                    seed=0,
                    store_norm_dtype=torch.float16,
                    use_exact=False,
                )
    elif quantizer_type == "TurboQuantProd":
        print("TurboQuantProd")
        quantizer = TurboQuantProdQuantizer(
                bits=2,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
                qjl_dim=head_dim,
                group_size=32,
                # seed=args.seed,
                seed=0,
                qjl_rot=True,
                store_norm_dtype=torch.float16,
                qjl_sign_dtype=torch.bool,
                use_exact=False,
            )
    else:
        # for the future
        raise NotImplementedError
    if not_quantize_first_layer:
        first_layer_quantizer = None
    else:
        first_layer_quantizer = HiggsQuantizer(
            edenn_d=2, 
            edenn_n=256, 
            **common_quantizer_kwargs
        )
        # first_layer_quantizer = QuantoQuantizer(nbits=4, q_group_size=64, axis=0)
        # first_layer_quantizer = FSQQuantizer(levels=[16])
        # first_layer_quantizer = TurboQuantMSEQuantizer(
        #             bits=4,
        #             head_dim=head_dim,
        #             num_kv_heads=num_kv_heads,
        #             group_size=32,
        #             # seed=args.seed,
        #             seed=0,
        #             store_norm_dtype=torch.float16,
        #             use_exact=False,
        #         )
        # first_layer_quantizer = TurboQuantProdQuantizer(
        #             bits=4,
        #             head_dim=head_dim,
        #             num_kv_heads=num_kv_heads,
        #             qjl_dim=head_dim,
        #             group_size=32,
        #             # seed=args.seed,
        #             seed=0,
        #             qjl_rot=True,
        #             store_norm_dtype=torch.float16,
        #             qjl_sign_dtype=torch.bool,
        #             use_exact=False,
        #         )

       
    # creating cache with predictors
    cache = TreatPrefixSeparately(prefix_size=prefix_size,
                                  prefix_cache=transformers.DynamicCache(),
                                  suffix_cache=PredictorHiggsCache(
                                                 config=config, min_buffer_size=recent_buffer_size,
                                                 save_dequantized_values=True,
                                                 make_quantized_cache=partial(
                                                   SingleChunkQuantizedCacheWithBaseDiagAffinePredictors,
                                                   quantizer=quantizer,
                                                   key_predictors=key_predictors,
                                                   value_predictors=value_predictors,
                                                   first_layer_quantizer=first_layer_quantizer,
                                                   
                                                   use_diagaffine_correction=use_diagaffine_correction,
                                                   diagaffine_chunk_size=diagaffine_chunk_size,
                                                   side_info_dtype=side_info_dtype,
                                                   side_info_group_size=side_info_group_size,
                                                   diagaffine_eps=diagaffine_eps,
                                                )
                                            ))
    return cache
