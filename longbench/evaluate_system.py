from __future__ import annotations

import argparse, csv, dataclasses, gc, json, math, statistics, time
from collections import defaultdict
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set, Tuple

import torch
import transformers
from transformers import AutoTokenizer

from aquakv.cache_utils import PredictorHiggsCache as AquaPredictorHiggsCache
from aquakv.cache_utils import SingleChunkQuantizedCacheWithPredictors
from aquakv.cache_utils import TreatPrefixSeparately as AquaTreatPrefixSeparately
from aquakv.quantizers import HiggsQuantizer as AquaHiggsQuantizer
from evaluate_longbench_aquakv import LlamaForCausalLMWithInputPartitioningForGenerationOnly
from prismcache.cache_utils_basediagaffine import PredictorHiggsCache as BasePredictorHiggsCache
from prismcache.cache_utils_basediagaffine import SingleChunkQuantizedCacheWithBaseDiagAffinePredictors
from prismcache.cache_utils_basediagaffine import TreatPrefixSeparately as BaseTreatPrefixSeparately
from prismcache.quantizers import HiggsQuantizer as BaseHiggsQuantizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--method', required=True, choices=['full','residual','aquakv','basediagaffine'])
    p.add_argument('--mode', required=True, choices=['diagnose','full'])
    p.add_argument('--model_id', default='meta-llama/Meta-Llama-3.1-8B')
    p.add_argument('--aquakv_predictors')
    p.add_argument('--basediagaffine_predictors')
    p.add_argument('--output_dir', default='./eval_system_out')
    p.add_argument('--context_lengths', type=int, nargs='+')
    p.add_argument('--decode_tokens', type=int)
    p.add_argument('--warmup_runs', type=int)
    p.add_argument('--repeat_runs', type=int)
    p.add_argument('--prefill_chunk_size', type=int, default=4096,
                   help='Fixed model prefill partition for every context length.')
    p.add_argument('--edenn_d', type=int, default=2, help='HIGGS vector dimension d.')
    p.add_argument('--edenn_n', type=int, default=16, help='HIGGS codebook size n.')
    p.add_argument('--hadamard_groupsize', type=int, default=1024)
    p.add_argument('--recent_buffer_size', type=int, default=128)
    p.add_argument('--prefix_size', type=int, default=4)
    p.add_argument('--diagaffine_chunk_size', type=int, default=64)
    p.add_argument('--side_info_dtype', default='int4', choices=['int4','int8','fp16','fp32'])
    p.add_argument('--side_info_group_size', type=int, default=64)
    p.add_argument('--diagaffine_eps', type=float, default=1e-6)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--min_logical_growth', type=float, default=1.5)
    return p.parse_args()


def defaults(a):
    if a.mode == 'diagnose':
        a.context_lengths = a.context_lengths or [2048, 4096]
        a.decode_tokens = 4 if a.decode_tokens is None else a.decode_tokens
        a.warmup_runs = 0 if a.warmup_runs is None else a.warmup_runs
        a.repeat_runs = 1 if a.repeat_runs is None else a.repeat_runs
    else:
        a.context_lengths = a.context_lengths or [16384, 32768, 65536]
        a.decode_tokens = 128 if a.decode_tokens is None else a.decode_tokens
        a.warmup_runs = 1 if a.warmup_runs is None else a.warmup_runs
        a.repeat_runs = 5 if a.repeat_runs is None else a.repeat_runs


def load_predictors(path):
    if not path: return None, None
    x = torch.load(path, map_location='cpu', weights_only=False)
    return x['key_predictors'], x['value_predictors']


def dims(config):
    hd = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
    return hd, getattr(config, 'num_key_value_heads', config.num_attention_heads)


def higgs(cls, config, group, d, n):
    hd, nh = dims(config)
    return cls(edenn_d=d, edenn_n=n, hadamard_groupsize=group, channel_size=hd*nh)


def build_cache(a, config, device, kp, vp):
    if a.method == 'full':
        return transformers.DynamicCache(), 'Full Cache'
    if a.method in ('residual','aquakv'):
        use_pred = a.method == 'aquakv'
        if use_pred:
            for ds in (kp, vp):
                for m in (ds or {}).values(): m.to(device)
        q = higgs(AquaHiggsQuantizer, config, a.hadamard_groupsize, a.edenn_d, a.edenn_n)
        q0 = higgs(AquaHiggsQuantizer, config, a.hadamard_groupsize, 2, 256)
        c = AquaTreatPrefixSeparately(
            prefix_size=a.prefix_size, prefix_cache=transformers.DynamicCache(),
            suffix_cache=AquaPredictorHiggsCache(
                config=config, min_buffer_size=a.recent_buffer_size, save_dequantized_values=False,
                make_quantized_cache=partial(SingleChunkQuantizedCacheWithPredictors,
                    quantizer=q, first_layer_quantizer=q0,
                    key_predictors=kp if use_pred else None,
                    value_predictors=vp if use_pred else None)))
        return c, 'AQUA-KV + HIGGS' if use_pred else 'HIGGS-only'
    for ds in (kp, vp):
        for m in (ds or {}).values(): m.to(device)
    q = higgs(BaseHiggsQuantizer, config, a.hadamard_groupsize, a.edenn_d, a.edenn_n)
    q0 = higgs(BaseHiggsQuantizer, config, a.hadamard_groupsize, 2, 256)
    c = BaseTreatPrefixSeparately(
        prefix_size=a.prefix_size, prefix_cache=transformers.DynamicCache(),
        suffix_cache=BasePredictorHiggsCache(
            config=config, min_buffer_size=a.recent_buffer_size, save_dequantized_values=False,
            make_quantized_cache=partial(SingleChunkQuantizedCacheWithBaseDiagAffinePredictors,
                quantizer=q, first_layer_quantizer=q0, key_predictors=kp, value_predictors=vp,
                use_diagaffine_correction=True, diagaffine_chunk_size=a.diagaffine_chunk_size,
                side_info_dtype=a.side_info_dtype, side_info_group_size=a.side_info_group_size,
                diagaffine_eps=a.diagaffine_eps)))
    return c, 'BaseDiagAffine + HIGGS'


def exact_input(tok, n, device):
    ids = tok('A deterministic technical context for KV-cache system evaluation. ', add_special_tokens=False).input_ids
    prefix = [tok.bos_token_id] if tok.bos_token_id is not None else []
    vals = prefix + (ids * math.ceil((n-len(prefix))/len(ids)))[:n-len(prefix)]
    return torch.tensor(vals, device=device).long()[None]


def iter_tensors(root, root_name='root'):
    seen: Set[int] = set()
    def visit(x, path):
        if x is None or isinstance(x,(str,bytes,int,float,bool,torch.dtype,torch.device)): return
        oid=id(x)
        if oid in seen: return
        seen.add(oid)
        if torch.is_tensor(x): yield path,x; return
        if isinstance(x,torch.nn.Module):
            for n,p in x.named_parameters(recurse=False): yield f'{path}.parameter[{n}]',p
            for n,b in x.named_buffers(recurse=False): yield f'{path}.buffer[{n}]',b
            for n,ch in x.named_children(): yield from visit(ch,f'{path}.{n}')
            for n,v in vars(x).items():
                if n not in {'_parameters','_buffers','_modules'}: yield from visit(v,f'{path}.{n}')
            return
        if dataclasses.is_dataclass(x) and not isinstance(x,type):
            for f in dataclasses.fields(x): yield from visit(getattr(x,f.name),f'{path}.{f.name}')
            return
        if isinstance(x,Mapping):
            for k,v in x.items(): yield from visit(v,f'{path}[{k!r}]')
            return
        if isinstance(x,(list,tuple,set,frozenset)):
            for i,v in enumerate(x): yield from visit(v,f'{path}[{i}]')
            return
        if hasattr(x,'__dict__'):
            for n,v in vars(x).items(): yield from visit(v,f'{path}.{n}')
    yield from visit(root,root_name)


TEMPORARY_PATH_KEYWORDS = (
    'previous_key_reconstruction',
    'previous_value_reconstruction',
)

def is_temporary_tensor(path: str) -> bool:
    s = path.lower()
    return any(keyword in s for keyword in TEMPORARY_PATH_KEYWORDS)

def category(path: str, tensor: torch.Tensor) -> str:
    s=path.lower()
    if 'predictor' in s or '.parameter[' in s: return 'predictor_parameters'
    if 'diagaffine' in s or 'side_info' in s: return 'diagaffine_side_information'
    if '.prefix_cache' in s: return 'prefix_bf16'
    if '.buffer_cache' in s: return 'recent_buffer_bf16'
    if '.idx' in s or "['idx']" in s: return 'quantized_codes'
    if '.scales' in s or '.scale' in s or "['scales']" in s: return 'quantization_scales'
    if 'cos' in s or 'sin' in s or 'cache_position' in s: return 'rotary_metadata'
    if 'key_states_cache' in s or 'value_states_cache' in s:
        if tensor.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            return 'layer0_or_fp_buffer'
        return 'quantized_codes'
    return 'other'


def memory_report(cache, predictor_roots):
    rows=[]
    for path,t in iter_tensors(cache,'cache'): rows.append((path,t,False))
    for i,r in enumerate(predictor_roots):
        if r is not None:
            for path,t in iter_tensors(r,f'predictors[{i}]'): rows.append((path,t,True))

    # Logical bytes: count each exact tensor view once. This avoids charging a small
    # persistent view for an unrelated large backing allocation retained by PyTorch.
    logical_seen=set(); logical_by_cat=defaultdict(int); logical_by_dev=defaultdict(int)
    # Backing bytes are retained-allocation diagnostics only.
    storage_seen=set(); backing_by_dev=defaultdict(int)
    top=[]
    excluded_temporary=[]
    for path,t,is_pred in rows:
        if (not is_pred) and is_temporary_tensor(path):
            excluded_temporary.append({'path': path, 'bytes': t.numel()*t.element_size(),
                                       'device': str(t.device),
                                       'dtype': str(t.dtype).replace('torch.',''),
                                       'shape': list(t.shape)})
            continue
        st=t.untyped_storage(); sid=(t.device.type,t.device.index,st.data_ptr(),st.nbytes())
        view=(sid,t.storage_offset(),tuple(t.shape),tuple(t.stride()),str(t.dtype))
        if view not in logical_seen:
            logical_seen.add(view)
            b=t.numel()*t.element_size(); cat='predictor_parameters' if is_pred else category(path,t)
            logical_by_cat[cat]+=b; logical_by_dev[str(t.device)]+=b
            top.append({'logical_bytes':b,'backing_storage_bytes':st.nbytes(),'device':str(t.device),
                        'dtype':str(t.dtype).replace('torch.',''),'shape':list(t.shape),'path':path,'category':cat})
        if sid not in storage_seen:
            storage_seen.add(sid); backing_by_dev[str(t.device)]+=st.nbytes()
    top.sort(key=lambda x:x['logical_bytes'],reverse=True)
    pred=logical_by_cat.get('predictor_parameters',0)
    total=sum(logical_by_cat.values())
    return {'persistent_logical_bytes':total,'cache_logical_bytes':total-pred,'predictor_bytes':pred,
            'logical_bytes_by_component':dict(sorted(logical_by_cat.items())),
            'logical_bytes_by_device':dict(sorted(logical_by_dev.items())),
            'retained_backing_bytes_by_device':dict(sorted(backing_by_dev.items())),
            'logical_tensor_count':len(logical_seen),'backing_storage_count':len(storage_seen),
            'excluded_temporary_bytes':sum(x['bytes'] for x in excluded_temporary),
            'excluded_temporary_tensor_count':len(excluded_temporary),
            'excluded_temporary_tensors':excluded_temporary[:30],
            'top_tensors':top[:30]}


def seq_len(cache):
    try:return int(cache.get_seq_length())
    except TypeError:return int(cache.get_seq_length(0))


@torch.inference_mode()
def prefill(model, ids, cache):
    n=ids.shape[1]
    out=model(input_ids=ids, attention_mask=torch.ones((1,n),device=ids.device,dtype=torch.long),
              cache_position=torch.arange(n,device=ids.device), past_key_values=cache,use_cache=True)
    return out.logits[:,-1,:]


@torch.inference_mode()
def decode(model,cache,logits,n,k):
    token=logits.argmax(-1,keepdim=True); mask=torch.ones((1,n+k),device=token.device,dtype=torch.long)
    pos=torch.arange(n,n+k,device=token.device)
    torch.cuda.synchronize(); start=time.perf_counter()
    for i in range(k):
        out=model(input_ids=token,attention_mask=mask[:,:n+i+1],cache_position=pos[i:i+1],
                  past_key_values=cache,use_cache=True)
        token=out.logits[:,-1,:].argmax(-1,keepdim=True)
    torch.cuda.synchronize(); return k/(time.perf_counter()-start)


def cleanup():
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()


def main():
    a=parse_args(); defaults(a)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    if a.method=='aquakv' and not a.aquakv_predictors: raise ValueError('--aquakv_predictors required')
    if a.method=='basediagaffine' and not a.basediagaffine_predictors: raise ValueError('--basediagaffine_predictors required')
    path=a.aquakv_predictors if a.method=='aquakv' else a.basediagaffine_predictors if a.method=='basediagaffine' else None
    kp,vp=load_predictors(path); device=torch.device('cuda:0')
    tok=AutoTokenizer.from_pretrained(a.model_id)
    model=LlamaForCausalLMWithInputPartitioningForGenerationOnly.from_pretrained(a.model_id,torch_dtype=torch.bfloat16).to(device).eval()
    model.chunk_size_tokens=a.prefill_chunk_size
    torch.manual_seed(a.seed)
    records=[]
    for n in a.context_lengths:
        speeds=[]; prefill_seconds=[]; chosen=None; observed=None; method_name=None
        for r in range(a.warmup_runs+a.repeat_runs):
            cache,method_name=build_cache(a,model.config,device,kp,vp)
            ids=exact_input(tok,n,device)
            torch.cuda.synchronize(); prefill_start=time.perf_counter()
            logits=prefill(model,ids,cache)
            torch.cuda.synchronize(); current_prefill_seconds=time.perf_counter()-prefill_start
            rep=memory_report(cache,(kp,vp)); cur=seq_len(cache)
            if r==a.warmup_runs: chosen,observed=rep,cur
            s=decode(model,cache,logits,n,a.decode_tokens)
            if r>=a.warmup_runs:
                speeds.append(s)
                prefill_seconds.append(current_prefill_seconds)
            del cache,ids,logits; cleanup()
        rec={'method':method_name,'model':a.model_id,'dtype':'bfloat16','context_tokens':n,
             'prefill_chunk_size':a.prefill_chunk_size,'higgs_d':a.edenn_d,'higgs_n':a.edenn_n,
             'higgs_bits_per_scalar':math.log2(a.edenn_n)/a.edenn_d,
             **chosen,'persistent_memory_gib':chosen['persistent_logical_bytes']/2**30,
             'cache_payload_gib':chosen['cache_logical_bytes']/2**30,
             'predictor_gib':chosen['predictor_bytes']/2**30,
             'prefill_seconds_median':statistics.median(prefill_seconds),
             'prefill_seconds_runs':prefill_seconds,
             'prefill_tokens_per_s_median':n/statistics.median(prefill_seconds),
             'throughput_tokens_per_s_median':statistics.median(speeds),
             'throughput_tokens_per_s_runs':speeds,'decode_tokens':a.decode_tokens,
             'warmup_runs':a.warmup_runs,'repeat_runs':a.repeat_runs,
             'observed_cache_seq_length':observed}
        if a.mode!='diagnose': rec['top_tensors']=None
        records.append(rec); print(json.dumps(rec,indent=2),flush=True)
    out=Path(a.output_dir)/('diagnostics' if a.mode=='diagnose' else 'results'); out.mkdir(parents=True,exist_ok=True)
    stem=f'{a.mode}_{a.method}'; (out/f'{stem}.json').write_text(json.dumps(records,indent=2))
    if a.mode=='diagnose':
        failures=[]
        for x in records:
            if x['observed_cache_seq_length']!=x['context_tokens']: failures.append('cache sequence length mismatch')
        if len(records)>=2 and a.method!='full':
            growth=records[-1]['cache_logical_bytes']/max(records[0]['cache_logical_bytes'],1)
            if growth<a.min_logical_growth: failures.append(f'logical cache payload growth {growth:.3f}x < {a.min_logical_growth:.3f}x')
        summary={'method':method_name,'passed':not failures,'failures':failures,
                 'fixed_prefill_chunk_size':a.prefill_chunk_size,
                 'cache_logical_growth':records[-1]['cache_logical_bytes']/max(records[0]['cache_logical_bytes'],1)}
        (out/f'diagnostic_summary_{a.method}.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
        if failures: raise RuntimeError('; '.join(failures))

if __name__=='__main__': main()
