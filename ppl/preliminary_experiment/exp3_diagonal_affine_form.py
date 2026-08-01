#!/usr/bin/env python3
"""Ablate components of the final diagonal affine correction.

The final design is DiagAffine. This experiment does not re-select the function
family; it removes the bias and/or scale component from that fixed design to
measure each component's contribution. All fitted parameters are full precision,
with no side-parameter quantization or side-information accounting.
"""
from __future__ import annotations
import argparse, csv, json, os
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
import torch, transformers
import methodology_shared as S

@torch.no_grad()
def fit_rows(x: torch.Tensor, y: torch.Tensor):
    x=x.float(); y=y.float(); den=max((y-x).square().sum().item(),1e-12)
    rows=[('None',x)]
    b=S.fit_bias(x,y); rows.append(('Bias',x+b))
    a=S.fit_scale(x,y); rows.append(('Scale',x*a))
    a,b=S.COMMON.fit_affine(x,y); rows.append(('DiagAffine',x*a+b))
    return [(name,1.0-(y-pred).square().sum().item()/den) for name,pred in rows]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model_name',required=True); p.add_argument('--base_predictor_pt',required=True)
    p.add_argument('--dataset_name',default='wikitext2'); p.add_argument('--seqlen',type=int,default=1024)
    p.add_argument('--nsamples',type=int,default=8); p.add_argument('--chunk_size',type=int,default=64)
    p.add_argument('--seed',type=int,default=0); p.add_argument('--torch_dtype',default='bfloat16')
    p.add_argument('--oracle_offload_to_cpu',action='store_true'); p.add_argument('--output_dir',required=True)
    a=p.parse_args(); os.makedirs(a.output_dir,exist_ok=True); torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    tok=transformers.AutoTokenizer.from_pretrained(a.model_name)
    if tok.pad_token_id is None and tok.eos_token_id is not None: tok.pad_token=tok.eos_token
    cfg=transformers.AutoConfig.from_pretrained(a.model_name); cfg.use_cache=False
    model=transformers.AutoModelForCausalLM.from_pretrained(a.model_name,config=cfg,torch_dtype=S.COMMON.str_to_dtype(a.torch_dtype),low_cpu_mem_usage=True).to(dev).eval()
    pred=S.COMMON.BasePredictorAdapter(torch.load(a.base_predictor_pt,map_location='cpu',weights_only=False))
    seqs=S.COMMON.get_eval_seqs(a.dataset_name,a.nsamples,a.seqlen,tok,a.seed)
    agg=defaultdict(lambda:[0.,0])
    for si,seq in enumerate(seqs):
        print(f'[functional-form] sequence {si+1}/{len(seqs)}',flush=True)
        oracle=S.COMMON.collect_oracle(model,seq,a.oracle_offload_to_cpu)
        if a.oracle_offload_to_cpu and dev=='cuda': oracle=[S.COMMON.LayerOracle(k=o.k.cuda(),v=o.v.cuda()) for o in oracle]
        for l in range(1,len(oracle)):
            pairs={'K':(pred.predict_k(l,oracle[l-1].k,oracle[l-1].v),oracle[l].k),
                   'V':(pred.predict_v(l,oracle[l].k,oracle[l-1].k,oracle[l-1].v),oracle[l].v)}
            for path,(x0,y0) in pairs.items():
                for st in range(0,x0.shape[0],a.chunk_size):
                    x=x0[st:st+a.chunk_size]; y=y0[st:st+a.chunk_size]
                    if x.shape[0]<2: continue
                    for name,removed in fit_rows(x,y):
                        z=agg[(path,name)]; z[0]+=removed; z[1]+=1
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    names=['None','Bias','Scale','DiagAffine']; rows=[]
    for path in ('K','V'):
        for name in names:
            s,n=agg[(path,name)]; rows.append({'path':path,'method':name,'parameter_precision':'float32_fit','wbt_residual_removed':s/max(n,1),'num_chunks':n})
    with open(os.path.join(a.output_dir,'affine_component_ablation.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.output_dir,'affine_component_ablation.json'),'w') as f:
        json.dump({'config':vars(a),'important_note':'Component ablation of the fixed final DiagAffine design; all fitted parameters are full precision and no side quantization is used.','results':rows},f,indent=2)
    S.set_ieee_style(); fig,ax=plt.subplots(figsize=(3.6,2.5)); xs=np.arange(len(names))
    for path,m,ls in [('K','o','-'),('V','s','--')]:
        by={r['method']:r for r in rows if r['path']==path}; ax.plot(xs,[100*by[n]['wbt_residual_removed'] for n in names],marker=m,linestyle=ls,label=path)
    ax.set_xticks(xs,['No affine','Bias only','Scale only','Full']); ax.set_ylabel('WBT residual removed (%)'); ax.set_title('DiagAffine component ablation'); ax.grid(True); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(os.path.join(a.output_dir,'affine_component_ablation.pdf'),bbox_inches='tight'); fig.savefig(os.path.join(a.output_dir,'affine_component_ablation.png'),dpi=300,bbox_inches='tight')
    print('Saved to',a.output_dir)
if __name__=='__main__': main()
