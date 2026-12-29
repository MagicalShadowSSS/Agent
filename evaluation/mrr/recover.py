"""Memory-bounded version of rank.py using the original graph operator and native GPU operations."""
import os,sys,json,hashlib,time
from pathlib import Path
import torch, numpy as np, scipy.sparse as sp
out=Path(__file__).resolve().parent
template=(out/'rank.py').read_text()
exec(template.split('import e2e_raw_single_loop as loop')[0])
import unified_raw_qwen_candidates as loop
from unified_raw_qwen_candidates import read_jsonl,visual_indexes
exec('class Done'+template.split('class Done')[1].split('loop.rankings=capture')[0])
original=(x/'code/e2e_raw_single_loop.py').read_text()
# Keep the whole matrix on device for the exact same reduction order as the archived run.
def transport_(z):
    z.sub_(z.max(1).values[:,None]).div_(.05).exp_()
    for _ in range(10):
        z.div_(z.sum(1,keepdim=True).clamp_min(1e-12))
        z.div_(z.sum(0,keepdim=True).clamp_min(1e-12))
    return z
def combine(fields,evidence,has,count):
    result=None
    for view in fields:
        term=evidence.pop(view).cuda().clamp_min_(.1).log_().mul_(has[view][0][:,None])
        if result is None:result=term
        else:result.add_(term)
        del term
    return result.div_(count[:,None]).exp_()
def rerun(operator,prior,count,dataset,sources,targets):
    stored=prior.cpu()
    coupling=transport_(prior)
    for step in range(4):
        support=operator.propagate(coupling,10)
        support.div_(count[:,None])
        coupling.clamp_min_(1e-30).log_().mul_(.05)
        coupling.add_(stored.cuda()).mul_(.5).add_(support)
        del support
        print(dataset,'update',step+1,flush=True)
        if step<3: transport_(coupling)
    capture(out,dataset,'all',coupling,sources,targets)
# Limit imports to the ordinary branch, avoid materializing unused no-image outputs.
fn='def generate_rankings'+original.split('def generate_rankings')[1].split("    for mode in ('all', 'no_image'):")[0]
fn=fn.replace('    from sentence_transformers import SentenceTransformer','').replace('    from degree_corrected_candidates import DegreeCorrectedOperator','').replace('    from structure_consistency import transport','')
fn=fn.replace('        evidence[view], has[view] = score, (sh, th)\n        print','        evidence[view], has[view] = score.cpu(), (sh, th)\n        del score\n        torch.cuda.empty_cache()\n        print')
fn+="""
    count = sum(has[v][0].float() for v in views).clamp_min(1)
    prior=combine(views,evidence,has,count)
    rerun(operator,prior,count,dataset,sources,targets)
"""
exec(fn)
assert cfg['steps']==4 and cfg['support_k']==10 and cfg['graph_relations_only'] and cfg['temperature']==.05
for name in sys.argv[1:]:
    print(name,'begin',flush=True)
    try:
        generate_rankings(out,name,'residual',4,feature_root=x,readout='compatibility',scope='ordinary',fusion='geometric',support_k=10,graph_relations_only=True,attribute_kernel_root=Path(cfg['verification_feature_root'])/'numeric/kernels')
    except Done:pass
    torch.cuda.empty_cache()
