"""From SGMEA, run with CUDA_VISIBLE_DEVICES set to one available GPU and dataset names as arguments."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
os.environ['CANDIDATE_IMAGE_MODE']='clip'
out=Path(__file__).resolve().parent
x=Path("output/candidate_encoder_swap_probe_20261215/qwen_clip_all").resolve()
s=Path("output/qwen_clip_h10_agent_1000_each_20261215/agent_source")
cfg=json.loads((x/'protocol.json').read_bytes())
assert hashlib.sha256((x/'code/e2e_raw_single_loop.py').read_bytes()).hexdigest()==cfg['graph_loop_code_sha256']
sys.path[:0]=[str(x/'code'),str(x.parent/'code')]
import e2e_raw_single_loop as loop
class Done(Exception):pass
def norm(uri):return uri.strip().strip('<>').strip()
def capture(root,dataset,mode,matrix,sources,targets):
    if mode!='all':return
    gold=json.loads((s/'labels'/f'{dataset}.json').read_bytes())
    records={norm(a['source']):a for a in loop.read_jsonl(x/'rankings/all'/f'{dataset}.jsonl') if norm(a['source']) in gold}
    index={norm(u):i for i,u in enumerate(sources)}
    tgt=np.array([norm(t) for t in targets],dtype=object)
    assert len(gold)==len(records)==1000
    ids=[index[src] for src in gold]
    values=matrix[ids].cpu().numpy()
    assert np.isfinite(values).all()
    ranks={}
    bad=0
    delta=0.
    for (src,g),row in zip(gold.items(),values):
        order=np.argsort(-row,kind='stable')
        old=records[src]
        if list(tgt[order[:20]])!=list(map(norm,old['rank'])):bad+=1
        delta=max(delta,float(np.max(np.abs(row[order[:20]]-np.asarray(old['scores'])))))
        pos=np.where(tgt[order]==g)[0]
        assert len(pos)==1,(src,g)
        ranks[src]=int(pos[0])+1
    print('top20 differences, max score diff',dataset,bad,delta,flush=True)
    res=dict(dataset=dataset,targets=len(tgt),differences=bad,max_score_delta=delta,ranks=ranks)
    with (out/(dataset+'.json')).open('x') as f:json.dump(res,f)
    raise Done
loop.rankings=capture
for name in sys.argv[1:]:
    try:
        loop.generate_rankings(out,name,cfg['update'],cfg['steps'],feature_root=x,readout=cfg['readout'],scope=cfg['scope'],fusion=cfg['fusion'],support_k=cfg['support_k'],graph_relations_only=True,attribute_kernel_root=Path(cfg['verification_feature_root'])/'numeric/kernels')
    except Done:pass
