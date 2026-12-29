from common import *
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
def check(s):
    case=s['case']
    f=work/'llm'/case/'result.json'
    result=rd(f)
    assert result['case']==case and result['question_pool_id']==s['question_pool_id']==digest([case,s['pool']])
    assert result['called']==(len(s['pool'])>1)
    if result['called']:
        files=sorted(f.parent.glob('calls*/*selector.user.json'))
        doc=rd(files[-1])
        assert doc['CANDIDATE_QUESTIONS']==s['pool']
        h=sorted(H,key=lambda h:-doc['INITIAL_SCORES'][h])
        if [s['candidates'][H.index(x)] for x in h]!=s['initial_order']:
            # archived initial scores use float32
            import numpy as np
            feat=features[case]
            scored=np.asarray(feat['retrieval'],dtype='float32')
            scored[feat['c0']]+=np.float32(.35)
            assert [s['candidates'][i] for i in np.argsort(-scored,kind='stable')]==s['initial_order']
            assert max(abs(scored[i]-doc['INITIAL_SCORES'][x]) for i,x in enumerate(H))<1e-5
        assert doc['HISTORY']==[] and set(doc)==set('CANDIDATE_QUESTIONS ENTITY_EVIDENCE HISTORY SELECTION_POLICY CANDIDATE_BELIEFS INITIAL_SCORES'.split())
        assert result['selected']==rd(files[-1].with_name('00_question_selector.output.txt'))['question_id']
    return 'llm_calls' if result['called'] else ('single' if s['pool'] else 'empty')
def run_check():
    global features
    features=rd(work/'features.json')
    with ThreadPoolExecutor(12) as ex:
        counts=Counter(ex.map(check,rd(here/'dynamic.json')))
    assert counts=={'llm_calls':1388,'single':100,'empty':8}
    print('Verified actual LLM inputs',counts)
if __name__=='__main__':run_check()
