"""Fixed FP32 v4 models, D4 evaluation, serial PUCT with cross-root batching."""
from base import *
import torch
import os
from capture_gomoku.model import CaptureGomokuNet
from capture_gomoku import _capture_gomoku_cpp as cpp
import _theory
from assets import ASSETS

def weights(name):
    p=TMP/name
    if digest(p)!=ASSETS[name][1]: raise ValueError('Bad checkpoint digest: '+name)
    ckpt=torch.load(p, map_location='cpu',weights_only=True)
    return ckpt.get('ema_model',ckpt['model']),ckpt['iteration']

def same(d1,d2):
    return d1.keys()==d2.keys() and all(torch.equal(v,d2[k]) for k,v in d1.items())

def verify():
    d1,i1=weights('best.pt')
    d2,i2=weights('latest.pt')
    d3,i3=weights('anchor_iter_0215.pt')
    assert i1==i3==215 and i2==220
    assert same(d1,d3)
    p=ROOT/'models/lv10_v4_iter220.pt'
    eq=None
    if p.exists():
        eq=same(d2,torch.load(p,map_location='cpu',weights_only=True)['model'])
        assert eq
    details={'files':ASSETS,'best':i1,'latest_ema':i2,'best_equals_anchor':True,'lv10_equals_latest_ema':eq,
             'torch':torch.__version__,'numpy':np.__version__}
    print(details)
    save(DATA/'weights.json',details,True)

@functools.lru_cache(None)
def getnet(it):
    net=CaptureGomokuNet('main')
    sd,i=weights({220:'latest.pt',215:'best.pt'}[it])
    assert i==it
    net.load_state_dict(sd,strict=True)
    net.eval()
    for block in net.modules():
        if isinstance(block,torch.nn.Conv2d): block.to(memory_format=torch.channels_last)
    return net

@torch.inference_mode()
def raw(sp,gf,ph,lp,it=220,utility=0):
    net=getnet(it)
    x=torch.from_numpy(sp).contiguous(memory_format=torch.channels_last)
    glob=torch.from_numpy(gf)
    ph,lp=[torch.as_tensor(a,dtype=torch.long) for a in (ph,lp)]
    pol,v=net.infer_mcts(x,glob,ph,lp,score_utility_weight=utility)
    return pol.contiguous().numpy(),v.contiguous().numpy()

def search(states,it=220,sims=64,orient=0,cycle=True,top=6,utility=0,chunk=6):
    assert len({s.n for s in states})<=1
    assert all(not s.done for s in states)
    fn=functools.partial(raw,it=it,utility=utility)
    result=[]
    for i in range(0,len(states),chunk):
        result.extend(_theory.search([cppgame(s) for s in states[i:i+chunk]],fn,sims,orient,1.5,.25,top,cycle))
    return result

def many(states,**kwargs):
    groups=defaultdict(list)
    for i,s in enumerate(states):
        if not s.done: groups[s.n].append(i)
    out=[((s.winner*s.to_play),[],0,0) if s.done else None for s in states]
    for group in groups.values():
        for i,r in zip(group,search([states[i] for i in group],**kwargs)): out[i]=r
    return out

def d4(states,it=220,batch=8,syms=range(8)):
    """Return averages of legal policies (not logits) and win scores plus orientation-wise SD."""
    if not states: return []
    assert all(s.n==states[0].n and not s.done for s in states)
    items=[cppgame(s) for s in states]
    n=items[0].n
    legal=np.zeros((len(states),n*n+20),dtype=bool)
    for j,s in enumerate(items): legal[j,s.legal_actions()]=True
    policies=[]; values=[]
    for sym in syms:
        logits=[]; v=[]
        for i in range(0,len(items),batch):
            g=items[i:i+batch]
            sp,gf,lp=zip(*(s.encode_features_d4(sym) for s in g))
            l,y=raw(np.stack(sp),np.stack(gf),[s.phase for s in g],lp,it=it)
            logits.extend([cpp.unpermute_logits_d4(sym,n,row) for row in l])
            v.extend(y)
        a=np.array(logits,dtype=np.float64)
        a[~legal]=-np.inf
        z=np.exp(a-a.max(axis=1,keepdims=True))
        policies.append(z/z.sum(axis=1,keepdims=True))
        values.append(.5+.5*np.array(v,dtype=np.float64))
    policies=np.stack(policies); values=np.stack(values)
    assert np.isfinite(policies).all() and np.isfinite(values).all()
    return list(zip(policies.mean(axis=0),values.mean(axis=0),values.std(axis=0),values.T))

def rate(s,r,player=None):
    """Root score transformed to the designated player's perspective."""
    return (1+r[0]*(s.to_play if player is None else s.to_play*player))*.5
def pretty(r,s):
    return ((1+r[0])*.5,[(label(s,a),v,round(p,4),round((q+1)*.5,4) if v else None) for a,v,p,q,pv in r[1]])
if __name__=='__main__':
    verify()
    for it in (215,220):
        for n,rb,rw in [(7,15,15),(9,20,20),(15,40,40)]:
            s=State(n,rb,rw)
            out=d4([s],it)[0]
            print(it,n,'prior: ',np.argmax(out[0]),out[1:], 'search:',pretty(search([s],it,32)[0],s))
