"""How humans might narrow the moves: transparent window counts vs played decisions.
One position per eligible game per stratum. Fit 161..200 only. Inspect 201..220.
"""
from base import *
from ledger import best_unions
from patterns import get_table
import pandas as pd, time
from scipy.optimize import minimize

FEATURES=['files','center','adjacent','selfNear','oppNear','start','close','new','win3','makeQ','build2',
          'hit','breakQ','open4','closed4','danger3','deny2','takeover','locked3','distance']
def candidate(s,acts):
    """Only the state before the choice is used; all alternatives receive the same features."""
    n=s.n; p=s.to_play; b=s.board; rem=s.phase==REMOVE
    x=bitset(b,p); y=bitset(b,-p)
    F=fours(b,n,p); G=fours(b,n,-p)
    q,unions=best_unions(F); r,op_unions=best_unions(G)
    essential=y
    for u in op_unions: essential&=u
    ready=holes(F); enemy=holes(G)
    danger=defaultdict(list)
    for u,h,ok,w in G:
        if ok: danger[h].append(u)
    aperture={h for u,h,ok,w in F if not ok}
    erasures=Counter()
    for h,lines in danger.items():
        meet=y
        for u in lines: meet&=u
        for a in bits(meet): erasures[a]+=1
    own3=defaultdict(set); expand=set(); close=Counter()
    own2=Counter(); other2=Counter(); triple=Counter(); pair=Counter()
    enemy4=Counter(); locked4=Counter(); wall3=Counter()
    for w in masks(n):
        m=w&x; o=w&y; zeros=w^m^o
        me=m.bit_count(); other=o.bit_count()
        if (me==2 or me==3) and other<=1+rem:
            possible=(o if rem else zeros)
            if not possible: continue
            if me==3:
                gain=any((v&m)==0 for v in unions)
                for a in bits(possible):
                    if gain: expand.add(a)
                    if other==int(rem):
                        hole=(zeros if rem else zeros^(1<<a)).bit_length()-1
                        own3[a].add(hole)
                    else: close[a]+=1
            elif other==int(rem):
                for a in bits(possible): own2[a]+=1
        if rem:
            if other==4:
                for a in bits(o):
                    if me==0: enemy4[a]+=1
                    else: locked4[a]+=1
            if other==3 and me==1:
                for a in bits(o): wall3[a]+=1
        if other in (2,3) and me==0:
            for a in bits(o if rem else zeros):
                if other==2: other2[a]+=1
                else: triple[a]+=1
    features=[]
    for a in acts:
        i,j=divmod(a,n); bit=1<<a
        dist=max(abs(i-n//2),abs(j-n//2))
        near=[b[u*n+w] for u in range(max(i-1,0),min(i+2,n)) for w in range(max(j-1,0),min(j+2,n)) if not (u==i and j==w)]
        anchor=s.last_place_idx
        sep=max(abs(i-anchor//n),abs(j-anchor%n)) if anchor>=0 else n
        delta=len(own3[a]-ready)
        cut=erasures[a] if rem else int(a in enemy)
        features.append([len(bycell(n)[a]),dist,int(sep==1),near.count(p),near.count(-p),int(a in aperture),
                         close[a],delta,len(own3[a]),int(a in expand),own2[a],cut,int(bool(essential&bit)),
                         enemy4[a],locked4[a],triple[a],other2[a],
                         int((cut or enemy4[a] or triple[a]) and (delta or a in aperture or own2[a])),
                         wall3[a],sep])
    return np.array(features,dtype=np.int16)

def extract(games,typ,df):
    """One uniformly sampled eligible decision per game. Quiet moves conditioned on not scoring."""
    rng=np.random.default_rng(77701)
    df=df.iloc[rng.permutation(len(df))].drop_duplicates('gid')
    arrays=[]; ids=[]
    for row in df.itertuples():
        g=games[row.gid]; s=replay(g,row.i)
        played=g['moves'][row.i]
        avoid=set() if s.phase==REMOVE else capture_points(s)
        acts=[a for a in s.legal_actions() if a not in avoid]
        if len(acts)<2: continue
        assert played in acts
        h=candidate(s,acts)
        if s.phase==REMOVE:
            ix=acts.index(played)
            assert h[ix,FEATURES.index('hit')]==row.cut
            assert h[ix,FEATURES.index('start')]==row.unlock
        ids.append([row.gid,row.i,g['iteration'],len(acts),acts.index(played),played])
        arrays.append(h)
    np.savez_compressed(TMP/(typ+'_feats.npz'),x=np.vstack(arrays),ids=np.asarray(ids))
    print(typ,len(ids),sum(len(z) for z in arrays),flush=True)

def fit(typ):
    data=np.load(TMP/(typ+'_feats.npz'))
    x=data['x'].astype(np.float64); meta=data['ids']
    dim=x.shape[1]
    ix=np.cumsum(np.r_[0,meta[:-1,3]])
    target=ix+meta[:,4]; train=meta[:,2]<=200; test=~train
    repeats=meta[:,3]; gix=np.repeat(np.arange(len(meta)),repeats)
    def grads(w):
        u=x@w
        high=np.maximum.reduceat(u,ix)
        z=np.exp(u-high[gix]); sums=np.add.reduceat(z,ix)
        p=z/sums[gix]
        value=(high[train]+np.log(sums[train])-u[target[train]]).sum()+.5*np.sum(w*w)
        p[target]-=1
        return value,((p*train[gix])@x+w)
    model=minimize(grads,np.zeros(dim),method='L-BFGS-B',jac=True,
                  options={'maxiter':450,'ftol':1e-11,'gtol':1e-7})
    assert model.success,model.message
    def metrics(u):
        t=u[target][gix]
        higher=np.add.reduceat((u>t+1e-8).astype(int),ix)
        ties=np.add.reduceat((np.abs(u-t)<=1e-8).astype(int),ix)
        winrate=lambda k:(np.clip((k-higher)/ties,0,1))[test].mean()
        return dict(top1=winrate(1),top3=winrate(3),top5=winrate(5),
                    rank_pct=(1-(higher+.5*(ties-1))/(repeats-1))[test].mean())
    out=dict(name=typ,train=int(train.sum()),test=int(test.sum()),mean_legal=repeats[test].mean(),
         choices=meta[test,3].sum(),fitted=metrics(x@model.x),coefs=dict(zip(FEATURES,model.x)),
         random=metrics(np.zeros(len(x))),individual={})
    for j,k in enumerate(FEATURES):
        feature=x[:,j]
        chosen=feature[target]
        base=np.add.reduceat(feature,ix)/repeats
        present=(np.maximum.reduceat(feature,ix)>0)
        count=present&test
        if not count.any(): continue
        rate=np.add.reduceat((feature>0).astype(int),ix)/repeats
        out['individual'][k]=dict(mean_actual=chosen[test].mean(),mean_uniform=base[test].mean(),
            possible_games=count.sum(),actual_k=(chosen[count]>0).sum(),actual=(chosen[count]>0).mean(),
            chance=rate[count].mean(),rank=metrics(feature*(-1 if k in ['distance','center'] else 1)))
    return out
def main():
    games=load(TMP/'recent.json.gz')
    g,t,r=map(get_table,['games','turns','remove'])
    ok=g.query('n==15 and rb==rw').gid
    t=t[t.gid.isin(ok)];r=r[r.gid.isin(ok)]
    tasks={
       'quiet':t.query('got==0 and u>=6 and v>=6 and turn>=15 and turn<=46'),
       'latequiet':t.query('got==0 and u>=2 and u<=5 and v>=1'),
       'remove':r.query('v>0 and oppstones>=3'),
       'tightremove':r.query('v==1 and oppstones>=3 and enemy>0')}
    d={}
    for typ,df in tasks.items():
        extract(games,typ,df)
        out=fit(typ);d[typ]=out
        print(typ,out['fitted'],out['random'],flush=True)
        print({k:(round(x['actual'],3),round(x['chance'],3),round(x['rank']['top1'],3)) for k,x in out['individual'].items()},flush=True)
    save(DATA/'targets.json',d,True)
if __name__=='__main__': main()
