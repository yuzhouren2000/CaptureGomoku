"""Features defined only from five-cell windows. No predictions or future moves used as features."""
from base import *
from collections import Counter
from itertools import combinations
import multiprocessing as mp, os, time
import pandas as pd

def best_unions(F):
    """All unions of a max packing, ignoring which hole is already open."""
    cards=sorted(set(row[0] for row in F))
    best=set(); count=-1
    def expand(used,ix,k):
        nonlocal count,best
        if len(cards)-ix+k<count: return
        if k>count: count=k;best=set()
        if k==count: best.add(used)
        for j in range(ix,len(cards)):
            u=cards[j]
            if not u&used: expand(used|u,j+1,k+1)
    expand(0,0,0)
    return count,best

def profile(b,n,p):
    """For the side p on a resolved board. Q counts disjoint old quartets, M playable now."""
    X=bitset(b,p); Y=bitset(b,-p)
    F=fours(b,n,p)
    Q,unions=best_unions(F)
    M=len(pack(F)) if any(a[2] for a in F) else 0
    holes_now=holes(F)
    assert M<=Q<=X.bit_count()//4
    must=X
    for u in unions: must&=u
    G=defaultdict(set); build=set(); flex=set()
    simple=0; pairs=0; small=0; base=0
    for w in masks(n):
        a=X&w; k=a.bit_count()
        if k<2 or k>3: continue
        h=w^a
        if k==2:
            if not h&Y: small+=1
            continue
        y=Y&h
        if y==h: continue
        if not y:
            i,j=bits(h);G[i].add(j);G[j].add(i);simple+=1
        if any(u&a==0 for u in unions):
            build.update(bits(h^y))
            if not y: flex.update((i,j))
        base+=1
    safe=set(G)-holes_now
    double={v for v in safe if len(G[v]-holes_now)>=2}
    build-=holes_now
    flex-=holes_now
    dead={h for u,h,o,j in F if not o}
    values=dict(board=X.bit_count(),Q=Q,M=M,open=len(holes_now),blocked=len(dead),
              windows=len(F),essential=must.bit_count(),triples=simple,pairs=sum(map(len,G.values()))//2,
              threats=len(safe),double=len(double),build=len(build),flex=len(flex),twos=small)
    return values,holes_now,build,flex,double,must

def profile_pair(s):
    y={}
    for side,prefix in [(1,'b'),(-1,'w')]:
        d,*_=profile(s.board,s.n,side)
        d['res']=s._get_reserve(side)
        for k,v in d.items(): y[prefix+k]=v
    return y

def sample(games):
    """Five checkpoints, fixed before the outcome is known. Extra checkpoints conditional on reaching them."""
    rows=[]
    for g in games:
        s=State(g['n'],g['rb'],g['rw'])
        gm=int(g['key'][1:]); r=g['rb']
        marks={r-8:'r8',r-4:'r4',r-1:'r1',r+8:'p8',r+24:'p24'}
        turn=0; firstcritical=False
        for i,a in enumerate(g['moves']):
            if s.phase==PLACE and not s.is_bonus_move and s.to_play==1:
                u,v=side(s)
                if turn in marks or (min(u,v)<=2 and not firstcritical):
                    x=dict(gid=gm,i=i,it=g['iteration'],r=r,round=turn,won=int(g['winner']==1),
                           turn=turn,**profile_pair(s))
                    if turn in marks: rows.append(dict(x,mark=marks[turn]))
                    if min(u,v)<=2 and not firstcritical:
                        firstcritical=True;rows.append(dict(x,mark='urgent'))
                turn+=1
            s.step(a)
    return rows

def main():
    gs=[g for g in load(TMP/'recent.json.gz') if g['n']==15 and g['rb']==g['rw']]
    with mp.get_context('fork').Pool(int(os.environ.get('CG_WORKERS',2))) as pool:
        rows=sum(pool.map(sample,[gs[i:i+64] for i in range(0,len(gs),64)]),[])
    df=pd.DataFrame(rows)
    assert not df.duplicated(['mark','gid']).any()
    print(df.mark.value_counts(), flush=True)
    assert all(df.mark.value_counts()[k]==len(gs) for k in ['r1','r4','r8'])
    assert all((df.bres-df.wres)%4==0)
    assert all((df.wboard-df.bboard)*4==(df.bres-df.wres)*3)
    df.to_csv(DATA/'checkpoints.csv.gz',index=False,compression={'method':'gzip','mtime':0})

def validate():
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
    from sklearn.preprocessing import StandardScaler
    results={}
    data=pd.read_csv(DATA/'checkpoints.csv.gz')
    for k in ('r8','r4','r1','p8','p24','urgent'):
        t=data[data.mark==k].copy()
        d={q:(t['b'+q]-t['w'+q]).to_numpy() for q in ('board','Q','M','open','blocked','windows','essential','triples','pairs','threats','double','build','flex','twos','res')}
        d['stockQ']=d['res']+4*d['Q']
        d['stockM']=d['res']+4*d['M']
        groups={'bank':['res'],'playable':['open'],'M':['M'],'Q':['Q'],'stockQ':['stockQ'],'stockM':['stockM'],
                'bank+open':['res','open'],'bank+Q':['res','Q'],'bank+M':['res','M'],
                'compact':['res','Q','open','build','pairs'],
                'rich':['res','Q','M','open','blocked','windows','essential','pairs','double','build','flex','twos']}
        y=t.won.to_numpy(); train=t.it.to_numpy()<=200;test=~train
        rec=dict(train=train.sum(),test=test.sum(),p=y[test].mean(),scores={})
        pred={}
        for name,cols in groups.items():
            x=np.stack([d[q] for q in cols],axis=1)
            norm=StandardScaler().fit(x[train])
            xs=norm.transform(x)
            lr=LogisticRegression(C=1,max_iter=300).fit(xs[train],y[train])
            z=lr.predict_proba(xs[test])[:,1]; pred[name]=z
            rec['scores'][name]=dict(auc=roc_auc_score(y[test],z),brier=brier_score_loss(y[test],z),
                logloss=log_loss(y[test],z),coefs=dict(zip(cols,lr.coef_[0]/norm.scale_)),
                offset=lr.intercept_[0]-lr.coef_[0]@(norm.mean_/norm.scale_))
        rec['test_brier_bank_minus_compact']=paired((pred['bank']-y[test])**2,(pred['compact']-y[test])**2,it=3000)
        rec['test_brier_bank_minus_stockQ']=paired((pred['bank']-y[test])**2,(pred['stockQ']-y[test])**2,it=3000)
        results[k]=rec
        print(k,rec['train'],rec['test'],{q:round(row['auc'],3) for q,row in rec['scores'].items()})
        print('compact',rec['scores']['compact'])
    save(DATA/'heldout.json',results,True)
if __name__=='__main__':
    main()
    validate()
