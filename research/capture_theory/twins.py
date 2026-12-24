"""Legal transpositions of the stock experiment. Keep the two initial reserves
at 35 and vary actual reserves via a reversible board pattern in the prefix.
The rule-equivalent controls change either initial totals or the last white move.
"""
from compute import *
from intervene import position
import pandas as pd

def branch(x,k,version):
    r=23+k
    moves=list(x['prefix'])
    if version=='last':
        # Swap the last white placement with a far white placement.
        a=moves[-1]
        j=max(range(1,45,2),key=lambda j:max(abs(moves[j]//15-a//15),abs(moves[j]%15-a%15)))
        moves[-1],moves[j]=moves[j],moves[-1]
        return dict(n=15,rb=r,rw=r,moves=moves)
    if version=='ordinary':return dict(n=15,rb=r,rw=r,moves=moves)
    assert version=='fixed' and 1<=k<=12
    loops=12-k
    a=moves[0]
    j=next(j for j in range(1,45,2) if moves[j]//15!=a//15)
    moves[1],moves[j]=moves[j],moves[1]
    b=moves[1]
    def four_other(a):
        start=min(a%15,10)+15*(a//15)
        return [i for i in range(start,start+5) if i!=a]
    B=four_other(a);W=four_other(b)
    # One extra stone per side outside both rows, to be taken by the opponent.
    x1,y1=next((15*i,15*i+1) for i in range(15) if i not in (a//15,b//15))
    pattern=[B[0],W[0],B[1],W[1],B[2],W[2],x1,y1,
             B[3],y1,a,W[3],x1,b]
    return dict(n=15,rb=35,rw=35,moves=[a,b]+pattern*loops+moves[2:])

def verify(s,t,k,version):
    assert s.board==t.board and s.legal_actions()==t.legal_actions()
    assert not t.done and t.to_play==s.to_play==1 and side(s)==side(t)==(k,k)
    assert s.phase==t.phase==PLACE and not t.is_bonus_move and not s.is_bonus_move
    a,b=cppgame(s).encode_features()
    c,d=cppgame(t).encode_features()
    planes=np.flatnonzero((a!=c).reshape(a.shape[0],-1).any(axis=1)).tolist()
    features=np.flatnonzero(b!=d).tolist()
    if version=='fixed':
        assert not planes and features==([21] if k!=12 else [])
        assert t.total_captures==2*(12-k)
    elif version=='last': assert planes==[3] and not features
    else: assert not features and not planes

def certify_prefixes():
    from collect import audit
    sample=load(TMP/'cases.json')['stock']
    counters=Counter()
    for x in sample:
        for k in [1,2,3,4,5,6,8,12]:
            s=position(x,k)
            for tag in (['fixed','last'] if k in (3,12) else ['fixed']):
                game=branch(x,k,tag)
                u=replay(game); v=replay(game,typ=type(cppgame(s)))
                verify(s,u,k,tag)
                assert v.board==u.board and v.total_captures==u.total_captures and side(v)==side(u)
                counters['games']+=1
                counters['actions']+=v.ply
    print(counters)
    save(DATA/'twins_audit.json',counters,True)

def jobs():
    sample=load(TMP/'cases.json')['stock']
    for kind,sims,ks in [('fixed',96,[1,2,3,4,5,6,8,12]),('last',96,[3,12]),('fixed',512,[3,4])]:
        for it in [220,215]:
            for i in range(0,96,4):
                for k in ks:
                    yield dict(it=it,cases=sample[i:i+4],orient=(i//4)%8,k=k,kind=kind,sims=sims)
def run(j):
    it=j['it'];k=j['k'];tag=j['kind']
    cases=j['cases']
    origin=[position(x,k) for x in cases]
    st=[replay(branch(x,k,tag)) for x in cases]
    for s,t in zip(origin,st):verify(s,t,k,tag)
    ref=d4(origin,it,batch=4)
    alt=d4(st,it,batch=4)
    ms=search(st,it,j['sims'],orient=j['orient'],chunk=4,top=0)
    out=[]
    for x,s,t,(p,raw1,*_),(a,raw2,*_),r in zip(cases,origin,st,ref,alt,ms):
        A=x['A']
        best=r[1][0][0]
        def near(m,pt):
            return sum(m[q] for q in range(225) if max(abs(q//15-pt//15),abs(q%15-pt%15))==1)
        old=s.last_place_idx; new=t.last_place_idx
        out.append(dict(gid=x['gid'],it=it,k=k,kind=tag,sims=j['sims'],old=old,new=new,
              ref_take=p[A].sum(),prior_take=a[A].sum(),tv=np.abs(p-a).sum()*.5,
              ref_value=raw1,value=raw2,ref_best=int(p.argmax()),prior_best=int(a.argmax()),
              old_near=near(p,old),old_reordered=near(a,old),new_near=near(p,new),new_reordered=near(a,new),
              move=best,take=int(best in A),score=rate(t,r,1),evals=r[2]+16,
              mass=sum(v for x1,v,*_ in r[1] if x1 in A)/(j['sims']-1)))
    return out

def aggregate(r):
    d=pd.DataFrame(v for b in r for v in b['out'])
    bas=pd.read_csv(DATA/'stock.csv')[['gid','it','stock','top','take','score','prior']].rename(columns=dict(
        stock='k',top='base',take='base_take',score='base_score',prior='base_raw'))
    d=d.merge(bas,on=['gid','it','k'],validate='many_to_one')
    assert np.allclose(d.ref_take,d.base_raw)
    ctrl=d.query('k==12 and kind=="fixed"')
    assert len(ctrl)==192 and (ctrl.base==ctrl.move).all() and (ctrl.tv==0).all()
    d.to_csv(DATA/'twins.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    info={};counts={}
    for (typ,it,n,k),x in d.groupby(['kind','it','sims','k']):
        assert len(x)==96
        info[f'{typ}-{it}-{n}-{k}']=dict(take=x['take'].sum(),common_original=x.base_take.sum(),
            action_changed=(x.base!=x.move).sum(),class_changed=(x['take']!=x.base_take).sum(),
            policy_changed=(x.prior_best!=x.ref_best).sum(),mean_tv=x.tv.mean(),
            raw_abs_diff=np.abs(x.value-x.ref_value).mean(),score_abs_diff=np.abs(x.score-x.base_score).mean(),
            original_adjacent=paired(x.old_near,x.old_reordered),reordered_adjacent=paired(x.new_reordered,x.new_near))
    for (typ,it,n),x in d.groupby(['kind','it','sims']):
        if typ!='fixed': continue
        t=x.pivot(index='gid',columns='k',values='take')
        counts[f'{it}-{n}']=dict(by_k={int(k):int(v) for k,v in t.sum().items()},three_four=paired(t[3],t[4]))
    save(DATA/'twins_stats.json',dict(counts=counts,control=info),True)
    print(counts,flush=True)
if __name__=='__main__':
    for k in sys.argv[1:] or ['check','run']:
        if k=='check': certify_prefixes()
        elif k=='run': aggregate(runset('twins',jobs(),run))
        else: raise ValueError(k)
