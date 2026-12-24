"""Separate the two reserve changes, then probe replies to a fixed first stone.
No external services, live positions, or training required.
"""
from compute import *
from intervene import position
import pandas as pd

def clocks():
    # 1:1 diagonal is included in the main intervention. Use the same 46-action prefixes here.
    cases=load(TMP/'cases.json')['stock']
    for it in [215,220]:
        for i in range(0,len(cases),4):
            for b in [2,3,5,12]:
                for w in [1,2,3,5,12]:
                    yield dict(b=b,w=w,it=it,cases=cases[i:i+4],orient=(i//4)%8,sims=48)
def change(j):
    sts=[position(dict(x,rb=23+j['b'],rw=23+j['w'])) for x in j['cases']]
    assert all(side(s)==(j['b'],j['w']) for s in sts)
    r=d4(sts,it=j['it'],batch=4)
    m=search(sts,j['it'],j['sims'],orient=j['orient'],chunk=4,top=0)
    out=[]
    for s,x,(p,v,sd,_),row in zip(sts,j['cases'],r,m):
        H=x['A']; z=row[1][0][0]
        out.append(dict(gid=x['gid'],u=j['b'],v=j['w'],it=j['it'],score=rate(s,row,1),
                 prior=p[H].sum(),raw=v,take=int(z in H),move=z,evals=row[2]+8,
                 mass=sum(e[1] for e in row[1] if e[0] in H)/(j['sims']-1)))
    return out

BOOK=[
(7,15,'D4','C4 C3 B4 A1'),
(9,20,'E5','E4 D4 C4 E3 A1'),
(11,25,'F6','E5 F5 D6 D4 A1'),
(13,32,'E5','F6 G7 F5 I5 A1'),
(15,30,'E5','F6 H2 H14 E11 H8 F5 K11 A1'),
(15,40,'E5','F6 H2 H14 E11 H8 F5 K11 A1'),
(15,40,'H8','G7 G8 E5 F6 A1')]
def lines():
    for it in (220,215):
        for n,r,label0,labels in BOOK:
            a=idx(label0,n)
            yield dict(n=n,r=r,it=it,first=a,depth=10,sims=1024)
            for i in range(0,len(labels.split()),4):
                yield dict(n=n,r=r,it=it,first=a,replies=[idx(x,n) for x in labels.split()[i:i+4]],sims=1024)
def read_book(j):
    n,r,a=j['n'],j['r'],j['first']
    out=[];it=j['it']
    s=advance(State(n,r),a)
    if 'replies' in j:
        st=[advance(s,b) for b in j['replies']]
        m=search(st,it,j['sims'],top=3)
        for b,state,res in zip(j['replies'],st,m):
            out.append(dict(moves=[a,b],black=rate(state,res,1),top=res[1],evals=res[2]))
        return out
    # PV by root visits, plus robust D4 prior for the second player. No claim of perfect play.
    p=d4([s],it)[0][0]
    m=search([s],it,j['sims'],top=6)[0]
    out.append(dict(moves=[a],black=rate(s,m,1),top=m[1],prior=p,evals=m[2]+8))
    return out

def trace_jobs():
    # Independent fresh searches along the visits leader of the previous tree.
    for n,r,a,labels in BOOK:
        if n in (7,13) or r==30: continue
        for it in (215,220):
            yield dict(n=n,r=r,first=idx(a,n),it=it,sims=384,depth=10)
def trace(j):
    s=advance(State(j['n'],j['r']),j['first']);out=[];actions=[j['first']]
    for z in range(j['depth']-1):
        res=search([s],j['it'],j['sims'],orient=(3*z)%8,top=4)[0]
        b=res[1][0][0]
        out.append(dict(moves=list(actions),black=rate(s,res,1),top=res[1],evals=res[2]))
        actions.append(b);s.step(b)
    return out

def mark_jobs():
    # Exactly the same positions as the chronological holdout in ledger.py.
    frame=pd.read_csv(DATA/'checkpoints.csv.gz')
    frame=frame[frame.it>200]
    gs=load(TMP/'recent.json.gz')
    positions=[]
    for item in frame.itertuples():
        g=gs[item.gid]
        positions.append(dict(gid=item.gid,i=item.i,r=item.r,mark=item.mark,win=item.won,moves=g['moves'][:item.i]))
    for it in (215,220):
        for z in range(0,len(positions),24):
            yield dict(it=it,positions=positions[z:z+24])
def mark_probe(j):
    sts=[replay(dict(n=15,rb=a['r'],rw=a['r'],moves=a['moves'])) for a in j['positions']]
    assert all(s.to_play==1 and s.phase==PLACE and not s.is_bonus_move for s in sts)
    return [dict(gid=a['gid'],i=a['i'],it=j['it'],mark=a['mark'],won=a['win'],value=v,sd=sd,evals=8)
            for a,(p,v,sd,_) in zip(j['positions'],d4(sts,j['it'],batch=4))]
def evaluate_head(res):
    from sklearn.metrics import roc_auc_score,brier_score_loss
    df=pd.DataFrame([x for d in res for x in d['out']])
    df.to_csv(DATA/'neural_marks.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    out={}
    for (i,m),g in df.groupby(['it','mark']):
        out[f'{i}-{m}']=dict(n=len(g),auc=roc_auc_score(g.won,g.value),
          brier=brier_score_loss(g.won,g.value),sd=g.sd.mean())
    print(out,flush=True)
    save(DATA/'neural_marks.json',out,True)
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='clockgrid': runset(k,clocks(),change)
        elif k=='book': runset(k,lines(),read_book)
        elif k=='traces': runset(k,trace_jobs(),trace)
        elif k=='heads': evaluate_head(runset(k,mark_jobs(),mark_probe,store=False))
        else: raise ValueError(k)
