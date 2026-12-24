"""Fixed, integer shortlists and placement geometry. Each sampled board has weight one.
No new fitting. 'Fresh' uses games played after this rubric and its cohorts were defined.
"""
from base import *
from targets import candidate,FEATURES
from patterns import dataset
import pandas as pd

def scores(h,typ):
    x=dict(zip(FEATURES,h.T))
    first=x['adjacent']*2+x['selfNear']
    line=x['build2']+x['deny2']+x['danger3']+x['win3']
    if typ=='quiet':
        return {'near':first,'window':line,'combined':first+line}
    if typ=='latequiet':
        return {'new':x['new'],'defend':x['hit'],'combined':3*x['new']+2*x['hit']+x['build2']+x['danger3']+x['adjacent']}
    # A removal can both cut an opposing completion and set up our replacement.
    return {'holes':x['hit'],'takeover':x['new'],
            'combined':2*x['hit']+x['open4']+x['new']+x['win3']+x['start']+x['danger3']}

def metrics(items,typ):
    n=len(items)
    tally=Counter()
    sz=Counter()
    values=defaultdict(list)
    for h,t in items:
        X=dict(zip(FEATURES,h.T))
        d=scores(h,typ)
        d['uniform']=np.zeros(len(h))
        for key,y in d.items():
            better=(y>y[t]).sum();ties=(y==y[t]).sum()
            for count in (1,3,5):
                tally[key+str(count)]+=np.clip((count-better)/ties,0,1)
            sz[key]+=int(y.max()==y[t])
        for name in ['hit','new','build2','deny2','adjacent','breakQ','takeover','makeQ','danger3','start']:
            y=X[name]
            if y.max()>0: values[name].append((int(y[t]>0),np.mean(y>0)))
        if typ=='quiet':
            both=(X['build2']>0)&((X['deny2']+X['danger3'])>0)
            if both.any():values['both'].append((int(both[t]),np.mean(both)))
    return dict(n=n,avg=np.mean([len(h) for h,t in items]),
       rank={k:v/n for k,v in tally.items()},argmax=sz,terms={k:dict(n=len(v),picked=int(sum(a for a,b in v)),
              uniform=np.mean([b for a,b in v])) for k,v in values.items()})
def archive():
    out={}
    for typ in ['quiet','latequiet','remove','tightremove']:
        with np.load(TMP/(typ+'_feats.npz')) as f: h=f['x'];ids=f['ids']
        i=0;items=[]
        for gid,k,it,n,target,a in ids:
            if it>200:items.append((h[i:i+n],target))
            i+=n
        out[typ]=metrics(items,typ)
        print(typ,out[typ]['n'],out[typ]['rank'])
    save(DATA/'teaching_history.json',out,True)

def future():
    games=[]
    for job in ['clock','duel','launch']:
        for row in load(DATA/f'{job}.json.gz'):
            for g in row['out']:
                if g['n']!=15 or g['rb']!=g['rw']: continue
                games.append(dict(g,iteration=222,key='r'+str(len(games))))
    groups=defaultdict(list); rng=random.Random(245225)
    for g in games:
        _,turns,_,remove,_=dataset(g)
        conditions={
           'quiet':[r for r in turns if r['got']==0 and min(r['u'],r['v'])>=6 and 15<=r['turn']<=46],
           'latequiet':[r for r in turns if r['got']==0 and 2<=r['u']<=5 and r['v']>=1],
           'remove':[r for r in remove if r['v']>0 and r['oppstones']>=3],
           'tightremove':[r for r in remove if r['v']==1 and r['oppstones']>=3 and r['enemy']>0]}
        for k,options in conditions.items():
            if not options: continue
            r=rng.choice(options)
            s=replay(g,r['i']);a=g['moves'][r['i']]
            avoid=capture_points(s) if s.phase==PLACE else set()
            acts=[x for x in s.legal_actions() if x not in avoid]
            h=candidate(s,acts)
            groups[k].append((h,acts.index(a)))
    out={k:metrics(v,k) for k,v in groups.items()}
    for k,r in out.items():print(k,r['n'],r['rank'],flush=True)
    save(DATA/'teaching_new.json',out,True)

def opening():
    rows={}
    for k in load(DATA/'traces.json'):
        s=State(k['n'],k['r'])
        z=[]
        for name in k['line']:
            a=idx(name,s.n);assert s.phase==PLACE
            alone=[];blocking=[]
            for w in bycell(s.n)[a]:
                my=sum(s.board[i]==s.to_play for i in w)
                opp=sum(s.board[i]==-s.to_play for i in w)
                if my and not opp:alone.append([my,coord(w[0],s.n),coord(w[-1],s.n)])
                if opp and not my:blocking.append([opp,coord(w[0],s.n),coord(w[-1],s.n)])
            z.append(dict(point=name,own=alone,block=blocking))
            s.step(a)
        rows[f"{s.n}-{k['it']}-{k['line'][0]}"]=z
    priors=[]
    for t in load(DATA/'open.json.gz'):
        j=t['job'];n=j['n']
        if j['kind']!='open':continue
        for d in t['out']:
            if d['b']!=d['w']:continue
            a=n//2*(n+1);P=np.array(d['prior'])
            xy=defaultdict(float)
            for x,p in enumerate(P):
                r,c=divmod(x,n)
                u,v=sorted([min(r,n-1-r),min(c,n-1-c)])
                xy[coord(n*v+u,n)]+=p
            priors.append(dict(it=j['it'],n=n,r=d['b'],center=P[a],plateau=sum(p for i,p in enumerate(P)
                    if len(bycell(n)[i])==20),first=P.argmax(),orbits=dict(sorted(xy.items(),key=lambda z:-z[1]))))
    save(DATA/'geometry.json',dict(starts=priors,paths=rows),True)
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='new':future()
        elif k=='history':archive()
        elif k=='opening':opening()
        else:raise ValueError(k)
