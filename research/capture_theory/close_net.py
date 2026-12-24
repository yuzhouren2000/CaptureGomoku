"""Test both v4 weights on identical exact, held-fixed tactical questions.
A hit means the complete sequence secures a denial, not just an attractive root.
"""
from compute import *
from patterns import get_table
import pandas as pd
from restraint import setup,setup9

def define():
    gs=load(TMP/'recent.json.gz')
    rr=load(DATA/'finish.json.gz')
    z=pd.DataFrame(rr)
    z=z[z.best>=0].drop_duplicates('gid',keep='first')
    assert len(z)==len(gs) and z.gid.nunique()==len(gs)
    g=get_table('games')
    z=z.merge(g[['gid','rb','rw']],on='gid')
    z['group']=z.best.clip(upper=4)
    sub=z.query('n==15 and rb==rw').copy()
    full={}
    for name,group in [('all',z),('equal15',sub),('finetune15',sub[sub.it>=213])]:
        full[name]={int(k):dict(n=len(d),taken=d.actual.sum(),won=d.won.sum(),full=d.full.sum())
                    for k,d in group.groupby('best')}
    assert not ((z.won==0)&(z.actual==1)).any()
    u=pd.DataFrame(rr)
    m=u[u.best>=0]
    nonmax=m[~m.apply(lambda x:x.potential in x.possible,axis=1)]
    full.update(all_lost_games=u[(u.best>=0)&(u.won==0)].gid.nunique(),
                nonmax=dict(count=len(nonmax),won=nonmax.won.sum(),taken=nonmax.actual.sum(),
                            required=(nonmax.best>0).sum()))
    print(full,flush=True);save(DATA/'first_close.json',full,True)
    sub=sub.query('group>0 or (potential>=1 and enemy>=1)')
    rng=random.Random(110722)
    shortlist=[]
    for k in range(5):
        candidates=sub.query('group==@k').to_dict('records')
        assert len(candidates)>=96
        shortlist.extend(rng.sample(candidates,96))
    for row in shortlist:
        g=gs[row['gid']]
        row['prefix']=g['moves'][:row['i']]
    extras=[]
    for gid,i in [(6331,69),(7954,38),(8158,153),(8120,96),(7907,136),(7633,85)]:
        r,=[r for r in rr if r['gid']==gid and r['i']==i]
        g=gs[gid]
        extras.append(dict(r,rb=g['rb'],rw=g['rw'],prefix=g['moves'][:i],group='specific'))
    for gid,game in [(-7,setup()),(-9,setup9())]:
        extras.append(dict(gid=gid,**game,i=len(game['moves']),prefix=game['moves'],best=0,group='specific'))
    save(DATA/'close_cases.json.gz',dict(stratified=shortlist,specific=extras))

def stats_jobs(blocks):
    # The group with 0 mandatory collections has both a threat to defend and a
    # possible collection. Each group is a quota, never an incidence estimate.
    for sims in [0,32,128,512]:
        for it in (215,220):
            for i in range(0,len(blocks),5):
                yield dict(it=it,sims=sims,rows=blocks[i:i+5],orient=(i//5)%8)
def high_jobs(rows):
    for it in [220,215]:
        for sims in [0,64,512,2048]:
            for n in [7,9,11,15]:
                batch=[r for r in rows if r['n']==n]
                yield dict(it=it,sims=sims,rows=batch,orient=0)
def close(job):
    rows=job['rows'];it=job['it'];sims=job['sims']
    states=[replay(dict(r,moves=r['prefix'])) for r in rows]
    side0=[s.to_play for s in states]; c0=[s.total_captures for s in states]
    out=[dict(gid=r['gid'],group=r['group'],best=r['best'],it=it,sims=sims,
               evals=0,sequence=[],readings=[]) for r in rows]
    for ply in range(32):
        ids=[i for i,s in enumerate(states) if s.to_play==side0[i] and not s.done]
        if not ids: break
        batch=[states[i] for i in ids]
        if sims:
            choices=search(batch,it,sims,orient=(job['orient']+ply*3)%8,chunk=5,top=2)
        else:
            prior=d4(batch,it,batch=5)
        for q,i in enumerate(ids):
            s=states[i]
            if sims:
                entry=choices[q]
                a,vis,p,_,pv=entry[1][0]
                value=(entry[0]+1)*.5
                used=entry[2]
            else:
                probs,value,_,_=prior[q]
                a=int(probs.argmax())
                vis=0;p=probs[a];used=8
            out[i]['evals']+=used
            out[i]['sequence'].append(a)
            out[i]['readings'].append([s.phase,a,p,vis,value])
            s.step(a)
    for j,(s,r,d) in enumerate(zip(states,rows,out)):
        assert side(s)[0]==1 and not s.done and s.to_play==-side0[j]
        left=len(capture_points(s))
        good=(left==0 and side(s)[1]>0)
        d.update(left=left,secure=int(good),got=s.total_captures-c0[j])
        if good and 'possible' in r: assert d['got'] in r['possible']
        if r['gid']<0: assert good==(d['got']==0)
    return out
def summarize_close(data,name):
    flat=[v for row in data for v in row['out']]
    d=pd.DataFrame(flat)
    fields={}
    for (it,k,g),z in d.groupby(['it','sims','group']):
        raw=[v[0][-1] for v in z.readings]
        fields[f'{it}-{k}-{g}']=dict(n=len(z),hit=z.secure.sum(),collected=(z.got>0).sum(),
                enough=(z.got>=z.best).sum(),root=np.mean(raw),median=np.median(raw))
    print(d.pivot_table(index=['it','group'],columns='sims',values='secure',aggfunc='sum'),flush=True)
    save(DATA/f'{name}_stats.json',fields,True)

if __name__=='__main__':
    for kind in sys.argv[1:]:
        if kind=='define':define();continue
        spec={'specific':high_jobs,'stratified':stats_jobs}[kind]
        rows=load(DATA/'close_cases.json.gz')[kind]
        x=runset('close_'+kind,spec(rows),close)
        summarize_close(x,'close_'+kind)
