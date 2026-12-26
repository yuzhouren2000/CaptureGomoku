"""Matched early/middle game decisions. See REPORT.md for cohort definitions."""
from base import *
import pandas as pd
from patterns import get_table
from targets import FEATURES, candidate

def classes(s,kind):
    avoid=capture_points(s)
    acts=np.array([a for a in s.legal_actions() if a not in avoid])
    h=dict(zip(FEATURES,candidate(s,acts.tolist()).T))
    if kind=='contact':
        a=h['adjacent']>0
        b=~a
    elif kind=='two_way':
        build=(h['build2']>0)&(h['win3']==0)
        cut=(h['deny2']+h['danger3'])>0
        a,b=build&cut,build&~cut
    elif kind=='block':
        a=h['hit']>0
        b=~a
    elif kind=='four':
        a=h['win3']>0
        b=~a
    else: raise ValueError(kind)
    return acts[a].tolist(),acts[b].tolist()

def cases():
    gs=load(TMP/'recent.json.gz')
    ids=get_table('games').query('n==15 and rb==rw').gid
    df=get_table('turns').query('cap==0 and theirs==0 and gid in @ids and u>=10 and v>=10 and my==0')
    rng=np.random.default_rng(452516)
    used=set()
    seen=set()
    out=[]
    for kind,condition in [('contact','4<=i<=11 and opp==0'),('two_way','10<=i<=21 and opp==0'),
                           ('block','20<=i<=45 and opp==1'),('four','20<=i<=45 and opp==0')]:
        group=df.query(condition)
        group=group.iloc[rng.permutation(len(group))].drop_duplicates('gid')
        chosen=[]
        for row in group.itertuples():
            if row.gid in used:continue
            g=gs[row.gid];s=replay(g,row.i)
            key=canonical(s.board,15)
            if key in seen:continue
            A,B=classes(s,kind)
            if not A or not B:continue
            assert s.phase==PLACE and not s.total_captures and not capture_points(s)
            played=g['moves'][row.i]
            chosen.append(dict(n=15,rb=g['rb'],rw=g['rw'],prefix=g['moves'][:row.i],k=row.i,gid=row.gid,
                    A=A,B=B,played=played,p=s.to_play,typ=kind,u=row.u,v=row.v))
            used.add(row.gid);seen.add(key)
            if len(chosen)==48:break
        assert len(chosen)==48
        print(kind,len(chosen),flush=True)
        for i in range(0,len(chosen),4):
            out.append(dict(typ=kind,cases=chosen[i:i+4],choice_sims=64,sims=128,orient=(i//4)%8))
    return [out[i*12+j] for j in range(12) for i in range(4)]

def results(rows):
    flat=[]
    for t in rows:
        for c,x in zip(t['job']['cases'],t['out']):
            assert c['gid']==x['gid'] and x['A']['action'] in c['A'] and x['B']['action'] in c['B']
            z={k:c[k] for k in ['typ','gid','k','p','rb','u','v']}
            z['played']=coord(c['played'],15)
            for a in ('A','B'):
                z[a]=coord(x[a]['action'],15)
                z[a+'n']=len(c[a])
                z[a+'played']=int(c['played'] in c[a])
                z[a+'prior']=x['prior'+a]
                for it in ('215','220'): z[a+it]=x[a][it]['value']
            flat.append(z)
    df=pd.DataFrame(flat)
    assert df.gid.nunique()==len(df)
    df.to_csv(DATA/'development.csv',index=False)
    report={}
    for k,g in df.groupby('typ'):
        a=(g.A215+g.A220)/2;b=(g.B215+g.B220)/2
        report[k]=dict(paired=paired(a,b),median=np.median(a-b),positive215=(g.A215>g.B215).sum(),
                 positive220=(g.A220>g.B220).sum(),bothA=((g.A215>g.B215)&(g.A220>g.B220)).sum(),
                 bothB=((g.A215<g.B215)&(g.A220<g.B220)).sum(),histA=g.Aplayed.sum(),histB=g.Bplayed.sum())
        print(k,report[k])
    save(DATA/'development_stats.json',report,True)

if __name__=='__main__':
    if 'run' in sys.argv:
        from compute import runset
        from intervene import compare
        rows=runset('development',cases(),compare)
    else:rows=load(DATA/'development.json.gz')
    results(rows)
