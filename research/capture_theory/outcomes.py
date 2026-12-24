"""Report played games separately from tree scores. Use matched prefixes as blocks."""
from base import *
import pandas as pd
from scipy.stats import binomtest

def rows(name):
    return load(DATA/(name+'.json.gz'))

def describe(j,g):
    s=State(g['n'],g['rb'],g['rw'])
    quiet=0; first=0; ft=0; caps=Counter(); hits=Counter()
    for a in g['moves']:
        c=s.total_captures;p=s.to_play
        s.step(a)
        if c<s.total_captures:
            caps[p]+=1
            if not first:first=p;ft=quiet+1
            if s.phase!=REMOVE:hits[-p]+=1
        if s.to_play!=p:quiet+=1
    assert s.done and s.winner==g['winner'] and s.ply==g['plies']
    assert len(g['q'])==s.ply-len(g['prefix'])
    assert s.total_captures==g['captures']==sum(caps.values())
    db=g['rb']-g['rw']
    bal=4*(caps[1]-caps[-1])+hits[-1]-hits[1]
    if s.term_reason==2: assert (s.winner==1)==(db+bal>0)
    kind=j['kind'];seed=g['seed'];n=g['n'];r=j.get('r',g['rb'])
    b=g['black'];w=g['white'];black=.5+.5*s.winner
    if kind=='clock':
        var=['equal','B+1','W+1'][db]
        value=black
    elif kind=='launch':
        var=coord(g['prefix'][0],n)
        value=black
    elif kind=='duel':
        var='B220' if b==220 else 'W220'
        value=black if b==220 else 1-black
    else:
        var=g['arm']
        value=.5+.5*s.winner*g['perspective']
    st=replay(g,len(g['prefix']))
    assert not st.done
    return dict(group=kind,seed=seed,n=n,r=r,init=f'{n}/{r}',rb=g['rb'],rw=g['rw'],db=db,
           b=b,w=w,winner=s.winner,black=black,first=first,ft=ft,firstwin=(s.winner==first if first else None),
           bc=caps[1],wc=caps[-1],diff=caps[1]-caps[-1],hits=sum(hits.values()),end=s.term_reason,
           turns=quiet,actions=s.ply,sims=j['sims'],evals=g['evals'],depth=g['depth'],
           captures=g['captures'],mc=g['max_chain'],arm=var,score=value,prefix='-'.join(map(str,g['prefix'])),
           sym=hashlib.sha256(canonical(st.board,n)).hexdigest()[:20])

def pair_summary(x,y):
    v=paired(x,y)
    pos=v['positive']; neg=v['negative']
    v['sign_test']=binomtest(pos,pos+neg,.5).pvalue if pos+neg else None
    return v

def duel(z):
    tab=z.pivot(index=['init','seed'],columns='arm',values='score')
    assert tab.notna().all().all()
    x=tab.mean(axis=1)
    result=dict(games=len(z),score=z.score.sum(),means=tab.mean().to_dict(),A_escapes=Counter(x),
                win_by_black=z.black.sum(),score_vs_half=pair_summary(x,np.full(len(x),.5)))
    return result

def arms(z,names):
    # If both networks play a given opening separately, do not double-count
    # this opening in a bootstrap interval. Retain its two scores as a pair.
    grouped=z.groupby(['init','seed','arm']).score.mean().unstack()
    assert grouped.notna().all().all() and set(names)==set(grouped)
    result={}
    for k in names:
        f=z[z.arm==k]
        result[k]=dict(games=len(f),wins=(f.score==1).sum(),points=f.score.sum(),captures=f.captures.mean(),
              nopoints=(f.captures==0).sum(),firstwin=f.firstwin.dropna().mean() if f.captures.sum()>0 else None,
              ties=(f['diff']==0).sum(),mean_margin=f['diff'].mean(),avg_len=f.actions.mean())
        if k!=names[0]:
            result[k]['vs_base']=pair_summary(grouped[k],grouped[names[0]])
    return result

def outcomes(name):
    batches=rows(name)
    df=pd.DataFrame(describe(t['job'],g) for t in batches for g in t['out'])
    report=dict(games=len(df),evals=df.evals.sum(),turns=df.turns.sum(),actions=df.actions.sum(),hits=df.hits.sum(),
          endings=Counter(df.end),captures=df.captures.sum(),max_chain=df.mc.max(),cells={})
    if name=='follow':
        df['init']='branch'
        for typ,z in df.groupby('group'):
            tab=z.pivot(index='seed',columns='arm',values='score')
            report['cells'][typ]=dict(pairs=pair_summary(tab.A,tab.B),Awins=tab.A.sum(),Bwins=tab.B.sum())
    else:
        for k,z in list(df.groupby('init'))+[('pooled',df)]:
            if k=='pooled' and name=='launch': continue
            cell=dict(seeds=len(z.drop_duplicates(['init','seed'])),prefixes=len(z.drop_duplicates(['init','prefix'])),
                      boards=len(z.drop_duplicates(['init','sym'])))
            if name=='duel': cell.update(duel(z))
            else:
                seq=['equal','B+1','W+1'] if name=='clock' else ['H8','E5','A1']
                cell.update(both=arms(z,seq))
                cell['models']={int(it):arms(rows1,seq) for it,rows1 in z.groupby('b')}
                if name=='clock':
                    assert (z.groupby(['init','seed']).prefix.nunique()==1).all()
                    same=z[z.db==0]
                    # Bookkeeping with numbers of collections frozen is not a legal continuation.
                    cell['holds']={'B+1':(same['diff']>=0).sum(),'W+1':(same['diff']>0).sum()}
            report['cells'][k]=cell
    save(DATA/f'{name}_stats.json',report,True)
    df.to_csv(DATA/f'{name}.csv',index=False)
    print(name,{k:v for k,v in report.items() if k!='cells'})
    for k,c in report['cells'].items():
        print(k,c.get('pairs',c.get('score_vs_half',{j:r['wins'] for j,r in c.get('both',{}).items()})))

def comparisons():
    out=[]
    for row in rows('compare'):
        typ=row['job']['typ']; cases=row['job']['cases']
        for c,s in zip(cases,row['out']):
            assert c['gid']==s['gid'] and c['k']==s['k']
            x={k:c[k] for k in ('gid','k','typ','p','rb','rw','u','v','played')}
            x.update(evals=s['evals'],priorA=s['priorA'],priorB=s['priorB'],value=s['pre'])
            for ch in ['A','B']:
                a=s[ch]['action']
                assert a in c[ch]
                x[ch]=a
                x['historical'+ch]=int(c['played'] in c[ch])
                for it in ['215','220']: x[ch+it]=s[ch][it]['value']
            out.append(x)
    df=pd.DataFrame(out);assert not df.duplicated(['gid','typ']).any()
    df.to_csv(DATA/'compare.csv',index=False)
    stats={}
    for k,z in df.groupby('typ'):
        x=z.A220-z.B220;y=z.A215-z.B215
        v=dict(n=len(z),a_played=z.historicalA.sum(),b_played=z.historicalB.sum(),
              aprior=z.priorA.mean(),bprior=z.priorB.mean(),agreement=(x*y>0).sum(),
              positive=((x>0)&(y>0)).sum(),negative=((x<0)&(y<0)).sum(),
              Bopposed5=((x<=-.05)&(y<=-.05)).sum(),Aahead5=((x>=.05)&(y>=.05)).sum())
        for it in ['220','215','mean']:
            if it=='mean':
                a=(z.A220+z.A215)/2;b=(z.B220+z.B215)/2
            else: a=z['A'+it];b=z['B'+it]
            v[it]=dict(pair_summary(a,b),median=np.median(a-b),quartiles=np.quantile(a-b,[.25,.75]))
        print(k,v['mean'],flush=True)
        stats[k]=v
    save(DATA/'compare_stats.json',stats,True)

def grid():
    df=pd.DataFrame(d for row in rows('clockgrid') for d in row['out'])
    assert not df.duplicated(['it','gid','u','v']).any()
    df.to_csv(DATA/'clockgrid.csv',index=False)
    result={}
    for it,z in df.groupby('it'):
        p=z.pivot_table(index='u',columns='v',values='take',aggfunc='sum')
        opts={k:z.pivot_table(index='u',columns='v',values=k).to_numpy()
              for k in ['take','score','prior','mass','raw']}
        result[int(it)]=dict(own=list(p.index),opp=list(p.columns),totals=p.to_numpy(),**opts)
        print(it,p)
    save(DATA/'clockgrid_stats.json',result,True)

def book():
    records=[]
    for z in rows('book'):
        j=z['job'];n=j['n']
        for d in z['out']:
            mv=d['moves']
            rec=dict(n=n,r=j['r'],it=j['it'],first=coord(mv[0],n),
                     response=coord(mv[1],n) if len(mv)>1 else '-',black=d['black'],
                     next=coord(d['top'][0][0],n),visits=d['top'][0][1])
            if len(mv)==1:
                rec['d4_best']=coord(int(np.argmax(d['prior'])),n);rec['prior']=max(d['prior'])
            records.append(rec)
    df=pd.DataFrame(records)
    df.to_csv(DATA/'replies.csv',index=False)
    d=[]
    for z in rows('traces'):
        j=z['job'];n=j['n'];s=State(n,j['r']);labels=[coord(j['first'],n)]
        s.step(j['first'])
        for a in z['out']:
            mv=a['top'][0][0]
            labels.append(label(s,mv))
            s.step(mv)
        d.append(dict(it=j['it'],n=n,r=j['r'],line=labels))
    print(d);save(DATA/'traces.json',d,True)
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='compare': comparisons()
        elif k=='clockgrid':grid()
        elif k=='book':book()
        else: outcomes(k)
