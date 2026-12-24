"""Pre-specified matched-board reserve and legal-action interventions, plus fresh continuation games."""
from compute import *
from arena import play_batch
import _choices
N=96
def separate(states,groups,it,sims,orient=0,utility=0):
    if not states: return []
    assert all(len(g)>0 and set(g)<=set(s.legal_actions()) for s,g in zip(states,groups))
    results=_choices.search([cppgame(s) for s in states],functools.partial(raw,it=it,utility=utility),
                         sims,orient,1.5,.25,5,True,[list(g) for g in groups])
    for res,g in zip(results,groups):
        assert all(a in g for a,*_ in res[1])
        if len(g)==1: assert res[1][0][1]==sims-1
    return results
def cases():
    from patterns import get_table
    gs=load(TMP/'recent.json.gz')
    games,t,r,c=map(get_table,['games','turns','remove','choose'])
    ok=games.query('n==15 and rb==rw').gid
    t=t[t.gid.isin(ok)]; r=r[r.gid.isin(ok)]
    p=t.query('i==46 and p==1 and cap==0 and theirs==0 and my>0 and opp>0')
    early=t.query('my>0 and u>=6 and v>=6 and cap+theirs==0').groupby('gid',as_index=False).first()
    late=t.query('my>0 and opp>0 and u==2 and v>0')
    # Points that are not our own instant completion, regardless of whether played.
    refill=r.query('v>=2 and unlock==0')
    # Forced-class comparison for the bonus action: a legal capture vs any quiet placement.
    chain=r.query('v>=2 and free+unlock>0')
    choices=c.query('n==15 and dmin<dmax and v>=1')
    result={}
    rng=np.random.default_rng(261224)
    for typ,frame in [('stock',p),('early',early),('late',late),('refill',refill),('chain',chain),('line',choices)]:
        # Uniform over eligible games, then uniform over eligible occurrences in the game.
        frame=frame.iloc[rng.permutation(len(frame))].drop_duplicates('gid')
        samples=[]
        for row in frame.itertuples():
            g=gs[row.gid]; k=row.i+(typ in ['refill','chain'])
            s=replay(g,k)
            legal=s.legal_actions()
            H=sorted(capture_points(s))
            if typ=='line':
                st=replay(g,k-1)
                F=fours(st.board,st.n,st.to_play)
                best=[]
                for a in legal:
                    wi=actual_line(st,[g['moves'][k-1],a])
                    if len(pack(F,first=wi))==row.dmax: best.append(a)
                A=best; B=[a for a in legal if a not in A]
            elif typ=='refill':
                A=[row.r]
                assert row.r not in H
                B=[a for a in legal if a not in H and a!=row.r]
            else:
                A=H;B=[a for a in legal if a not in H]
            if not A or not B: continue
            assert set(A)<=set(legal) and set(A).isdisjoint(B)
            x=dict(gid=row.gid,k=k,rb=g['rb'],rw=g['rw'],prefix=g['moves'][:k],n=15,typ=typ,
                   A=A,B=B,played=g['moves'][k],p=s.to_play,u=side(s)[0],v=side(s)[1])
            samples.append(x)
            if len(samples)==N: break
        assert len(samples)==N
        print(typ,len(frame),len(samples),flush=True)
        result[typ]=samples
    save(TMP/'cases.json',result)
    return result

def position(x,stock=None):
    rb=x['rb'] if stock is None else 23+stock
    rw=x['rw'] if stock is None else 23+stock
    s=State(x['n'],rb,rw)
    for a in x['prefix']: s.step(a)
    if stock is not None: assert side(s)==(stock,stock) and s.ply==46 and not s.total_captures
    return s

def stock_jobs(c):
    for it in ITS:
        for i in range(0,len(c),4):
            for k in [1,2,3,4,5,6,8,12,16,20]:
                yield dict(it=it,sims=96,orient=(i//4)%8,stock=k,cases=c[i:i+4])
def stock_eval(j):
    cases=j['cases']; it=j['it']; sims=j['sims']
    sts=[position(x,j['stock']) for x in cases]
    r=d4(sts,it,batch=4)
    m=search(sts,it,sims,orient=j['orient'],top=0)
    out=[]
    for s,x,(p,v,sd,vs),res in zip(sts,cases,r,m):
        H=x['A']
        mass=sum(t[1] for t in res[1] if t[0] in H)/(sims-1)
        out.append(dict(gid=x['gid'],stock=j['stock'],it=it,prior=p[H].sum(),value=v,sd=sd,
                        mass=mass,top=res[1][0][0],take=int(res[1][0][0] in H),score=rate(s,res,1),evals=res[2]))
    return out
def compare_jobs(c):
    for k in ['early','late','refill','chain','line']:
        for i in range(0,len(c[k]),4):
            yield dict(typ=k,choice_sims=128,sims=384,orient=(i//4)%8,cases=c[k][i:i+4])
def compare(j):
    cases=j['cases']
    states=[position(x) for x in cases]
    pri=d4(states,220,batch=4)
    results=[dict(gid=x['gid'],k=x['k'],played=x['played'],priorA=p[x['A']].sum(),priorB=p[x['B']].sum(),
                  pre=v,sd=sd,evals=0) for x,(p,v,sd,_) in zip(cases,pri)]
    for k in ['A','B']:
        # Class constrained MCTS for selecting a concrete action, independent fresh
        # child searches with both checkpoints for evaluation. A singleton needs no tree.
        keep=[index for index,x in enumerate(cases) if len(x[k])>1]
        choices=separate([states[i] for i in keep],[cases[i][k] for i in keep],220,j['choice_sims'],j['orient'])
        action=[x[k][0] for x in cases]
        for i,res in zip(keep,choices):
            action[i]=res[1][0][0];results[i]['evals']+=res[2]
        sub=[advance(s,a) for s,a in zip(states,action)]
        for i,a in enumerate(action): results[i][k]=dict(action=a)
        for it in [220,215]:
            m=many(sub,it=it,sims=j['sims'],orient=(j['orient']+3)%8,top=2,chunk=4)
            for s,x,stats,res in zip(sub,cases,results,m):
                stats['evals']+=res[2]
                stats[k][str(it)]={'value':rate(s,res,x['p']),'pv':res[1][0][-1] if res[1] else [],'depth':res[3]}
    return results

def follow_jobs(bs,howmany=48,sims=24):
    for row in bs:
        j=row['job'];typ=j['typ']
        if typ=='line': continue
        for p in [0,2]:
            starts=[]
            for k in range(p,min(p+2,len(row['out']))):
                x=j['cases'][k]
                if NEXT[typ]>=howmany: break
                NEXT[typ]+=1
                d=row['out'][k]
                starts.extend([dict(rb=x['rb'],rw=x['rw'],seed=x['gid'],black=220,white=220,arm=arm,
                     perspective=x['p'],prefix=x['prefix']+[d[arm]['action']]) for arm in ['A','B']])
            if starts: yield dict(n=15,sims=sims,orient=(j['orient']+p+5)%8,kind=typ,starts=starts)
NEXT=Counter()
def run(k):
    if k=='cases': return cases()
    if k=='stock': return runset(k,stock_jobs(load(TMP/'cases.json')['stock']),stock_eval)
    if k=='compare': return runset(k,compare_jobs(load(TMP/'cases.json')),compare)
    if k=='follow':
        NEXT.clear()
        d=runset(k,follow_jobs(load(DATA/'compare.json.gz')),play_batch)
        from collect import audit
        print(audit([g for row in d for g in row['out']]),flush=True)
        return
    raise ValueError(k)
if __name__=='__main__':
    for k in sys.argv[1:]: run(k)
