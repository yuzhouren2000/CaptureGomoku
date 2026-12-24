"""A stratified family of legal 9x9 two-stone endings with exact labels."""
from compute import *
from ledger import profile
from patterns import get_table
def links(s):
    pairs=defaultdict(lambda:defaultdict(list))
    for w in windows(s.n):
        if sum(s.board[a]==s.to_play for a in w)==3 and all(s.board[a]!=-s.to_play for a in w):
            i,j=[a for a in w if not s.board[a]]
            pairs[i][j].append(w)
            pairs[j][i].append(w)
    return pairs

def category(s):
    F=fours(s.board,s.n,1)
    if holes(F) or fours(s.board,s.n,-1): return
    pairs=links(s)
    good=[v for v in pairs if len(pairs[v])>=2]
    if not good: return 'loss',-1
    if len(good)!=1 or len(pairs[good[0]])!=2: return
    v=good[0]
    axes={w[1]-w[0] for W in pairs[v].values() for w in W}
    if len(axes)==1: return 'line',v
    if len(axes)!=2: return
    sp,_=cppgame(s).encode_features()
    # How many axes can the native run feature see as contiguous >=4 after this placement?
    f=round(float(sp[11].flat[v])*4)
    return 'cross'+str(min(2,f)),v

def gen(count=64):
    rng=random.Random(242668)
    sizes=Counter(); cases=[]
    names=['line','cross0','cross1','cross2','loss']
    for k in range(3000000):
        cells=rng.sample(range(81),24)
        s=State(9,14)
        for j,a in enumerate(cells): s.board[a]=1-2*(j%2)
        s.on_board_white=s.on_board_black=12
        s.reserve_black=s.reserve_white=2;s.ply=24;s.last_place_idx=cells[-1];s.empty_count=57
        if any(abs(sum(s.board[a] for a in w))==5 for w in windows(9)): continue
        cat=category(s)
        if cat is None: continue
        name,v=cat
        if sizes[name]>=count: continue
        g=dict(n=9,rb=14,rw=14,moves=cells)
        assert state_dict(replay(g))==state_dict(s)
        H=profile(s.board,9,1)[4]
        assert H==({v} if v!=-1 else set())
        cases.append(dict(key=f'{name}-{sizes[name]:03}',name=name,game=g,answer=v))
        sizes[name]+=1
        if len(cases)==len(names)*count: break
        if k%10000==0: print('draw',k,sizes)
    print('screened',k+1,sizes)
    assert all(sizes[name]==count for name in names)
    # Include all natural qualifying games separately, never count them in the balanced sample.
    gs=load(TMP/'recent.json.gz')
    tt=get_table('turns').query('u==2 and v==2 and my==0 and opp==0')
    for row in tt.itertuples():
        game=gs[row.gid]
        s=replay(game,row.i)
        if not fours(s.board,s.n,-s.to_play):
            ok=profile(s.board,s.n,s.to_play)[4]
            if not ok: continue
            cases.append(dict(key=f"natural-{row.gid}-{row.i}",name='natural',
                  game=dict(n=s.n,rb=game['rb'],rw=game['rw'],moves=game['moves'][:row.i]),answer=sorted(ok)))
    cases.append(dict(key='motif',name='motif',game=load(DATA/'studies.json')['two']['game'],answer=40))
    save(DATA/'suite.json.gz',dict(cases=cases,screened=k+1))
    return cases
def suite_jobs(cases):
    for it in (220,215):
        groups=defaultdict(list)
        for c in cases: groups[c['name'],c['game']['n']].append(c)
        for (name,n),rows in groups.items():
            for i in range(0,len(rows),5):
                yield dict(it=it,orient=(i//5)%8 if name!='motif' else 0,n=n,name=name,cases=rows[i:i+5])
def suite_batch(job):
    states=[replay(c['game']) for c in job['cases']]
    it=job['it']
    prior=d4(states,it,batch=5)
    results=[]
    for c,s,(p,v,sd,orient) in zip(job['cases'],states,prior):
        a=c['answer']
        a=a if isinstance(a,list) else [a] if a>=0 else []
        results.append(dict(key=c['key'],name=c['name'],answer=a,evals=8,raw=v,sd=sd,prior=p[a].sum(),
                            hit=int(np.argmax(p) in a),best=int(np.argmax(p)),rank=1+(p>p[a].max()).sum() if a else None,
                            scores=orient,prior_array=p if c['name']=='motif' else None))
    for sims in ([8,32,128,512] if job['name'] not in ('loss',) else [32,128]):
        res=search(states,it,sims,orient=job['orient'],top=3,chunk=5)
        for item,entry in zip(results,res):
            item['evals']+=entry[2]
            item[str(sims)]=dict(hit=int(entry[1][0][0] in item['answer']),rating=(1+entry[0])*.5,
                         top=entry[1],depth=entry[3])
    return results

def summarize_suite(items):
    summary={}
    for it in [215,220]:
        out={}
        rows=[x for row in items if row['job']['it']==it for x in row['out']]
        for name in ('line','cross0','cross1','cross2','loss','natural','motif'):
            d=[x for x in rows if x['name']==name]
            q={'n':len(d),'prior_hit':sum(x['hit'] for x in d),'avg_prior':np.mean([x['prior'] for x in d]),
               'avg_value':np.mean([x['raw'] for x in d]),'median_value':float(np.median([x['raw'] for x in d])),
               'raw_above_half':sum(x['raw']>.5 for x in d)}
            for sim in ['8','32','128','512']:
                if sim not in d[0]: continue
                q[sim]=dict(hit=sum(x[sim]['hit'] for x in d),above_half=sum(x[sim]['rating']>.5 for x in d),
                            mean_value=np.mean([x[sim]['rating'] for x in d]))
            out[name]=q
            print(it,name,len(d),q['prior_hit'],[q[t]['hit'] if t in q else None for t in ['8','32','128','512']],round(q['avg_value'],3))
        summary[it]=out
    save(DATA/'suite_stats.json',summary,True)
def study():
    g=load(DATA/'studies.json')['two']['game']
    s=replay(g);h=advance(s,39); t=advance(s,40);q=advance(advance(t,39),31)
    out=[]
    for it in [215,220]:
        sts=[s,h,t,q]
        v=d4(sts,it,batch=4)
        m=search(sts,it,sims=512)
        for a,b,c in zip(sts,v,m):
            out.append(dict(it=it,key=['root','wrong','right','remove'][sts.index(a)],prior=b[0],raw=b[1],score=rate(a,c,1),top=c[1]))
    save(DATA/'study_net.json',out,True)
if __name__=='__main__':
    for mode in sys.argv[1:] or ['gen','run','study']:
        if mode=='gen': gen()
        elif mode=='run': summarize_suite(runset('suite_search',suite_jobs(load(DATA/'suite.json.gz')['cases']),suite_batch))
        elif mode=='study': study()
        else: raise ValueError(mode)
