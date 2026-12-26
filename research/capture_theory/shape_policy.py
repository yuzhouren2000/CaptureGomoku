"""Within-position contrasts of opening shapes. Policy only, no game outcomes."""
from base import *
from network import d4, torch
from patterns import get_table


def features(s,a):
    n=s.n
    p=s.to_play
    touched=set()
    cut=make=count=0
    triples=set()
    for w in bycell(n)[a]:
        mine=tuple(b for b in w if s.board[b]==p)
        theirs=sum(s.board[b]==-p for b in w)
        if mine and theirs:continue
        if mine:touched.add(w[1]-w[0])
        if len(mine)==2:
            count+=1
            triple=tuple(sorted(mine+(a,)))
            triples.add(triple)
        cut=max(cut,theirs)
        make=max(make,len(mine))
    last=s.last_place_idx
    dist=max(abs(a//n-last//n),abs(a%n-last%n))
    # Require a unique triple, and distinguish three consecutive stones from
    # all triples containing a gap. A five-cell segment can repeat a triple.
    solid=None
    if make==2 and len(triples)==1 and cut<4:
        x,y,z=next(iter(triples))
        solid=(y-x==z-y and y-x in (1,n-1,n,n+1))
    return dict(axes=len(touched),cut=cut,make=make,solid=solid,near=dist==1,windows=count)


def sample():
    gs=load(TMP/'recent.json.gz')
    ids=get_table('games').query('n==15 and rb==rw and it>200').gid
    pool=get_table('turns').query('gid in @ids and cap==0 and theirs==0 and u>=10 and v>=10')
    rng=np.random.default_rng(8850)
    taken=set()
    for lo,hi in [(5,12),(13,20),(21,30),(31,46)]:
        items=[]
        eligible=pool.query('@lo<=turn<=@hi')
        for r in eligible.iloc[rng.permutation(len(eligible))].itertuples():
            if r.gid in taken:continue
            g=gs[r.gid]
            s=replay(g,r.i)
            assert s.phase==PLACE and s.total_captures==0
            taken.add(r.gid)
            items.append((r.gid,r.turn,s))
            if len(items)==128:break
        assert len(items)==128
        yield lo,items


def collect():
    torch.set_num_threads(1)
    out=[]
    for lo,items in sample():
        nets=[d4([s for gid,t,s in items],it) for it in [215,220]]
        for i,(gid,t,s) in enumerate(items):
            actions=s.legal_actions()
            row=dict(gid=gid,turn=t,stage=lo,actions=actions)
            for it,preds in zip((215,220),nets):
                row[str(it)]=preds[i][0][actions]
                assert np.isclose(sum(row[str(it)]),1)
            out.append(row)
        print('done',lo,flush=True)
    save(DATA/'shape_policy.json.gz',out)


def describe():
    games=load(TMP/'recent.json.gz')
    results=defaultdict(list)
    profile=defaultdict(list)
    for row in load(DATA/'shape_policy.json.gz'):
        s=replay(games[row['gid']],row['turn']-1)
        actions=row['actions']
        assert s.legal_actions()==actions
        U=np.ones(len(actions))/len(actions)
        inputs=np.stack([U,row['215'],row['220']])
        weights=inputs.T
        traits=[features(s,a) for a in actions]
        tests=[lambda t:t['near'], lambda t:t['axes']>=2,lambda t:t['axes']>0,
               lambda t:t['cut']>=2,lambda t:t['make']>=2 and t['cut']>=2]
        profile[row['stage']].append([inputs[:,[cond(t) for t in traits]].sum(axis=1) for cond in tests])
        # A stratum contains a particular position. In the tighter contrasts
        # match whether the point touches the last move and cuts a two or three.
        for key in ('solid','matched','single_axis','competition','same_windows'):
            groups=defaultdict(lambda:[[],[]])
            for v,w in zip(traits,weights):
                if v['solid'] is None:continue
                if key=='single_axis' and v['axes']!=1:continue
                if key=='competition' and v['solid']==(v['cut']>=2):continue
                cell=(v['near'],v['cut']>=2) if key in ('matched','single_axis') else ()
                if key=='same_windows':
                    cell=(v['near'],v['cut']>=2,v['axes'],v['windows'])
                groups[cell][int(v['solid'])].append(w)
            contrasts=[]
            for gap,straight in groups.values():
                if gap and straight:
                    scores=np.stack([np.mean(gap,axis=0),np.mean(straight,axis=0)])[:,1:]
                    contrasts.append(scores[1]/scores.sum(axis=0))
            if contrasts:results[key].append(np.mean(contrasts,axis=0))
    out={'stages':{},'contrasts':{}}
    for stage,values in profile.items():
        out['stages'][stage]=dict(n=len(values),rows=np.mean(values,axis=0))
    for k,z in results.items():
        out['contrasts'][k]=dict(n=len(z),share=np.mean(z,axis=0),prefer=(np.array(z)>.5).sum(axis=0))
    print(out)
    save(DATA/'shape_summary.json',out,True)


if __name__=='__main__':
    if 'run' in sys.argv:collect()
    describe()
