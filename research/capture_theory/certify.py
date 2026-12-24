"""Exact one-turn enumeration and test of the two-step threat rule."""
from base import *
from ledger import best_unions,profile
from patterns import get_table
import _exact

def witness(s):
    """Materialize a longest possible capture chain. Stop at the first following bonus placement."""
    p=s.to_play; n=s.n
    F=fours(s.board,n,p); gap={j:h for u,h,o,j in F}
    line=pack(F)[:s.total_stones(-p)]
    moves=[]; t=s.clone()
    for k,j in enumerate(line):
        a=gap[j]; assert t.board[a]==0
        moves.append(a);t.step(a)
        if t.phase==CHOOSE:
            b,=[b for b in t.legal_actions() if axis_line(b,a,n)==windows(n)[j]]
            moves.append(b); t.step(b)
        if t.phase==REMOVE:
            h=gap[line[k+1]] if k+1<len(line) else -1
            z=t.legal_actions()
            # If the next gap is clear, use the free deletion on another blocker or any stone.
            if h not in z: h=next((gap[v] for v in line[k+2:] if gap[v] in z),z[0])
            t.step(h);moves.append(h)
        assert t.done or (t.phase==PLACE and t.to_play==p and t.is_bonus_move)
        assert t.total_captures-s.total_captures==k+1
    return moves,len(line)

def exhaustive(gs,turns):
    rng=np.random.default_rng(9271)
    results=[]
    for capacity,count in [(0,128),(1,512),(2,256),(3,12)]:
        items=turns.query('potential==@capacity').sample(count,random_state=rng)
        edges=leaves=0
        for r in items.itertuples():
            st=replay(gs[r.gid],r.i)
            moves,guess=witness(st)
            m,num,tips,pv=_exact.brute(cppgame(st))
            assert m==capacity==guess
            edges+=num; leaves+=tips
            results.append(dict(gid=r.gid,i=r.i,capacity=capacity,edges=num,leaves=tips,packed=moves,brute=pv))
        print('capacity',capacity,'tested',count,'edges',edges,flush=True)
    save(DATA/'exhaustive.json.gz',results)
    return dict(roots=len(results),by_capacity=Counter(r['capacity'] for r in results),
                actions=sum(r['edges'] for r in results),failed=0)

def validate_geometry(gs,turns):
    # All legal candidate moves tested by stepping the engine and re-reading planes.
    z=turns.query('u>=2 and v>0 and my==0 and opp==0 and turn>10')
    chosen=z.sample(300,random_state=914297)
    counts=Counter()
    for row in chosen.itertuples():
        s=replay(gs[row.gid],row.i)
        p=s.to_play
        old,ready,build,flex,double,_=profile(s.board,s.n,p)
        links=defaultdict(set)
        for w in windows(s.n):
            if sum(s.board[a]==p for a in w)==3 and all(s.board[a]!=-p for a in w):
                u,v=[a for a in w if not s.board[a]]
                links[u].add(v);links[v].add(u)
        assert not ready
        root=cppgame(s)
        for a in s.legal_actions():
            t=advance(root,a)
            assert t.to_play!=p and t.phase==PLACE and not t.done
            sp,_=t.encode_features()
            assert sp[5].sum()==0
            after=set(np.flatnonzero(sp[6]))
            assert links[a]==after and (a in double)==(len(after)>=2)
            qq=best_unions(fours(t.board,t.n,p))[0]
            assert qq-old['Q']==int(a in build)
            counts['moves']+=1
            if len(after)>=2:
                counts['forks']+=1
                for b in t.legal_actions():
                    z=advance(t,b)
                    assert not z.done and z.to_play==p
                    assert z.encode_features()[0][5].sum()>0
                    counts['fork_replies']+=1
            elif len(after)==1:
                z=advance(t,next(iter(after)))
                assert not z.done and z.to_play==p
                assert z.encode_features()[0][5].sum()==0
                counts['single_blocks']+=1
        counts['roots']+=1
    print('geometry',counts,flush=True)
    return counts

def verify_all(gs,turns):
    # Construct actual moves for every high capacity, plus independent random lower capacities.
    subset=pd_concat([turns.query('potential>=5'),turns.query('1<=potential<=4').sample(5000,random_state=42)])
    verified=Counter()
    for row in subset.itertuples():
        s=replay(gs[row.gid],row.i)
        _,m=witness(s)
        assert m==row.potential
        verified[m]+=1
    return verified
def pd_concat(x):
    from pandas import concat
    return concat(x)

if __name__=='__main__':
    gs=load(TMP/'recent.json.gz')
    turns=get_table('turns')
    checks=dict(exhaustive=exhaustive(gs,turns),geometry=validate_geometry(gs,turns),constructed=verify_all(gs,turns))
    print(checks,flush=True)
    save(DATA/'certificates.json',checks,True)
