"""Two opposing stones left. Test a quiet defence certificate in the full game.
A merger of windows with the same pair of empty cells counts as a single edge.
"""
from base import *
from finish import denials
from patterns import get_table
import time

def graph(s,p):
    A=bitset(s.board,p);B=bitset(s.board,-p)
    g=defaultdict(set)
    for w in masks(s.n):
        if w&B or (w&A).bit_count()!=3:continue
        a,b=bits(w^w&A)
        g[a].add(b);g[b].add(a)
    return g

def quiet_options(s):
    p=s.to_play;u,v=side(s);assert u>=3 and v==2
    G=graph(s,-p);F=graph(s,p)
    enemy=holes(fours(s.board,s.n,-p))
    mine=capture_points(s)
    fork={x for x in G if len(G[x])>=2}
    legal=set(s.legal_actions())
    xs=legal-mine
    if enemy:xs&=enemy if len(enemy)==1 else set()
    clear=set(); answer=set()
    for x in xs:
        if any(a!=x and len(G[a]-{x})>1 for a in fork):continue
        clear.add(x)
        # At least two admissible non-scoring placements remain before their reply.
        ready=mine|F.get(x,set())
        assert len(legal)-1-len(ready)>=2
        if any(G.get(h,set())-{x} for h in ready):continue
        answer.add(x)
    return G,fork,clear,answer

def verify_quiet(s,x):
    """Reference engine: construct a reply to every enemy move."""
    d=advance(cppgame(s),x)
    me=s.to_play
    assert d.to_play==-me and not d.done
    assert not d.encode_features()[0][5].any()
    counts=Counter()
    for y in d.legal_actions():
        t=advance(d,y)
        assert side(t)[1]==1 and side(t)[0]>1 and t.to_play==me
        f=t.encode_features()[0]; opp=list(np.flatnonzero(f[6]))
        assert len(opp)<=1
        a=opp[0] if opp else next(v for v in t.legal_actions() if not f[5].flat[v])
        u=advance(t,a)
        assert u.to_play==-me and not u.done and side(u)[0]==1 and side(u)[1]>0
        assert not u.encode_features()[0][5].any()
        counts['replies']+=1
        counts['blocks']+=bool(opp)
    return counts

def against_two(gs,t):
    z=t.query('u>=3 and v==2 and opp<=1')
    records=[];checks=Counter()
    rng=random.Random(3141592)
    for row in z.itertuples():
        g=gs[row.gid]
        s=replay(g,row.i);x=row.firstact
        G,fork,clear,answer=quiet_options(s)
        if answer and (fork or rng.random()<.04):
            checks.update(verify_quiet(s,rng.choice(sorted(answer))))
            checks['roots']+=1
        if x in answer and row.next==0:
            # The certificate specifies a particular second move, which the
            # played game might or might not follow.
            assert not row.got and not row.left and not row.reply
        records.append(dict(gid=row.gid,i=row.i,n=s.n,p=s.to_play,u=row.u,v=row.v,mine=row.my,
                opp=row.opp,edges=sum(len(v) for v in G.values())//2,idx=sorted(fork),
                geom=len(clear),options=len(answer),few=sorted(answer) if len(answer)<=10 else [],
                move=x,taken=int(x in answer),got=row.got,won=row.won,full=row.full))
    save(DATA/'two_defend.json.gz',records)
    print('defence',len(records),checks,flush=True)
    return dict(roots=len(records),possible=sum(r['options']>0 for r in records),checks=checks)

def both_two(gs,t):
    z=t.query('u==2 and v==2 and my==0 and opp==0')
    records=[];counts=Counter()
    for row in z.itertuples():
        g=gs[row.gid]
        s=replay(g,row.i);x=row.firstact;p=s.to_play
        G=graph(s,p);fork={i for i in G if len(G[i])>=2}
        clear=not fours(s.board,s.n,-p)
        secured=[];responses={}
        for a in sorted(fork):
            d=advance(s,a)
            assert not capture_points(d)
            ok=True
            for b in d.legal_actions():
                v=advance(d,b)
                assert side(v)==(1,1) and v.to_play==p and capture_points(v)
                opts=denials(v)
                counts['reply_cases']+=1
                if not opts:
                    ok=False
                    responses[a]=b
                    break
            if ok: secured.append(a)
        if not fork: assert not row.won
        if clear: assert set(secured)==fork
        counts['roots']+=1
        counts['lost_by_no_fork']+=not fork
        counts['has_fork']+=bool(fork)
        counts['forced_win_found']+=bool(secured)
        counts['played_proof_opening']+=x in secured
        counts['converted_given_proof']+=bool(secured) and bool(row.won)
        counts['unclassified']+=bool(fork) and not secured
        counts['found_without_enemy_fours']+=bool(secured) and clear
        records.append(dict(gid=row.gid,i=row.i,n=s.n,p=p,clear=clear,fork=sorted(fork),proof=secured,not_quick=responses,
                move=x,won=row.won,full=row.full))
    save(DATA/'two_equal.json.gz',records)
    print('attack',counts,flush=True)
    return counts
if __name__=='__main__':
    gs=load(TMP/'recent.json.gz');t=get_table('turns')
    r=dict(attack=both_two(gs,t),defence=against_two(gs,t))
    save(DATA/'two_stats.json',r,True)
