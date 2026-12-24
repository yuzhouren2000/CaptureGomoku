"""One opposing stone in hand. Find all feasible capture counts for an immediate denial.
An immediate denial ends the turn with at least one stone in hand and no opposing
completion. Study domain: no board-full risk, no possible attack on the reserve.
"""
from base import *
from patterns import get_table
from seven import supports
import time

def cover(sets,k):
    """Find <= k cells meeting every mask. The branching is exact."""
    if not sets: return 0
    if not k: return None
    u=min(sets,key=int.bit_count)
    # A disjoint subfamily gives a cheap lower bound.
    dis=0;bound=0
    for v in sets:
        if not v&dis:
            bound+=1
            if bound>k: return None
            dis|=v
    for a in sorted(bits(u),key=lambda a:-sum(1 for t in sets if t>>a&1)):
        z=cover([t for t in sets if not t>>a&1],k-1)
        if z is not None: return z|(1<<a)
    return None

def execute(s,F,us,d,h):
    """Realize a feasible packing and a set of removals in a legal order."""
    pairs=[]
    for u in us:
        ok,y,j=max((o,-y,j) for x,y,o,j in F if x==u and (o or d>>y&1))
        pairs.append((ok,-y,j))
    pairs.sort(reverse=True)
    assert not pairs or pairs[0][0]
    moves=[];t=s.clone();p=s.to_play
    def step(a):
        moves.append(a); t.step(a)
    for i,(_,y,j) in enumerate(pairs):
        step(y)
        if t.phase==CHOOSE:
            b,=[b for b in t.legal_actions() if axis_line(b,y,t.n)==windows(t.n)[j]]
            step(b)
        assert t.phase==REMOVE
        r=pairs[i+1][1] if i+1<len(pairs) else -1
        a=r if r>=0 and d>>r&1 else next(bits(d))
        step(a);d^=1<<a
    assert not d and t.to_play==p and not t.done
    if h is None:
        own=capture_points(t)
        h=next((y for y in t.legal_actions() if y not in own),None)
        # An explicit precondition for these replay positions. If every point
        # scored, filling out a set of unneeded deletions would need extra care.
        assert h is not None
    step(h)
    assert not t.done and t.to_play==-p and not capture_points(t)
    assert side(t)[0]==1 and side(t)[1]>0
    return moves

def denials(s):
    assert not s.done and s.phase==PLACE and side(s)[1]==1
    assert s.total_stones(1)+s.total_stones(-1)<s.n**2
    n,p=s.n,s.to_play
    F=fours(s.board,n,p); G=fours(s.board,n,-p)
    B=bitset(s.board,p); W=bitset(s.board,-p)
    # No reserve damage can be inflicted before the turn changes on these boards.
    assert len(pack(F))<=W.bit_count()
    cards=sorted(set(u for u,*_ in F))
    free={u for u,h,o,j in F if o}
    options={}
    for us in supports(cards if free else []):
        k=len(us)
        if k in options or (k and free.isdisjoint(us)): continue
        if k==0 and side(s)[0]==1: continue
        old=sum(us); black=B^old
        locks=[sum(1<<h for a,h,o,j in F if u==a) for u in us if u not in free]
        # These are the opponent's old fours with no remaining friendly blocker.
        targets=[(u,h) for u,h,o,j in G if not black>>h&1]
        # The final quiet move cannot itself require another collection.
        forced={h for u,h,o,j in F if u&old==0}
        safe=sorted({h for u,h in targets}-forced)
        for h in safe+[None]:
            must=locks+[u for u,y in targets if y!=h]
            d=cover(must,k)
            if d is None: continue
            for a in bits(W^d):
                if d.bit_count()==k:break
                d|=1<<a
            assert d.bit_count()==k
            options[k]=execute(s,F,us,d,h)
            break
    return options

def run():
    gs=load(TMP/'recent.json.gz');t=get_table('turns')
    z=t[t.v==1]
    ts=time.perf_counter();stats=Counter();rows=[]
    for j,row in enumerate(z.itertuples()):
        g=gs[row.gid]
        s=replay(g,row.i)
        options=denials(s)
        realized=row.u+4*row.got>1 and row.left==0
        if realized: assert row.got in options and row.won
        stats['roots']+=1
        stats['possible']+=bool(options)
        stats['actual']+=realized
        stats['missed_loss']+=bool(options) and not realized and not row.won
        stats['scoring_required']+=bool(options) and min(options)>0
        stats['max_forbidden']+=bool(options) and row.potential not in options
        stats['max_needed']+=bool(options) and min(options)==row.potential and row.potential>0
        best=min(options) if options else -1
        rows.append(dict(gid=row.gid,i=row.i,p=row.p,it=g['iteration'],n=s.n,u=row.u,
                         v=row.v,enemy=row.opp,own=row.my,potential=row.potential,got=row.got,
                         full=row.full,won=row.won,actual=int(realized),best=best,possible=sorted(options),
                         line=options.get(best,[])))
        if j%2500==0: print(j,round(time.perf_counter()-ts,1),stats,flush=True)
    save(DATA/'finish.json.gz',rows)
    print(stats)
    save(DATA/'finish_stats.json',stats,True)
if __name__=='__main__':run()
