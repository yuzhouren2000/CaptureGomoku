"""A unique fork guarantees a collection but can still lose. Exact equal-stock example."""
from restraint import *
from twoturns import graph
from endgames import interleaved
import _quiet,_verifyquiet

def trap():
    return interleaved(7,14,'A1 B1 D1 F1 G1 A2 B4 C4 E4 B7 E7 G7',
                       'B2 B3 B5 B6 C2 C3 C5 C6 E2 E3 E5 E6')
def coords(xs):return {idx(x,7) for x in xs.split()}
def prove_trap():
    g=trap();s=replay(g)
    G=graph(s,1)
    assert side(s)==(2,2) and not capture_points(s) and not holes(fours(s.board,7,-1))
    a=idx('D4',7);b=idx('A4',7);c=idx('F4',7)
    assert {z for z in G if len(G[z])>1}=={a} and G[a]=={b,c}
    def lose_by_quiet(t):
        assert t.to_play==WHITE and side(t)[1]==0
        m=next(z for z in t.legal_actions() if z not in capture_points(t))
        u=advance(t,m)
        assert u.done and u.winner==WHITE and u.term_reason==2
    count=Counter()
    other={};branches=[];residual={}
    for x in s.legal_actions():
        if x==a:continue
        t=advance(s,x)
        H=holes(fours(t.board,7,1))
        assert len(H)<=1 and not capture_points(t)
        y=next(iter(H)) if H else t.legal_actions()[0]
        u=advance(t,y)
        assert not capture_points(u)
        for z in u.legal_actions():
            lose_by_quiet(advance(u,z))
            count['refuted_seconds']+=1
        other[x]=y
    t=advance(advance(s,a),b)
    assert side(t)==(1,1) and capture_points(t)=={c}
    for x in t.legal_actions():
        if x!=c:
            lose_by_quiet(advance(t,x))
            count['ignored_completion']+=1
    q=advance(t,c);assert q.phase==REMOVE
    for d in q.legal_actions():
        u=advance(q,d);assert not capture_points(u)
        for y in u.legal_actions():
            v=advance(u,y);assert v.to_play==WHITE and side(v)==(1,4)
            hide=1 if d==b else d%7
            holes2=[idx(col+'4',7) for col in 'BCE' if ord(col)-65!=hide]
            holes2.sort(key=lambda k:k==y)
            first,second=holes2
            assert first!=y
            tail=[first,y,second,idx('D1',7),idx('C5' if d==b else 'D4',7)]
            for j,z in enumerate(tail):
                assert v.to_play==WHITE and v.phase==(REMOVE if j%2 else PLACE)
                v.step(z)
            assert side(v)==(4,8) and v.to_play==BLACK and not capture_points(v)
            if d in residual:assert state_dict(residual[d])==state_dict(v)
            else:residual[d]=v
            branches.append([a,b,c,d,y]+tail)
            count['capture_branches']+=1
    assert len(residual)==13 and len(other)==24
    ends={}
    for d,s in sorted(residual.items()):
        att=bitset(s.board,BLACK);defn=bitset(s.board,WHITE)
        assert att.bit_count()==8 and defn.bit_count()==5
        ok,n,vis,forced,exceptions=_quiet.defend(7,att,defn,4)
        assert ok and not exceptions
        attacker,defender,blocks=_verifyquiet.verify(cppgame(s))
        assert attacker==defender and vis[2:6]==attacker[2:] and forced[:6]==blocks
        tot=1
        for k in range(4,0,-1):
            tot*=28+2*k
            assert tot==attacker[k]
        count['leaves']+=tot
        count['attacker_moves']+=sum(attacker)
        ends[coord(d,7)]=dict(att=att,guard=defn,moves=attacker,blocks=blocks)
    print(count)
    save(DATA/'trap.json.gz',dict(game=g,nonfork=other,branches=branches,counts=count,ends=ends))
if __name__=='__main__':prove_trap()
