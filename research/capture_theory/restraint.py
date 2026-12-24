"""Reachable counterexamples. A collection loses even with the best removal and bonus."""
from base import *
import _quiet,_verifyquiet
import time

def setup():
    b='B2 B3 B5 B6 D2 D3 D5 D6 E2 E3 E5 E6'.split()
    w='B4 C4 D4 E4 A1 D1 G1 A7 D7 G7 A3'.split()
    g=dict(n=7,rb=13,rw=13,moves=[idx(t,7) for xy in zip(b,w) for t in xy]+[idx(b[-1],7)])
    return g

def setup9():
    # A shorter material proof with deliberately unequal initial stocks.
    g=dict(n=9,rb=10,rw=21,moves=[])
    s=State(9,10,21)
    def do(label):
        a=idx(label,9)
        g['moves'].append(a);s.step(a)
    ws='A1 C3 C4 C6 I1 C7 D3 D4 I9 D6 D7 E3 H9 E4 E6 E7'.split()
    do('C5'); do('A1')
    for j in range(4):
        for point in 'D5 C1 E5 D1 F5 E1 I9 F1 B5 A1 C5 B1 I9 A1'.split():
            do(point)
        assert s.total_captures==2*j+2 and s.on_board_black==s.on_board_white==1
    for i in range(1,16):
        if i in (4,8,12):
            do('B5');do(ws[i-4])
        do('CDEF'[i%4]+'5')
        do(ws[i])
    assert side(s)==(2,1) and s.to_play==BLACK and s.total_captures==11
    return g
def verify9():
    g=setup9();s=replay(g);X=capture_points(s)
    assert len(X)==2 and not holes(fours(s.board,9,WHITE))
    stats=Counter();example=None
    for a in s.legal_actions():
        t=advance(s,a)
        if a not in X:
            assert side(t)==(1,1) and not capture_points(t)
            stats['quiet']+=1
            continue
        for d in t.legal_actions():
            u=advance(t,d)
            assert not capture_points(u)
            for q in u.legal_actions():
                v=advance(u,q)
                assert side(v)==(1,5) and v.to_play==WHITE
                good=[idx(c+'5',9) for c in 'CDE' if ord(c)-65!=d%9 or d//9 not in (2,3,5,6)]
                good.sort(key=lambda a:a==q)
                x,y=good[:2]
                assert x!=q
                v.step(x)
                assert v.phase==REMOVE
                v.step(q)
                v.step(y)
                assert side(v)==(9,4) and v.total_stones(BLACK)==4
                z=next(a for a in v.legal_actions() if a not in capture_points(v))
                v.step(z)
                assert v.to_play==BLACK and side(v)==(4,8)
                stats['capture_branches']+=1
                if example is None:example=[a,d,q,x,q,y,z]
    return dict(game=g,counts=stats,line=example)
def prove():
    g=setup();s=replay(g)
    assert s.to_play==WHITE and side(s)==(2,1) and s.ply==23
    assert not holes(fours(s.board,7,1))
    H=capture_points(s)
    assert H=={idx(a,7) for a in ('A4','F4')}
    results={}; branches=[];wins=[];counts=Counter(); endgames={}
    for a in s.legal_actions():
        t=advance(s,a)
        if a not in H:
            wins.append(a)
            assert side(t)==(1,1) and t.to_play==BLACK and not capture_points(t)
            for b in t.legal_actions():
                u=advance(t,b)
                assert u.to_play==WHITE and not u.done and side(u)==(1,0)
                h=next(x for x in u.legal_actions() if x not in capture_points(u))
                r=advance(u,h)
                assert r.done and r.winner==WHITE
                counts['quiet_black_replies']+=1
            continue
        assert t.phase==REMOVE
        for d in t.legal_actions():
            u=advance(t,d); assert u.is_bonus_move and not capture_points(u)
            for z in u.legal_actions():
                v=advance(u,z)
                assert v.to_play==BLACK and side(v)==(1,5)
                choices=[idx(c+'4',7) for c in 'BDE' if ord(c)-65 != d%7]
                choices.sort(key=lambda a:a==z)
                x,y=choices
                assert x!=z
                # Black can take both surviving vertical fours. Delete the
                # just-played stone before using its point if necessary.
                final=d-2 if d%7==3 else idx('D4',7)
                reply=[x,z,y,idx('A3',7),final]
                for j,b in enumerate(reply):
                    assert v.to_play==BLACK and v.phase==(REMOVE if j%2 else PLACE)
                    v.step(b)
                assert v.to_play==WHITE and side(v)==(5,8)
                if d in endgames:
                    other=endgames[d]
                    assert state_dict(v)==state_dict(other)
                else: endgames[d]=v
                branches.append([a,d,z]+reply)
                counts['capture_branches']+=1
    assert len(endgames)==12 and len(wins)==24 and len(branches)==744
    print(counts,flush=True)
    ts=time.perf_counter()
    for d,s in sorted(endgames.items()):
        w=bitset(s.board,WHITE);b=bitset(s.board,BLACK)
        assert not capture_points(s) and w.bit_count()==6 and b.bit_count()==4
        ok,n,visited,forced,escape=_quiet.defend(7,w,b,5)
        assert ok and not escape
        print('search',coord(d,7),n,visited,forced,flush=True)
        white,black,blocks=_verifyquiet.verify(cppgame(s))
        assert white==black and visited[2:6]==white[2:] and forced[:6]==blocks,(white,black,visited,forced,blocks)
        num=1
        for k in range(5,0,-1):
            num*=29+2*k
            assert num==white[k]
        results[coord(d,7)]=dict(w=w,b=b,white=white,black=black,blocks=blocks)
        counts['white_nodes']+=sum(white)
        counts['black_nodes']+=sum(black)
        counts['leaves']+=num
        print('verified',coord(d,7),num,round(time.perf_counter()-ts,2),flush=True)
    save(DATA/'restraint.json.gz',dict(game=g,wins=wins,loss=branches,ends=results,counts=counts,asymmetric=verify9()))
    print(counts)
if __name__=='__main__':prove()
