"""Six stones each. How many harvests can Black force before handing over a third time?"""
from base import *


def position(split):
    black='H8 I8 J8 '+('H10 I10 J10' if split else 'I7 I9 C3')
    white='A1 A8 A15 O1 O8 O15'
    moves=[idx(pt,15) for pair in zip(black.split(),white.split()) for pt in pair]
    return dict(n=15,rb=34,rw=34,moves=moves)


def run():
    from value_features import describe
    for split in [False,True]:
        board=replay(position(split))
        d=describe(board,BLACK)
        assert (d['Q'],d['M'],d['H'],d['growth'],d['fork'],d['robust'],d['T'])==(0,0,0,8,4,2,1+split)
        assert not describe(board,WHITE)['two'] and not describe(board,WHITE)['T']
    def pt(q):return idx(q,15)
    root=cppgame(board)
    s=advance(root,pt('K8'))
    cases=closed=0
    for x in s.legal_actions():
        t=advance(s,x)
        assert t.phase==PLACE and t.to_play==BLACK and t.total_captures==0
        switch=x==pt('K10')
        t.step(pt('G10' if switch else 'K10'))
        assert t.phase==PLACE and t.to_play==WHITE and t.total_captures==0
        for y in t.legal_actions():
            u=advance(t,y)
            assert u.to_play==BLACK and u.phase==PLACE and not u.done and u.total_captures==0
            a=[pt('G8'),pt('L8')]
            b=[pt('F10'),pt('K10')] if switch else [pt('G10'),pt('L10')]
            blocked={x,y}
            if set(a)<=blocked:a,b=b,a
            u.step(next(i for i in a if i not in blocked))
            assert u.phase==REMOVE
            if set(b)<=blocked:closed+=1
            # Always remove the first white reply, freeing at least one end in row two.
            u.step(x)
            u.step(next(i for i in b if i!=y))
            assert u.phase==REMOVE
            u.step(y)
            assert not u.done and u.to_play==BLACK and u.total_captures==2
            assert (u.reserve_black,u.reserve_white)==(34,26)
            cases+=1
    assert cases==212*210
    result=dict(first_replies=212,reply_pairs=cases,both_ends_blocked=closed,
                cross=position(False),parallel=position(True))
    print(result)
    save(DATA/'opening_race.json',result,True)


if __name__=='__main__':run()
