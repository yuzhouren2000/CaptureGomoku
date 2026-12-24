"""Construct reachable, legal studies and check their claims against the reference game."""
from base import *
from ledger import profile
from patterns import cuts,get_table

def interleaved(n,r,B,W):
    b=B.split();w=W.split()
    assert len(b)==len(w)
    g=dict(n=n,rb=r,rw=r,moves=[idx(z,n) for xy in zip(b,w) for z in xy])
    s=replay(g);assert not s.done and s.to_play==1 and not s.total_captures
    return g
def quiet(s):
    return next(a for a in s.legal_actions() if a not in capture_points(s))
def two():
    g=interleaved(9,14,'B5 C5 F5 E2 E3 E6 A1 I9 G2 A5 A8 G9',
               'D3 D4 D6 I3 H8 H1 C1 I7 E7 H3 A6 A3')
    s=replay(g)
    assert not fours(s.board,9,-1) and not fours(s.board,9,1)
    assert side(s)==(2,2)
    xs=s.legal_actions(); good={};bad={}
    counts=Counter()
    for x in xs:
        t=advance(s,x)
        H=holes(fours(t.board,t.n,1))
        assert not capture_points(t)
        if len(H)<2:
            y=next(iter(H)) if H else t.legal_actions()[0]
            v=advance(t,y)
            assert side(v)==(1,1) and not capture_points(v)
            for a in v.legal_actions():
                u=advance(v,a)
                assert not u.done and u.to_play==-1 and u.reserve_black==0
                end=advance(u,quiet(u))
                assert end.done and end.winner==-1
                counts['refuted_black_seconds']+=1
            bad[coord(x,9)]=coord(y,9)
        else:
            branches=[]
            for y in t.legal_actions():
                v=advance(t,y)
                assert not v.done and v.to_play==1 and side(v)==(1,1)
                a=next(iter(sorted(H-{y})))
                u=advance(v,a);seq=[x,y,a]
                if u.phase==CHOOSE:
                    pick=u.legal_actions()[0]; u.step(pick);seq.append(pick)
                assert u.phase==REMOVE
                u.step(y);seq.append(y)
                assert u.to_play==1 and side(u)==(5,1)
                z=y if y not in capture_points(u) else quiet(u)
                u.step(z); seq.append(z)
                assert u.to_play==-1 and side(u)==(1,4) and not capture_points(u)
                for b in u.legal_actions():
                    r=advance(u,b)
                    assert not r.done and r.to_play==1 and r.reserve_white==0
                    end=advance(r,quiet(r))
                    assert end.done and end.winner==1
                    counts['covered_white_seconds']+=1
                counts['covered_white_firsts']+=1
                branches.append(seq)
            good[coord(x,9)]=branches
    assert list(good)==['E5'] and len(bad)==56
    example=next(a for a in good['E5'] if a[1]==idx('D5',9))
    assert [coord(i,9) for i in example]==['E5','D5','E4','D5','D5']
    return dict(game=g,winning=good,defenses=bad,line=example,counts=dict(counts))

def lines():
    white='A1 A3 B2 H8 I8 H1 I2 A9'
    c=interleaved(9,14,'C5 D5 F5 G5 E3 E4 E6 E7',white)
    d=interleaved(9,14,'C5 D5 E5 F5 C2 G8 H4 B8',white)
    e=interleaved(9,14,'A3 B3 D3 E3 D7 E7 G7 H7','A1 F7 B8 F2 A9 H8 H1 B1')
    out={}
    for name,g in [('cross',c),('ends',d),('blocked',e)]:
        s=replay(g);F=fours(s.board,9,1)
        out[name]=dict(game=g,holes=holes(F),capacity=len(pack(F)))
        print(name,[(coord(h,9),op) for _,h,op,_ in F],len(pack(F)))
    assert len(out['cross']['holes'])==1 and out['cross']['capacity']==2
    assert len(out['ends']['holes'])==2 and out['ends']['capacity']==1
    assert len(out['blocked']['holes'])==1 and out['blocked']['capacity']==2
    s=replay(c);s.step(40)
    for name,a in [('cross',[40,min(s.legal_actions()),0,40,18,18]),
                   ('ends',[idx(k,9) for k in ['B5','A1','A1']]),
                   ('blocked',[idx(k,9) for k in ['C3','F7','F7','B8','B8']])]:
        t=replay(out[name]['game'])
        for x in a: t.step(x)
        assert t.total_captures==out[name]['capacity'] and t.to_play==-1
        out[name]['line']=a
    return out

def stock_hit():
    g=dict(n=9,rb=14,rw=10,moves=[]); s=State(9,14,10)
    def do(u):
        a=idx(u,9); s.step(a);g['moves'].append(a)
    for j,x in enumerate('I9 I8 I7 A3 B3 D3 E3 D7 E7 G7 H7 F5 B5'.split()):
        assert s.to_play==1 and not s.is_bonus_move
        do(x)
        if j in (4,8,12):
            do('E1');do({4:'I9',8:'I8',12:'I7'}[j])
        do('ABCD'[j%4]+'1')
    assert side(s)==(1,9) and s.on_board_white==1
    root=len(g['moves'])
    for a in ['C3','A1','F7']: do(a)
    assert (s.reserve_black,s.reserve_white,s.on_board_white,s.is_bonus_move)==(9,8,0,True)
    return dict(game=dict(g,moves=g['moves'][:root]),line=g['moves'][root:])
def full_board():
    rng=random.Random(2026)
    cells=list(range(49))
    while True:
        rng.shuffle(cells)
        board=[0]*49
        for i,a in enumerate(cells):board[a]=1-2*(i%2)
        if all(abs(sum(board[x] for x in w))<5 for w in windows(7)): break
    g=dict(n=7,rb=25,rw=25,moves=list(cells))
    st=replay(g)
    assert st.done and st.term_reason==3 and st.winner==-1
    h=dict(g,rb=26);assert replay(h).winner==0
    return g

def census():
    gs=load(TMP/'recent.json.gz'); t=get_table('turns')
    z=t.query('u==2 and v>=2 and my==0 and opp==0')
    c=Counter()
    for row in z.itertuples():
        s=replay(gs[row.gid],row.i)
        forks=profile(s.board,s.n,s.to_play)[4]
        clear=not fours(s.board,s.n,-s.to_play)
        if not forks: c['no_fork']+=1;c['no_fork_won']+=row.won
        if row.v==2 and clear:
            c['iff']+=1
            if not forks: c['iff_no_fork']+=1
            elif row.firstact in forks: c['iff_found']+=1;c['iff_won']+=row.won
            else: c['iff_missed']+=1;c['missed_wins']+=row.won
    return c
if __name__=='__main__':
    d=dict(two=two(),**lines(),empty=stock_hit(),full=full_board(),census=census())
    print(d['two']['counts'],d['census'])
    save(DATA/'studies.json',d,True)
