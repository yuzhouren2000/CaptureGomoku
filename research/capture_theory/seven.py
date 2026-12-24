"""An exhaustive turn analysis of r08157, Black action 114. No neural pruning."""
from base import *
from ledger import profile
from certify import witness
from collections import defaultdict
import _sweep

def supports(cards,offset=0,occupied=0,chosen=()):
    yield chosen
    for k in range(offset,len(cards)):
        if not cards[k]&occupied:
            yield from supports(cards,k+1,occupied|cards[k],chosen+(cards[k],))

def guarantee(s):
    """No one has an immediate completion. White has two placements. The best
    pack after Black's worst quiet reply equals the second-highest distinct-gap depth."""
    assert s.to_play==-1 and side(s)==(2,29)
    assert not capture_points(s) and not holes(fours(s.board,s.n,1))
    forks=profile(s.board,s.n,-1)[4]
    out={}
    for v in sorted(forks):
        t=advance(s,v)
        F=fours(t.board,s.n,-1)
        assert not capture_points(t)
        depths={}
        for _,h,ok,j in F:
            if ok: depths[h]=max(depths.get(h,0),len(pack(F,first=j)))
        assert len(depths)>=2
        out[v]=dict(worst=sorted(depths.values())[-2],gaps=depths)
    return out

def enumerate_turn(g):
    s=replay(g,113)
    assert s.to_play==1 and side(s)==(2,2) and s.n==15
    F=fours(s.board,15,1); G=fours(s.board,15,-1)
    B=bitset(s.board,1); W=bitset(s.board,-1)
    white=list(bits(W))
    comp=lambda u:sum(1<<white.index(x) for x in bits(u))
    cards=sorted(set(u for u,*_ in F))
    open_cards={u for u,h,o,j in F if o}
    info=defaultdict(Counter); residues=[]
    for U in supports(cards):
        k=len(U)
        if U and not open_cards.intersection(U): continue
        # If a selected quartet had no free gap, at least one of its occupied
        # endpoints must be among the k deletions. One deletion may serve several.
        z=B^sum(U)
        req=[comp(sum(1<<h for a,h,o,j in F if u==a)) for u in U if u not in open_cards]
        threats=[(comp(u),h) for u,h,o,j in G if not z>>h&1]
        n,good=_sweep.sweep(len(white),k,threats,req)
        info[k]['packs']+=1
        info[k]['compatible']+=n
        info[k]['at_most_one']+=len(good)
        info[k]['zero_before_bonus']+=sum(h==-1 for d,h in good)
        if k==7: assert n==math.comb(35,7) and not req
        for d,h in good:
            assert h>=0 and k==7 and not req
            removed=[white[i] for i in bits(d)]
            t=s.clone();moves=[]
            def act(a):
                moves.append(a)
                t.step(a)
            for u,delete in zip(U,removed):
                a,j=next((y,j) for x,y,op,j in F if op and x==u)
                act(a)
                if t.phase==CHOOSE:
                    pick,=[c for c in t.legal_actions() if axis_line(c,a,15)==windows(15)[j]]
                    act(pick)
                assert t.phase==REMOVE
                act(delete)
            assert t.to_play==1 and t.is_bonus_move and not capture_points(t)
            assert holes(fours(t.board,15,-1))=={h}
            assert bitset(t.board,1)==z
            act(h)
            forced=guarantee(t)
            residues.append(dict(black=sorted(bits(z)),removed=removed,bonus=h,sequence=moves,
                  forks={a:m['worst'] for a,m in forced.items()},depth=max(m['worst'] for m in forced.values())))
    actual=replay(g,129)
    seen=set(); match=[]
    for j,r in enumerate(residues):
        t=s.clone()
        for a in r['sequence']: t.step(a)
        assert tuple(t.board) not in seen
        seen.add(tuple(t.board))
        if t.board==actual.board:
            assert r['bonus']==actual.last_place_idx
            match.append(j)
    ix,=match
    assert sum(z['compatible'] for z in info.values())==152601737
    assert len(residues)==135 and min(len(r['forks']) for r in residues)==11
    save(DATA/'seven_residues.json.gz',residues)
    return dict(entries=dict(info),total=sum(z['compatible'] for z in info.values()),
                different=len(seen),actual_index=ix,fork_counts=Counter(len(r['forks']) for r in residues),
                guaranteed=Counter(r['depth'] for r in residues))
def all_replies(g):
    st=replay(g,129)
    results=guarantee(st)
    a=g['moves'][129]
    t=advance(st,a)
    assert coord(a,15)=='B10' and results[a]['worst']==3
    checks=[]
    for b in t.legal_actions():
        u=advance(t,b)
        line,count=witness(u)
        assert count==3
        for act in line: u.step(act)
        assert u.is_bonus_move and u.to_play==-1
        checks.append(dict(reply=b,line=line))
    assert len(checks)==188
    save(DATA/'b10.json.gz',checks)
    return dict(forks=results,replies=len(checks),point=a)
def main():
    gs=load(TMP/'recent.json.gz')
    g=gs[8157]
    assert g['iteration']==220 and g['winner']==-1
    d=enumerate_turn(g);d['rejoin']=all_replies(g)
    d['game']=g;d['available8']=[]
    for gid,i in [(8009,69),(8174,100)]:
        g=gs[gid]
        seq,m=witness(replay(g,i))
        assert m==8
        d['available8'].append(dict(game=g,i=i,line=seq))
    print({z:v for z,v in d.items() if z not in ('game','available8','rejoin')})
    print('B10',d['rejoin']['replies'])
    save(DATA/'seven.json',d,True)
if __name__=='__main__':main()
