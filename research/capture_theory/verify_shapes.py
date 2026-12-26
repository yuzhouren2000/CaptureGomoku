"""Check local development lemmas without evaluating a network.

Local tests enumerate every relevant boundary and vacancy pattern. Full-board
tests replay legal ordinary moves and use the C++ rules to check new capture
points, including a concrete capture or a concrete block for each candidate.
"""
from itertools import combinations
from base import *
from patterns import get_table
from twoturns import graph


def local(n):
    spans=[set(range(i,i+5)) for i in range(n-4)]
    counts=Counter()
    for a,b,c in combinations(range(n),3):
        trio={a,b,c}
        # Surrounding occupied cells cannot participate in a clean
        # three-plus-two window, regardless of their colour.
        windows=[w for w in spans if trio<=w]
        if not windows:continue
        rest=sorted(set.union(*windows)-trio)
        for mask in range(1<<len(rest)):
            free={x for i,x in enumerate(rest) if mask>>i&1}
            usable=[w for w in windows if w-trio<=free]
            succeeds=True
            for block in free|{-1}:  # -1 represents playing elsewhere
                counts['responses']+=1
                if not any(trio|{x,y} in spans for x,y in combinations(free-{block},2)):
                    succeeds=False
            predicted=(a+1==b and b+1==c and {a-2,a-1,c+1,c+2}<=free)
            assert succeeds==predicted,(n,trio,free)
            counts['patterns']+=1
            counts['robust']+=int(succeeds)
            counts['active']+=bool(usable)
    return dict(counts)


def approaches(board,p):
    # Return the necessary vacancies for each new ..XXX.. formation.
    routes=[]
    for y in range(15):
        for x in range(15):
            for dy,dx in AXES:
                if not (0<=y+6*dy<15 and 0<=x+6*dx<15):continue
                w=[(y+j*dy)*15+x+j*dx for j in range(7)]
                if [board[a] for a in w[2:5]].count(p)!=2:continue
                free={a for a in w if board[a]==0}
                if len(free)==5:routes.append(free)
    return routes


def check_approaches(t,p):
    # Independent check: try each completion next to an existing stone
    # and scan outwards rather than building a list of seven-cell routes.
    b=t.board
    stones=[a for a,v in enumerate(b) if v==p]
    for a in stones:
        y,x=divmod(a,15)
        for dy,dx in AXES:
            for j in (1,2):
                if not (0<=y+j*dy<15 and 0<=x+j*dx<15):continue
                stride=15*dy+dx
                if b[a+stride*j]!=p:continue
                for start in ((0,-1) if j==1 else (0,)):
                    if not all(0<=y+h*dy<15 and 0<=x+h*dx<15 for h in (start-2,start+4)):continue
                    if any(b[a+stride*h] for h in range(start-2,start+5) if h not in (0,j)):continue
                    step=3*start+3-j
                    u=advance(t,a+stride*step)
                    assert u.to_play==-p and u.phase==PLACE and not u.done
                    assert [u.board[a+stride*h] for h in range(start-2,start+5)]==[0,0,p,p,p,0,0]
                    return True
    return False


def engine():
    games=load(TMP/'recent.json.gz')
    ids=get_table('games').query('n==15 and rb==rw').gid
    turns=get_table('turns')
    select=turns.query('gid in @ids and cap==0 and theirs==0 and my==0 and opp==0 and u>=10 and v>=10')
    positions=[]
    for lo,hi in [(5,12),(13,20),(21,30),(31,46)]:
        eligible=select.query('@lo<=turn<=@hi').sample(frac=1,random_state=908+lo)
        positions.extend(list(eligible.drop_duplicates('gid').head(64).itertuples()))
    totals=Counter()
    for row in positions:
        s=replay(games[row.gid],row.i)
        p=s.to_play
        g=graph(s,p)
        enemy=graph(s,-p)
        routes=approaches(s.board,-p)
        stops=set.intersection(*routes) if routes else set(s.legal_actions())
        totals['possible']+=int(bool(routes))
        totals['guaranteed']+=int(not stops)
        root=cppgame(s)
        totals['positions']+=1
        for a in root.legal_actions():
            t=advance(root,a)
            assert t.to_play==-p and not t.done
            assert check_approaches(t,-p)==(a not in stops)
            planes=t.encode_features()[0]
            points=set(map(int,np.flatnonzero(planes[6])))
            assert not planes[5].any() and points==g.get(a,set())
            # For the other colour a normal move deletes precisely the edges
            # incident to the occupied vertex. Check all remaining edges.
            reduced={b:ns-{a} for b,ns in enemy.items() if b!=a and ns-{a}}
            assert reduced==graph(t,-p)
            totals['moves']+=1
            if len(points)<=1:
                b=next(iter(points)) if points else t.legal_actions()[0]
                u=advance(t,b)
                assert not u.done and u.to_play==p and not u.encode_features()[0][5].any()
                totals['blocks']+=1
            else:
                totals['double']+=1
                for b in t.legal_actions():
                    u=advance(t,b)
                    assert not u.done and u.to_play==p
                    c=next(x for x in points if x!=b)
                    u.step(c)
                    assert u.phase in (CHOOSE,REMOVE)
                    totals['replies']+=1
    assert totals['moves']==totals['blocks']+totals['double']
    return dict(totals)


if __name__=='__main__':
    assert __debug__
    result={'lines':{n:local(n) for n in range(5,16)},'engine':engine()}
    print(result)
    save(DATA/'verified_shapes.json',result,True)
