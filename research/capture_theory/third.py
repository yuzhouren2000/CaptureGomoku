"""Three stones each, neither can collect.
An exact first-collection race plus sufficient (not necessary) win/loss proofs.
"""
from base import *
from patterns import get_table
from twoturns import graph,quiet_options
from finish import denials
import time
import itertools
import pandas as pd

def init(s):
    assert s.phase==PLACE and not s.is_bonus_move and side(s)==(3,3)
    assert s.total_stones(1)+s.total_stones(-1)<s.n*s.n
    assert not capture_points(s) and not holes(fours(s.board,s.n,-s.to_play))
    A,B=graph(s,s.to_play),graph(s,-s.to_play)
    X=bitset(s.board,s.to_play);Y=bitset(s.board,-s.to_play)
    extra=defaultdict(list)
    for w in masks(s.n):
        if w&Y or (X&w).bit_count()!=2:continue
        t=tuple(bits(w&~X))
        for k,x in enumerate(t):extra[x].append((t[(k+1)%3],t[(k+2)%3]))
    return A,B,extra,s.legal_actions()

def extend(A,extra,x):
    edges={i:links-{x} for i,links in A.items() if i!=x}
    for a,b in extra.get(x,()):
        edges.setdefault(a,set()).add(b);edges.setdefault(b,set()).add(a)
    return edges

def candidates(edges,enemy,x,y):
    # After two quiet actions. A's penultimate stone has to block B's immediate
    # holes, if any, as well as give A at least two different winning gaps.
    threat=enemy.get(y,set())-{x}
    if len(threat)>1:return []
    pool=threat or edges.keys()
    return sorted(z for z in pool if z!=y and len(edges.get(z,set())-{y})>=2)

def defence(s,x,y,edges,enemy,legal):
    # A has two left, B has two left. Can B force A to use up the last one?
    # The only tricky cases for B are when A's z threatens two or more points,
    # or a forced block would itself score. In those cases, use the full solver.
    threat=enemy.get(y,set())-{x}
    assert len(legal)-len(threat)>=4
    special=[]
    for z,H in edges.items():
        if z==y: continue
        h=H-{y}
        if len(h)>1 or h&threat:special.append(z)
    if not special:return dict(y=y)
    if not threat:return
    t=advance(advance(s,x),y)
    lines={}
    for z in special:
        if threat=={z}:return
        # B can be forced to score in a shared gap. Never treat this as an ordinary block.
        u=advance(t,z)
        assert side(u)==(2,1) and u.to_play==-s.to_play
        d=denials(u)
        if not d:return
        lines[z]=d[min(d)]
    return dict(y=y,special=lines)

def race(s,x,A,B,extra,legal):
    H=A.get(x,set())
    if len(H)>1:return True,None
    edges=extend(A,extra,x)
    ys=sorted(H) if H else sorted((y for y in legal if y!=x),key=lambda y: (bool(B.get(y)), -len(edges.get(y,()))))
    # Prefer a short refutation that uses only non-collecting replies.
    failed=False;hard=0
    for y in ys:
        if candidates(edges,B,x,y):continue
        failed=True
        if B.get(y) and hard>=3:continue
        if B.get(y):hard+=1
        proof=defence(s,x,y,edges,B,legal)
        if proof:return False,proof
        if hard>=3 and not H:break
    return not failed,None

def opening_lines(t,needed):
    # t is defender's turn. The defender's reply y is always non-scoring.
    # For a given open point h, A scores on it and removes y. The resulting
    # board is independent of y, so one witness covers every y except h.
    p=-t.to_play;F=fours(t.board,t.n,p);H=holes(F)
    assert not capture_points(t) and H
    y=next(a for a in t.legal_actions() if a not in H)
    r=advance(t,y)
    solutions={}
    for old,h,ok,j in F:
        if not ok or h in solutions:continue
        u=advance(r,h);moves=[h]
        if u.phase==CHOOSE:
            a,=[z for z in u.legal_actions() if axis_line(z,h,t.n)==windows(t.n)[j]]
            moves.append(a);u.step(a)
        assert u.phase==REMOVE
        u.step(y)
        assert not u.done and u.to_play==p
        if side(u)[1]==1:
            d=denials(u)
            if not d:continue
            end=d[min(d)]
        else:
            assert side(u)[1]==2
            cert=quiet_options(u)[-1]
            if not cert:continue
            end=[min(cert)]
        # Store an explicit placeholder for the last stone of the defender.
        solutions[h]=moves+[-1]+end
        if len(solutions)>=needed:return solutions

def attack(s,x,A,B,extra,legal):
    t=advance(s,x);H=A.get(x,set())
    proof={}
    if H:
        sol=opening_lines(t,min(len(H),2))
        if sol is None:return
        proof['quick']=sol
        if len(H)>1:return proof
    e=extend(A,extra,x)
    ys=sorted(H) if H else [a for a in legal if a!=x]
    lines={}
    for y in ys:
        u=advance(t,y)
        assert not capture_points(u)
        ok=False
        for z in candidates(e,B,x,y):
            v=advance(u,z)
            sol=opening_lines(v,2)
            if not sol:continue
            lines[y]=dict(z=z,finish=sol)
            ok=True;break
        if not ok:return
    proof['late']=lines
    return proof

def classify(s,move):
    A,B,extra,legal=init(s)
    objective=[];stops={};unknown=[];wins={}
    double=[x for x in legal if len(A.get(x,()))>1]
    for x in legal:
        yes,no=race(s,x,A,B,extra,legal)
        if yes:objective.append(x)
        elif no:stops[x]=no
        else:unknown.append(x)
    # Try the recorded move first. One supported win is sufficient to label the root.
    for x in sorted(objective,key=lambda a:(a!=move,a not in double,not A.get(a),a)):
        proof=attack(s,x,A,B,extra,legal)
        if proof:
            wins[x]=proof
            break
    assert set(stops).isdisjoint(wins)
    classification=1 if wins else -1 if len(stops)==len(legal) else 0
    return dict(double=double,race=objective,defend=stops,unknown=unknown,wins=wins,proven=classification)

def run(limit=None):
    gs=load(TMP/'recent.json.gz')
    t=get_table('turns').query('u==3 and v==3 and my==0 and opp==0')
    out=[];counts=Counter();ts=time.perf_counter()
    for j,row in enumerate(t.itertuples()):
        if limit and j>=limit:break
        g=gs[row.gid]
        s=replay(g,row.i)
        r=classify(s,row.firstact)
        r.update(gid=row.gid,i=row.i,it=g['iteration'],n=g['n'],p=row.p,won=row.won,
                 move=row.firstact,rb=g['rb'],rw=g['rw'],moves=g['moves'][:row.i])
        out.append(r)
        counts['total']+=1
        counts['can_start']+=bool(r['race'])
        counts['has_double']+=bool(r['double'])
        counts['played_start']+=row.firstact in r['race']
        counts['no_start_won']+=not r['race'] and row.won
        counts['start_won']+=bool(r['race']) and row.won
        counts['loss_proved']+=r['proven']==-1
        counts['loss_won']+=r['proven']==-1 and row.won
        counts['win_proved']+=r['proven']==1
        counts['win_lost']+=r['proven']==1 and not row.won
        counts['open']+=r['proven']==0
        if j%40==0:print(j,round(time.perf_counter()-ts,1),dict(counts),flush=True)
    print(counts,round(time.perf_counter()-ts,1),flush=True)
    if not limit:
        save(DATA/'third.json.gz',out)
        save(DATA/'third_stats.json',counts,True)
if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else None)
