"""Nine by nine, a real game with exactly two winning defensive placements."""
from base import *
from twoturns import quiet_options,verify_quiet,graph
from finish import denials
def check():
    g=load(TMP/'recent.json.gz')[1289]
    s=replay(g,83)
    assert s.to_play==WHITE and side(s)==(3,2) and not graph(s,WHITE)
    assert not capture_points(s) and not holes(fours(s.board,s.n,BLACK))
    G,fork,clear,ans=quiet_options(s)
    assert ans==fork=={idx('B6',9),idx('F2',9)}
    checks=Counter();defence={};refuted={};proofs=[]
    for x in s.legal_actions():
        t=advance(s,x)
        assert side(t)==(2,2) and not capture_points(t) and not holes(fours(t.board,9,WHITE))
        if x in ans:
            defence[x]=verify_quiet(s,x)
            checks.update(defence[x])
        else:
            replies=graph(t,BLACK)
            move=next(a for a in sorted(replies) if len(replies[a])>=2)
            refuted[x]=move
            u=advance(t,move)
            for y in u.legal_actions():
                v=advance(u,y)
                options=denials(v)
                assert options
                line=options[min(options)]
                proofs.append([x,move,y]+line)
                checks['punishments']+=1
    assert len(refuted)==66 and len(defence)==2
    save(DATA/'defence.json.gz',dict(game=g,i=83,edges={a:sorted(h) for a,h in G.items()},proof=defence,
             refuted=refuted,proofs=proofs,counts=checks))
    print(checks)
if __name__=='__main__':check()
