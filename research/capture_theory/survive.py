"""What can White build after ANY legal Black turn in game 7943?"""
from base import *
from ledger import profile


@functools.lru_cache(None)
def free_pairs(white,black):
    # Removing white stones can never create a white four here.
    assert all((w&white).bit_count()<4 for w in masks(15))
    return {(w^v) for w in masks(15) if not w&black and (v:=w&white).bit_count()==3}


@functools.lru_cache(None)
def stats(white,black,move):
    pairs=free_pairs(white,black)
    degree=Counter(a for e in pairs if not (1<<move)&e for a in bits(e))
    return len(degree),tuple(sorted(a for a,d in degree.items() if d>=2))


def run():
    g=load(TMP/'recent.json.gz')[7943]
    start=replay(g,32)
    assert start.to_play==BLACK and start.total_captures==0 and start.n==15
    assert profile(start.board,15,WHITE)[0]['Q']==0
    out=[dict(turns=0,ready=None,forks=None) for _ in range(4)]
    original=bitset(start.board,WHITE)
    required={idx(c,15) for c in ('I7','G8')}
    def visit(s,path):
        assert s.to_play==BLACK and not s.done
        if s.phase==PLACE:
            white=bitset(s.board,WHITE)
            black=bitset(s.board,BLACK)
            if s.total_captures==3:assert required<=set(bits(original^white))
        for a in s.legal_actions():
            v=advance(s,a)
            if v.to_play==BLACK:
                visit(v,path+[a])
                continue
            assert s.phase==PLACE and not v.done and v.phase==PLACE
            record=out[v.total_captures]
            record['turns']+=1
            ready,forks=stats(white,black,a)
            if v.total_captures==3:
                # The four remaining black stones have no collinear triple.
                assert black==sum(1<<idx(c,15) for c in ('I6','G9','H9','G10'))
                assert len(forks)>=2 and not holes(fours(v.board,15,BLACK))
                t=advance(v,forks[0])
                starts=holes(fours(t.board,15,WHITE))
                assert len(starts)>=2 and t.to_play==BLACK and not t.done
                # Check the forced capture on the original engine against every reply.
                t=cppgame(t)
                for b in t.legal_actions():
                    u=advance(t,b)
                    assert u.to_play==WHITE and not u.done
                    u.step(next(x for x in starts if x!=b))
                    if u.phase==CHOOSE:u.step(u.legal_actions()[0])
                    assert u.phase==REMOVE and u.total_captures==4
                    record['replies']=record.get('replies',0)+1
            for field,count in zip(('ready','forks'),(ready,len(forks))):
                if record[field] is None or count<record[field]['min']:
                    d=profile(v.board,15,WHITE)
                    chosen=d[3 if field=='ready' else 4]
                    assert count==len(chosen)
                    u=start.clone()
                    actions=[]
                    for x in path+[a]:
                        actions.append(label(u,x))
                        u.step(x)
                    record[field]=dict(min=count,actions=actions,points=[coord(x,15) for x in sorted(chosen)])
    visit(start,[])
    print(out)
    save(DATA/'survive.json',out,True)


if __name__=='__main__':run()
