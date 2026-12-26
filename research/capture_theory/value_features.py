"""Pre-move measurements. Use only the board and reserves at a normal turn."""
from base import *
from ledger import best_unions
import pandas as pd
import _triplepack


def independent(triples):
    """Exact disjoint triple packing. Branch on the busiest stone, skip or take."""
    @functools.lru_cache(None)
    def solve(edges):
        if len(edges)<2:return len(edges)
        active=0
        deg=Counter()
        for e in edges:
            active|=e
            deg.update(bits(e))
        limit=active.bit_count()//3
        if limit<2:return limit
        peak=max(deg,key=deg.get)
        mask=1<<peak
        best=0
        for e in edges:
            if not mask&e:continue
            best=max(best,1+solve(tuple(t for t in edges if not t&e)))
            if best==limit:return best
        if (active&~mask).bit_count()//3>best:
            best=max(best,solve(tuple(t for t in edges if not t&mask)))
        return best
    answer=solve(tuple(sorted(triples)))
    solve.cache_clear()
    return answer


@functools.lru_cache(None)
def seven(n):
    return [(sum(1<<(i+j*d) for j in (2,3,4)),sum(1<<(i+j*d) for j in (0,1,5,6)))
            for i in range(n*n) for dy,dx in AXES for d in [dy*n+dx]
            if 0<=i//n+dy*6<n and 0<=i%n+dx*6<n]


def describe(s,p,return_points=False):
    n=s.n
    X=bitset(s.board,p)
    Y=bitset(s.board,-p)
    F=fours(s.board,n,p)
    q,unions=best_unions(F)
    must=X
    for u in unions:must&=u
    H=holes(F)
    m=len(pack(F)) if H else 0
    m=min(m,s.total_stones(-p))
    cut=defaultdict(set)
    clean=set()
    for u,a,available,_ in F:
        if available:
            clean.add(u)
            cut[a]=cut.get(a,u)&u
    weak=max((sum(bool(mk>>a&1) for mk in cut.values()) for a in bits(X)),default=0)
    triples=set()
    G=defaultdict(set)
    growth=set()
    ready=set()
    ordinary2=0
    axes=defaultdict(set)
    for j,w in enumerate(masks(n)):
        my=w&X
        z=my.bit_count()
        if z==4:triples.update(my^(1<<a) for a in bits(my))
        if z==3:triples.add(my)
        if z<2 or z>=4 or w&Y:continue
        vacancy=w^my
        if z==2:
            ordinary2+=1
            line=windows(n)[j]
            for a in bits(vacancy):axes[a].add(line[1]-line[0])
        else:
            a,b=bits(vacancy)
            G[a].add(b)
            G[b].add(a)
    for w in masks(n):
        my=w&X
        if my.bit_count()!=3:continue
        if any(not u&my for u in unions):
            growth.update(bits(w&~(X|Y)))
            if not w&Y:ready.update(bits(w^my))
    growth-=H
    ready-=H
    if return_points:return growth,ready
    double=sum(len(v-H)>=2 for a,v in G.items() if a not in H)
    sturdy=0
    build=set()
    for center,flank in seven(n):
        if flank&(X|Y) or center&Y:continue
        r=(X&center).bit_count()
        if r==3:sturdy+=1
        if r==2:build.add((center^ (X&center)).bit_length()-1)
    labels={a:1<<j for j,a in enumerate(bits(X))}
    assert len(labels)<=63
    T=_triplepack.solve([sum(labels[a] for a in bits(t)) for t in triples])
    if len(triples)<=14:assert T==independent(triples)
    assert q<=T<=X.bit_count()//3
    return dict(R=s._get_reserve(p),Q=q,M=m,H=len(H),T=T,
                exposed=must.bit_count(),vulnerable=weak,unblocked=len(clean),
                fork=double,growth=len(growth),ready=len(ready),two=ordinary2,
                cross=sum(len(v)>1 for v in axes.values()),robust=sturdy,
                prepare=len(build-H),pairs=sum(map(len,G.values()))//2)


def measure(s):
    assert s.to_play==1 and not s.is_bonus_move and s.phase==PLACE and not s.done
    record={}
    for p,tag in [(1,'b'),(-1,'w')]:
        record.update({tag+name:v for name,v in describe(s,p).items()})
    return record


def main():
    games=load(TMP/'recent.json.gz')
    df=pd.read_csv(DATA/'balance.csv.gz')
    cache={}
    rows=[]
    for row in df[df.mark!='end'].itertuples():
        key=(row.gid,row.i)
        if key not in cache:
            s=replay(games[row.gid],row.i)
            cache[key]=measure(s)
        v=cache[key]
        assert all(getattr(row,c)==v[c] for c in ['bQ','wQ','bR','wR'])
        rows.append(dict(gid=row.gid,mark=row.mark,**v))
        if len(rows)%5000==0:print(len(rows),flush=True)
    pd.DataFrame(rows).to_csv(DATA/'value_features.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print('positions',len(cache))


if __name__=='__main__':main()
