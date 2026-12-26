"""Find two legal quiet positions with identical reserves and quartet counts,
one stone relocated, and opposite forced winners. No network is used."""
from base import *
from itertools import combinations

N=7
L=tuple(frozenset(w) for w in windows(N))
S=set(range(N*N))


def certificate(A,D,t):
    """Attacker A moves first. No live five-cell window for A may lack
    a disjoint answering pair. D may also reserve untouched singletons."""
    free=S-A-D
    threats=[w&free for w in L if not w&D]
    if any(len(v)<2 for v in threats):return
    defensive=[w&free for w in L if not w&A]
    calls=0
    def find(left,unused,chosen):
        nonlocal calls
        calls+=1
        if calls>300:return
        if not left:
            unpaired=[w&unused for w in defensive if not any(q<=w for q in chosen)]
            if any(not w for w in unpaired):return
            forbid=set()
            while unpaired:
                a=max(sorted(unused),key=lambda x:sum(x in w for w in unpaired))
                forbid.add(a)
                unpaired=[w for w in unpaired if a not in w]
            if len(chosen)+len(unused-forbid)//2>=t:
                return dict(pairs=[sorted(q) for q in chosen],avoid=sorted(forbid))
            return
        w=min(left,key=lambda w:len(w&unused))
        opts=[set(z) for z in combinations(sorted(w&unused),2)]
        opts.sort(key=lambda q:-sum(q<=u for u in left))
        for q in opts:
            z=find([v for v in left if not q<=v],unused-q,chosen+[q])
            if z:return z
    return find(threats,free,[])


def quiet(B,W):
    counts=[]
    for army,other in [(B,W),(W,B)]:
        cards=[]
        for j,w in enumerate(L):
            hit=w&army
            if len(hit)==5:return
            if len(hit)<4:continue
            if not w&other:return
            cards.append((sum(1<<a for a in hit),0,False,j))
        counts.append(len(pack(cards,True)))
    return tuple(counts)


def attack(B,W,t):
    """Occupy a common endpoint and secure two interchangeable capture starts.
    Remove the defender's last move, so the resulting board is independent of it."""
    builder=defaultdict(list)
    for w in L:
        if w&W or len(w&B)!=3:continue
        for a in w-B:
            b,=w-B-{a}
            builder[a].append((b,w))
    for x in sorted(builder):
        opts=builder[x]
        if len({b for b,w in opts})<2:continue
        choices={}
        for b,w in opts:
            if b in choices:continue
            keep=(B|{x})-w
            for z in sorted(S-W-keep):
                if any(v<=keep|{z} for v in L):continue
                cert=certificate(W,keep|{z},t-1)
                if cert:
                    choices[b]=dict(hole=b,line=sorted(w),last=z,**cert)
                    break
            if len(choices)==2:
                return dict(first=x,options=list(choices.values()))


def search():
    rng=random.Random(325712)
    for sample in range(50000):
        selected=rng.sample(range(49),22)
        B,W=set(selected[:11]),set(selected[11:])
        tags=quiet(B,W)
        if not tags or tags[0]<=tags[1]:continue
        proof=certificate(B,W,6)
        if not proof:continue
        for a in sorted(B):
            for b in sorted(S-B-W):
                alt=B-{a}|{b}
                if quiet(alt,W)!=tags:continue
                win=attack(alt,W,6)
                if win:
                    return dict(n=7,bank=17,black=sorted(B),white=sorted(W),shift=[a,b],
                                q=tags,loss=proof,win=win,sample=sample)


if __name__=='__main__':
    result=search()
    assert result
    save(DATA/'balance_pair.json',result,True)
    print(result)
