"""Exhaustive check independent from the disjoint support set cover algorithm."""
from base import *
import _checkturn
import time
def main():
    rows=load(DATA/'finish.json.gz')
    games=load(TMP/'recent.json.gz')
    rng=random.Random(263300)
    by={}
    ts=time.perf_counter()
    for k,limit in [(0,10000),(1,10000),(2,512),(3,32)]:
        z=[r for r in rows if r['potential']==k]
        if len(z)>limit:
            important=[r for r in z if r['possible'] and k not in r['possible']]
            rng.shuffle(important)
            keep=important[:limit//2]
            z=keep+rng.sample([r for r in z if r not in keep],limit-len(keep))
        count=Counter()
        for j,r in enumerate(z):
            s=replay(games[r['gid']],r['i'])
            allk,edges,leaves=_checkturn.brute(cppgame(s))
            assert sorted(allk)==r['possible'],(r,allk)
            count['roots']+=1
            count['edges']+=edges
            count['leaves']+=leaves
            count['nonmax']+=int(bool(allk) and k not in allk)
            if k==3 or j%1000==0:print(k,j,round(time.perf_counter()-ts,2),count,flush=True)
        by[k]=count
        print(k,by[k],flush=True)
    total=sum(by.values(),Counter())
    save(DATA/'check_finish.json',dict(checks=by,total=total,failed=0),True)
    print(total)
if __name__=='__main__':main()
