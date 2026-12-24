"""Large, fresh searches on selected cases. These runs score moves, not game-theoretic truth."""
from compute import *

def jobs():
    gs=load(TMP/'recent.json.gz')
    for sims in [2048,16384,65536]:
        for it in [215,220]:
            for n,list1 in [(15,[(8157,113),(8157,129),(5731,197)]),
                            (15,[(8158,153),(8158,155)]),
                            (11,[(6331,69),(2674,78)])]:
                rows=[]
                for gid,i in list1:
                    g=gs[gid];assert g['n']==n
                    rows.append(dict(gid=gid,i=i,n=n,moves=g['moves'][:i],rb=g['rb'],rw=g['rw']))
                yield dict(n=n,sims=sims,it=it,orient=0,rows=rows)
def run(job):
    rows=job['rows'];sts=[replay(r) for r in rows]
    k=job['sims'];it=job['it']
    v=search(sts,it,k,orient=job['orient'],top=0,chunk=3)
    results=[]
    for row,s,item in zip(rows,sts,v):
        desc=[];q=s.clone()
        for a in item[1][0][-1]:
            desc.append(('B' if q.to_play==1 else 'W')+label(q,a))
            q.step(a)
        z=dict(gid=row['gid'],i=row['i'],sims=k,it=it,p=s.to_play,rate=rate(s,item,s.to_play),
              move=item[1][0][0],name=label(s,item[1][0][0]),visits=item[1][0][1],pv=desc,ranking=item[1],
              evals=item[2],depth=item[3])
        results.append(z)
        print(it,k,z['gid'],s.ply,z['name'],z['visits'],round(z['rate'],4),z['depth'],flush=True)
    return results
if __name__=='__main__':
    runset('longlook',jobs(),run)
