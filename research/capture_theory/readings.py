"""Search selected replay decisions and all immediate denials in the seven-capture study."""
from compute import *
def trees():
    gs=load(TMP/'recent.json.gz')
    examples=[(8157,[113,120,124,126,127,128,129,130,131,139,148,166,204,230,243,244,245]),
              (3781,[34,35,36]),(8009,[69,70,71]),(2295,[107,108,109]),(2300,[125,126,127]),
              (364,[155]),(1193,[123]),(5315,[121]),(6960,[108])]
    for it in [220,215]:
        for gid,indices in examples:
            g=gs[gid]
            for k in range(0,len(indices),4):
                yield dict(gid=gid,indices=indices[k:k+4],g=g,it=it,sims=1024)
        # Focused search for critical decisions. Results kept separate by budget.
        for gid,indices in [(8157,[113,129,244]),(8009,[69]),(3781,[35])]:
            yield dict(gid=gid,indices=indices,g=gs[gid],it=it,sims=4096)
def read(j):
    game=j['g']; it=j['it']; indices=j['indices']
    sts=[replay(game,i) for i in indices]
    priors=d4(sts,it,batch=4)
    results=search(sts,it,j['sims'],orient=0,top=0)
    out=[]
    for s,i,(p,v,sd,w),m in zip(sts,indices,priors,results):
        played=game['moves'][i]
        comp=next(a for a in m[1] if a[0]==played)
        H=capture_points(s) if s.phase==PLACE else set()
        out.append(dict(gid=j['gid'],i=i,player=s.to_play,played=played,prior=p,raw=v,sd=sd,evals=m[2]+8,depth=m[3],
                        value=rate(s,m,s.to_play),black=rate(s,m,1),top=m[1][:6],observed=comp,
                        mass=sum(v for a,v,*_ in m[1] if a in H)/(j['sims']-1)))
    return out
def residuals():
    d=load(DATA/'seven_residues.json.gz')
    for it in (220,215):
        for i in range(0,len(d),4):
            yield dict(it=it,start=i,rows=d[i:i+4],sims=256)
def after(j):
    g=load(DATA/'seven.json')['game']
    it=j['it']; sts=[]
    for row in j['rows']:
        s=replay(g,113)
        for a in row['sequence']:s.step(a)
        assert s.to_play==-1 and side(s)==(2,29)
        sts.append(s)
    priors=d4(sts,it,batch=4)
    results=search(sts,it,j['sims'],orient=0,top=4)
    return [dict(index=j['start']+i,evals=m[2]+8,value=rate(s,m,1),best_reply=m[1][0],depth=m[3],raw=1-v,sd=sd)
          for i,(s,m,(p,v,sd,w)) in enumerate(zip(sts,results,priors))]
if __name__=='__main__':
    for k in sys.argv[1:] or ['residuals','readings']:
        if k=='residuals': runset(k,residuals(),after)
        elif k=='readings': runset(k,trees(),read)
        else: raise ValueError(k)
