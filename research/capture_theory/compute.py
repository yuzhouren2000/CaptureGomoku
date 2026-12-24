"""Predefined experiments. Run with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1."""
from network import *
import multiprocessing as mp, time, os

SIZES=[(7,15),(9,20),(11,25),(13,32),(15,30),(15,40)]
ITS=[215,220]
def jobs_open():
    for n,r in SIZES:
        for it in ITS:
            for parity in [-1,1]:
                # Fixed baseline, change exactly one player's reserve.
                cfg=[(r + (i if parity>0 else 0),r + (i if parity<0 else 0)) for i in range(1,6)]
                if parity<0: cfg.insert(0,(r,r))
                yield dict(kind='open',n=n,it=it,sims=512,cfg=cfg)
            # All inequivalent first moves on the triangular fundamental domain.
            moves=[x*n+y for x in range(n//2+1) for y in range(x+1)]
            for k in range(0,len(moves),5):
                yield dict(kind='first',n=n,r=r,it=it,sims=512,actions=moves[k:k+5])
def jobs_confirm():
    for n,r in SIZES:
        for it in ITS:
            for orient in [0,3,6]:
                axes=[0,1,2,3,4,n//2]
                moves=sorted({k*(n+1) for k in axes if k<=n//2})
                yield dict(kind='first',n=n,r=r,it=it,sims=2048,actions=moves,orient=orient)
def single(j):
    n=j['n']; it=j['it']; k=j['kind']
    if k=='open':
        states=[State(n,rb,rw) for rb,rw in j['cfg']]
    elif k=='first':
        states=[advance(State(n,j['r'],j['r']),a) for a in j['actions']]
    else: raise ValueError(k)
    result=[]
    d=d4(states,it)
    m=search(states,it,j['sims'],orient=j.get('orient',0),chunk=6,top=5)
    for i,(s,(p,w,sd,ws),res) in enumerate(zip(states,d,m)):
        z=dict(b=s.init_reserve_black,w=s.init_reserve_white,p0=(w if s.to_play>0 else 1-w),
               sd=sd,score=rate(s,res),top=res[1],evals=res[2],depth=res[3])
        if k=='open': z['prior']=p[:n*n]
        else: z['move']=j['actions'][i]
        result.append(z)
    return result

def do_job(spec):
    ident,j,path,fn=spec
    f=path/(ident+'.json')
    if f.exists(): return 0
    out=fn(j)
    tmp=path/(ident+'.tmp')
    save(tmp, dict(job=j,out=out))
    tmp.replace(f)
    return sum(r.get('evals',0) for r in out)

def runset(title,jobs,fn,workers=None,store=True):
    torch.set_num_threads(1)
    for it in ITS: getnet(it)
    if workers is None: workers=int(os.environ.get('CG_WORKERS','8'))
    path=TMP/title
    path.mkdir(exist_ok=True)
    js=list(jobs)
    def spec(j):
        id=hashlib.sha256(json.dumps(j,sort_keys=True,default=obj).encode()).hexdigest()[:24]
        return id,j,path,fn
    specs=[spec(j) for j in js]
    assert len(set(i for i,_,_,_ in specs))==len(specs)
    print('start',title,len(js),'jobs with',workers,'workers',flush=True)
    ts=time.perf_counter(); nn=0; li=0
    with mp.get_context('fork').Pool(workers) as pool:
        for i,k in enumerate(pool.imap_unordered(do_job,specs,chunksize=1),1):
            nn+=k
            t=time.perf_counter()-ts
            if t-li>30 or i==len(js) or i==workers:
                print(f'{i}/{len(js)} | NN {nn} | {t:.1f}s | {nn/t:.1f}/s',flush=True)
                li=t
    results=[load(path/(i+'.json')) for i,_,_,_ in specs]
    if store: save(DATA/(title+'.json.gz'),results)
    return results

if __name__=='__main__':
    for mode in sys.argv[1:] or ['open']:
        runset(mode,{'open':jobs_open,'confirm':jobs_confirm}[mode](),single)
