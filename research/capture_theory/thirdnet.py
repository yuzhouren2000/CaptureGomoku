"""Blind, equal-quota three-stone positions and a race test on actual training positions."""
from compute import *
from third import init,race,classify
from verifythird import verify
def gen(ncases=32):
    # 9 x 9, 11 placements apiece. The extra quotas separate a single immediate
    # threat from a pure preparatory move. Answers are certified using both engines.
    rng=random.Random(1200243)
    checks=Counter();kept=[]
    for k in range(120000):
        moves=rng.sample(range(81),22)
        bs=sum(1<<b for b in moves[::2]);ws=sum(1<<w for w in moves[1::2])
        if any((v&bs).bit_count()>=4 or (v&ws).bit_count()>=4 for v in masks(9)):continue
        g=dict(n=9,rb=14,rw=14,moves=moves)
        s=replay(g);assert not s.total_captures
        A,B,X,L=init(s)
        if any(len(v)>=2 for v in A.values()):continue
        choices=[]
        for x in L:
            if x not in A and x not in X:continue
            # An action outside both sets neither activates a threat nor creates
            # any new three. It cannot turn an empty fork list into a nonempty one.
            yes,_=race(s,x,A,B,X,L)
            if yes:
                choices.append(x)
                if len(choices)>1:break
        if len(choices)!=1:continue
        x,=choices;name='single' if A.get(x) else 'setup'
        if checks[name]>=ncases:continue
        r=classify(s,x)
        if r['race']!=[x] or r['proven']!=1 or len(r['defend'])!=56+2:continue
        r.update(g,tag=name,move=x,gid=-2000-len(kept),i=22,p=1)
        kept.append(r);checks[name]+=1
        if len(kept)%10==0:print(k,checks,flush=True)
        if len(kept)==2*ncases:break
    assert len(kept)==2*ncases,(k,checks)
    print('accepted',k+1,checks,flush=True)
    save(DATA/'third_composed.json.gz',dict(screened=k+1,positions=kept,audit=verify(kept)))

def make_jobs():
    rs=load(DATA/'third.json.gz')
    cs=load(DATA/'third_composed.json.gz')['positions']
    grouped=defaultdict(list)
    for r in rs+cs:
        name=r.get('tag','double' if r['double'] else 'long' if r['race'] else 'none')
        row={k:r[k] for k in ['gid','n','rb','rw','i','moves','race','proven','p']}
        row['tag']=name
        grouped[r['n'],name].append(row)
    for it in [215,220]:
        for (n,tag),items in sorted(grouped.items()):
            for j in range(0,len(items),5):
                yield dict(tag=tag,n=n,it=it,rows=items[j:j+5],orient=(j//5)%8,
                    sims=([32] if tag=='none' else [8,32,128,512]))
def evaluate(j):
    rs=j['rows'];sts=[replay(r) for r in rs]
    it=j['it'];out=[]
    for r,(p,v,sd,_) in zip(rs,d4(sts,it,batch=5)):
        a=int(p.argmax())
        ans=r['race']
        out.append(dict(gid=r['gid'],i=r['i'],tag=r['tag'],n=r['n'],it=it,proof=r['proven'],
            winner=ans,prior=p[ans].sum(),best=a,raw=v,evals=8,hit=a in ans))
    for k in j['sims']:
        for d,res in zip(out,search(sts,it,k,orient=j['orient'],chunk=5,top=3)):
            d['evals']+=res[2]
            d[str(k)]=dict(score=.5+.5*res[0],move=res[1][0][0],hit=res[1][0][0] in d['winner'],
                           visits=res[1][0][1],depth=res[3])
    return out
def stats(b):
    groups=defaultdict(list)
    for r in b:
        for d in r['out']:groups[d['it'],d['tag']].append(d)
    q={}
    for (it,tag),ds in groups.items():
        d=dict(n=len(ds),prior_hits=sum(z['hit'] for z in ds),avg_mass=np.mean([z['prior'] for z in ds]),
             raw=np.mean([z['raw'] for z in ds]),raw_above=sum(z['raw']>.5 for z in ds))
        for k in ['8','32','128','512']:
            if k not in ds[0]:continue
            d[k]=dict(hits=sum(z[k]['hit'] for z in ds),above=sum(z[k]['score']>.5 for z in ds),
                      avg_score=np.mean([z[k]['score'] for z in ds]))
        print(it,tag,d,flush=True)
        q[f'{it}-{tag}']=d
    save(DATA/'third_net_stats.json',q,True)
if __name__=='__main__':
    for command in sys.argv[1:] or ['gen','run']:
        if command=='gen':gen()
        elif command=='run':stats(runset('third_net',make_jobs(),evaluate))
        else:raise ValueError(command)
