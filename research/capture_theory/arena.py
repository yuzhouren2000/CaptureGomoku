"""Independent policy-sampled eight-ply openings, paired fresh trees and game outcomes."""
from compute import *
from capture_gomoku._capture_gomoku_cpp import CppGame
NBASE=192
def prefixes(n,r):
    dest=DATA/f'prefix{n}_{r}.json'
    if dest.exists(): return load(dest)
    rng=np.random.default_rng(117363+n*101+r)
    s=[CppGame(n,r,r) for _ in range(NBASE)]
    openings=[[] for t in s]
    for ply in range(8):
        for i in range(0,len(s),5):
            rows=d4(s[i:i+5],220,batch=5,syms=[int(rng.integers(8))])
            for k,(p,*_) in enumerate(rows,i):
                a=int(rng.choice(len(p),p=p))
                openings[k].append(a)
                s[k].step(a)
    assert all(t.to_play==1 and not t.total_captures for t in s)
    print('prefix',n,r,len(set(canonical(t.board,n) for t in s)),flush=True)
    save(dest,openings)
    return openings

def choose(row,u=None):
    ranked=row[1]
    if u is None: return ranked[0][0]
    # Opening exploration only. Temperature 1 on visits in board-index order.
    tot=sum(v for a,v,*_ in ranked)
    threshold=u*tot
    for a,v,*_ in sorted(ranked):
        threshold-=v
        if threshold<0: return a
    raise AssertionError('no move')

def play_batch(j):
    games=[]; states=[]
    n=j['n']
    for cfg in j['starts']:
        g=dict(cfg)
        g.update(n=n,moves=list(cfg['prefix']),evals=0,q=[],depth=0)
        games.append(g)
        states.append(replay(g,typ=CppGame))
    # Same tie-breaking and D4 phase schedule for all branches of the same run.
    count=0
    while True:
        active=defaultdict(list)
        for i,s in enumerate(states):
            if s.done: continue
            g=games[i]
            it=g['black'] if s.to_play==1 else g['white']
            active[it].append(i)
        if not active: break
        for it,ids in active.items():
            ss=[states[i] for i in ids]
            temp=count<j.get('temp',0)
            evals=search(ss,it,sims=j['sims'],orient=(j['orient']+3*count)%8,
                         cycle=True,utility=j.get('utility',0.),chunk=6,top=0 if temp else 1)
            for i,res in zip(ids,evals):
                s=states[i]; g=games[i]
                u=random.Random(595091+g['seed']*811+count*13).random() if temp else None
                a=choose(res,u)
                g['q'].append(round(500+500*res[0]*s.to_play))
                g['evals']+=res[2]
                g['depth']=max(g['depth'],res[3])
                g['moves'].append(a)
                s.step(a)
        count+=1
        if count>2000: raise AssertionError('unexpectedly long game')
    for s,g in zip(states,games):
        g.update(winner=s.winner,term_reason=s.term_reason,plies=s.ply,
                 captures=s.total_captures,max_chain=s.max_chain)
    return games

def clock_jobs(sizes=SIZES,count=32,start=0,sims=24):
    for n,r in sizes:
        pp=prefixes(n,r)
        for seed0 in range(start,start+count,2):
            for it in ITS:
                starts=[]
                for i in [seed0,seed0+1]:
                    for db,dw in [(0,0),(1,0),(0,1)]:
                        starts.append(dict(seed=i,rb=r+db,rw=r+dw,black=it,white=it,prefix=pp[i]))
                yield dict(kind='clock',n=n,r=r,starts=starts,orient=(seed0//2)%8,sims=sims)

def duel_jobs(sizes=SIZES,count=48,start=80,sims=48):
    for n,r in sizes:
        if n==7: continue
        pp=prefixes(n,r)
        for seed0 in range(start,start+count,4):
            starts=[dict(seed=i,rb=r,rw=r,black=b,white=w,prefix=pp[i])
                for i in range(seed0,seed0+4) for b,w in [(220,215),(215,220)]]
            yield dict(kind='duel',n=n,r=r,starts=starts,orient=(seed0//4)%8,sims=sims,utility=.15)

def first_jobs(count=48,start=0,sims=32):
    for n,r in [(15,40)]:
        for i in range(start,start+count,2):
            for it in ITS:
                starts=[dict(seed=k,rb=r,rw=r,black=it,white=it,prefix=[a]) for k in (i,i+1)
                        for a in (4*(n+1),n*n//2,0)]
                yield dict(kind='launch',n=n,r=r,starts=starts,orient=(i//2)%8,sims=sims,temp=8)
def run(kind):
    num=int(os.environ.get('CG_COUNT',0))
    if kind in ('clock','duel','launch'):
        fn={'clock':clock_jobs,'duel':duel_jobs,'launch':first_jobs}[kind]
        jobs=fn(**({'count':num} if num else {}))
    else: raise ValueError(kind)
    r=runset(kind,jobs,play_batch)
    from collect import audit
    print(audit([g for row in r for g in row['out']]),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    for k in sys.argv[1:]: run(k)
