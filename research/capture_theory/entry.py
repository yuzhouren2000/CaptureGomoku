"""A one-turn guarantee when the opponent cannot score on the intervening move."""
from base import *
from certify import witness
from endgames import interleaved

def starts(F,cap):
    # Maximum length by first point, collapsing different line choices at that point.
    out={}
    for _,h,ok,line in F:
        if ok: out[h]=max(out.get(h,0),min(cap,len(pack(F,first=line))))
    return out

def backup(F,cap):
    values=sorted(starts(F,cap).values())
    return values[-2] if len(values)>1 else 0

def quiet(s):
    """Every quiet start with a forced quiet reply, and guaranteed depth after that reply."""
    n,p=s.n,s.to_play
    assert side(s)[0]>=2 and side(s)[1]>=1 and s.total_stones(1)+s.total_stones(-1)<n*n
    X=bitset(s.board,p);Y=bitset(s.board,-p)
    core=fours(s.board,n,p);now=holes(core)
    targets=holes(fours(s.board,n,-p))
    if len(targets)>1:return {}
    cap=s.total_stones(-p)
    survive=backup(core,cap)
    avail=(targets if targets else set(s.legal_actions()))-now
    extra=defaultdict(list)
    for j,w in enumerate(masks(n)):
        u=X&w
        if u.bit_count()!=3: continue
        gaps=w^u
        for a in bits(gaps&~Y):
            if a not in avail: continue
            h=(gaps^(1<<a)).bit_length()-1
            extra[a].append((u|(1<<a),h,s.board[h]==0,j))
    return {a:backup(core+extra[a],cap) if a in extra else survive for a in sorted(avail)}

def study():
    g=interleaved(9,21,'B1 B2 B4 B5 C3 C4 C5 C7 D1 D2 D4 D5 E2 E3 E4 E6 D9 E9 G9',
       'B3 C6 D3 E5 D6 G7 B7 B6 A2 F2 D7 G4 A1 F3 H8 A3 I3 A9 C2')
    s=replay(g)
    F=fours(s.board,9,1)
    assert len(pack(F,True))==4 and len(pack(F))==1
    assert holes(F)=={idx(a,9) for a in ['A4','F4']} and not fours(s.board,9,-1)
    counts=Counter()
    options=quiet(s)
    allmoves={};routes=[]
    for a in s.legal_actions():
        t=advance(s,a)
        if a in holes(F):
            assert not fours(t.board,9,1)
            for d in t.legal_actions():
                assert not capture_points(advance(t,d))
                counts['removals']+=1
            continue
        assert not capture_points(t)
        H=starts(fours(t.board,9,1),t.total_stones(-1))
        result={}
        for d in t.legal_actions():
            u=advance(t,d)
            assert u.to_play==1
            size=len(pack(fours(u.board,9,1)))
            assert size==max((m for h,m in H.items() if h!=d),default=0)
            result[d]=size
            if a==idx('F9',9):
                assert size==5
                moves,count=witness(u)
                assert count==5
                routes.append([a,d]+moves)
            counts['responses']+=1
        assert min(result.values())==options[a]
        allmoves[coord(a,9)]=dict(depth=options[a],lengths=Counter(result.values()),starts={coord(h,9):v for h,v in H.items()})
    assert [coord(a,9) for a,d in options.items() if d>=5]==['F9']
    demo=[idx(v,9) for v in 'F9 C9 H9 B3 B3 C6 C6 D3 D3 E5 E5 C9 C9'.split()]
    t=s.clone()
    for a in demo:t.step(a)
    assert side(t)==(1,20) and not capture_points(t) and t.total_captures==5
    print('sharp bound',counts,Counter(options.values()),allmoves['F9'],allmoves['C9'])
    save(DATA/'entry.json.gz',dict(game=g,counts=counts,options=allmoves,lines=routes,demo=demo))

def observed(fresh=False):
    """First black or white turn per game per stratum, without an immediate enemy completion.
    Availability and distributions are conditional. No promotion of best depth to best move.
    """
    from patterns import dataset,get_table
    import pandas as pd
    if fresh:
        gs=[];turns=[]
        for job in ['clock','duel','launch']:
            for row in load(DATA/f'{job}.json.gz'):
                for g in row['out']:
                    if g['n']!=15 or g['rb']!=g['rw']:continue
                    game=dict(g,iteration=222,key='r'+str(len(gs)))
                    turns.extend(dataset(game)[1]);gs.append(game)
        z=pd.DataFrame(turns)
    else:
        gs=load(TMP/'recent.json.gz')
        good={i for i,g in enumerate(gs) if g['n']==15 and g['rb']==g['rw']}
        t=get_table('turns')
        z=t[t.gid.isin(good)]
    z=z.query('opp==0 and u>=2 and v>=1 and turn>=15').copy()
    labels=['early','own_low','both_quiet']
    criteria=[(z.my>0)&(z.u>=6)&(z.v>=6),(z.my>0)&(z.u<=5),(z.my==0)&(z.u<=5)]
    out=[];test=Counter();rng=random.Random(71819)
    for name,testset in zip(labels,criteria):
        for row in z.loc[testset].drop_duplicates('gid').itertuples():
            s=replay(gs[row.gid],row.i);p=s.to_play
            F=fours(s.board,15,p);H=holes(F)
            Q=len(pack(F,True));M=min(len(pack(F)),s.total_stones(-p))
            assert row.potential==M and len(H)==row.my
            if H:assert Q-len(pack(F))<=3
            opts=quiet(s);best=max(opts.values())
            assert best<=Q+1 and (not H or best<=M+4)
            action=row.firstact
            assert set(s.legal_actions())==set(opts)|H
            bests=[a for a,b in opts.items() if b==best]
            out.append(dict(gid=row.gid,i=row.i,it=gs[row.gid]['iteration'],u=row.u,v=row.v,part=name,
                  H=len(H),M=M,Q=Q,QminusL=Q-len(pack(F)),best=best,nbest=len(bests),
                  guaranteed=opts.get(action,-1),move=action,got=row.got,won=row.won,
                  n=len(opts),luck=len(bests)/len(opts),mean=np.mean(list(opts.values())),
                  one=bests[0],depth0=backup(F,s.total_stones(-p))))
            if best>0 and rng.random()<.02:
                x=rng.choice(bests);t=advance(s,x)
                assert t.to_play==-p and not capture_points(t) and not t.done
                values=[]
                for y in t.legal_actions():
                    v=advance(t,y)
                    assert not v.done and v.to_play==p
                    values.append(min(len(pack(fours(v.board,15,p))),v.total_stones(-p)))
                assert min(values)==best
                test['positions']+=1;test['legal_replies']+=len(values)
    df=pd.DataFrame(out)
    stats={}
    def summarize(d):
        return dict(n=len(d),took=int((d.got>0).sum()),kept=int((d.guaranteed==d.best).sum()),
                    choice=len(d[d.got==0]),uniform=d.loc[d.got==0,'luck'].mean() if (d.got==0).any() else None)
    for label,t in df.groupby('part'):
        stats[label]=dict(n=len(t),gap=Counter(t.QminusL),gain=Counter(t.best-t.M),
              interesting=summarize(t[(t.best>0)&(t.nbest<t.n)]),
              can_gain=summarize(t[t.best>t.M]),
              gain2=summarize(t[t.best>t.M+1]),
              guaranteed_max=summarize(t[(t.best>0)&(t.nbest<t.n)&(t.best>=t.M)]),
              unique=summarize(t[(t.best>0)&(t.nbest==1)]))
        print(label,stats[label],flush=True)
    dest='entry_new' if fresh else 'entry_archive'
    df.to_csv(DATA/(dest+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    save(DATA/(dest+'_stats.json'),dict(groups=stats,verify=test),True)

if __name__=='__main__':
    for mode in sys.argv[1:] or ['study','archive']:
        if mode=='study':study()
        elif mode in ['archive','new']:observed(mode=='new')
        else:raise ValueError(mode)
