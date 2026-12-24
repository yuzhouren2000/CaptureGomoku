"""Turn-level census, no use of prediction heads. Names in the tables are player-relative."""
from base import *
import multiprocessing as mp, time, os
from itertools import chain
import pandas as pd

def cuts(F):
    """Map each enemy old stone to the immediate holes left if that stone is deleted."""
    support=0
    for u,_,ok,_ in F:
        if ok: support|=u
    return {a:{h for u,h,ok,_ in F if ok and not (u>>a)&1} for a in bits(support)}
def winid(fours,s,moves,i):
    a=moves[i]
    z=[(u,h,o,j) for u,h,o,j in fours if o and a==h]
    if not z: return None
    if len(z)==1: return z[0][3]
    w=axis_line(moves[i+1],a,s.n)
    return next(j for _,_,_,j in z if windows(s.n)[j]==w)
def dataset(g):
    """Process a single game, including all subdecisions. 'full' is the training search flag."""
    n=g['n']; moves=g['moves']; flags=g.get('full',[0]*len(moves))
    s=State(n,g['rb'],g['rw'])
    quiet=Counter(); cap=Counter(); empty=Counter()
    turn=[]; remove=[]; choose=[]; put=[]
    bank={1:g['rb'],-1:g['rw']}; first=0
    i=0
    while not s.done:
        assert s.phase==PLACE and not s.is_bonus_move
        p=s.to_play; firsti=i; u0,v0=side(s)
        B,W=fours(s.board,n,p),fours(s.board,n,-p)
        h0=holes(B); e0=holes(W)
        maxcap=len(pack(B)) if h0 else 0
        maxcap=min(maxcap,s.total_stones(-p))
        own0=s._get_on_board(p); their0=s._get_on_board(-p)
        c0=cap[p]; d0=cap[-p]
        gap=0; dropped=0; sel0=-1
        while True:
            assert s.phase==PLACE
            H=holes(B); E=holes(W)
            a=moves[i]; ai=i; u,v=side(s)
            w=winid(B,s,moves,i)
            c=len(pack(B)) if H else 0
            put.append(dict(i=i,turn0=firsti,p=p,a=a,u=u,v=v,my=len(H),opp=len(E),got=int(a in H),
                   blocks=int(a in E),full=flags[i],chain=s.chain_length,potential=c,won=int(g['winner']==p)))
            s.step(a); i+=1
            if w is None:
                assert s.to_play!=p
                quiet[p]+=1
                break
            if not first: first=p
            if sel0<0: sel0=w
            if s.phase==CHOOSE:
                options=[]
                for old,h,ok,j in B:
                    if not ok or h!=a: continue
                    depth=len(pack(B,first=j))
                    exposed={hh for _,hh,op,_ in W if op or old&(1<<hh)}
                    options.append([j,depth,len(exposed)])
                assert len(options)==len(s.legal_actions())
                depths=[o[1] for o in options]; exposures=[o[2] for o in options]
                _,cd,ce=next(o for o in options if o[0]==w)
                choose.append(dict(i=i,p=p,u=u,v=v,nopt=len(options),w=w,depth=cd,dmin=min(depths),dmax=max(depths),
                                   exposed=ce,emin=min(exposures),emax=max(exposures),full=flags[i],won=int(g['winner']==p)))
                s.step(moves[i]);i+=1
            cap[p]+=1
            assert s.total_captures==cap[p]+cap[-p]
            if s.phase==REMOVE:
                # After lifting the five and before touching the opponent.
                r=moves[i]; prev=a
                X=fours(s.board,n,p)
                Y=fours(s.board,n,-p)
                free=holes(X); enemy=holes(Y); old_opp=s._get_on_board(-p)
                unseen=enemy-E
                locks={z for _,z,ok,_ in X if not ok}
                unlock=r in locks
                s.step(r)
                if s.done: i+=1;break
                C=cuts(Y)
                eh=C.get(r,enemy)
                selfh=free|({r} if unlock else set())
                eff=len(enemy)-len(eh)
                best=len(enemy)-min([len(z) for z in C.values()]+[len(enemy)])
                a2=moves[i+1]
                can_cut=any(len(z)<=1 and not z&free for z in C.values()) or (len(enemy)<=1 and not enemy&free)
                safe=len(eh)<=1 and not eh&selfh
                nextcap=a2 in selfh
                nextsafe=not nextcap and not eh-{a2}
                # Count eligible removals exactly, including stones outside all enemy four-supports.
                if enemy:
                    eligible=sum(len(z)<=1 and not z&free for z in C.values())
                    if len(enemy)<=1 and not enemy&free: eligible+=old_opp-len(C)
                    assert can_cut==(eligible>0)
                else: eligible=old_opp
                remove.append(dict(i=i,p=p,u=u,v=v,a=a,r=r,b=a2,oppstones=old_opp,
                      free=len(free),locks=len(locks),unlock=int(unlock),enemy=len(enemy),new=len(unseen),
                      cut=eff,most=best,can=int(can_cut),safe=int(safe),eligible=eligible,pending=len(eh),
                      more=int(nextcap),same=int(a2==r),reuse=int(a2==a),secure=int(nextsafe),
                      full=flags[i],chain=cap[p]-c0,won=int(g['winner']==p)))
                i+=1
                if (len(pack(X,started=True))>0) and not selfh: dropped+=1
            else:
                empty[-p]+=1
                if s.done: break
            B=fours(s.board,n,p)
            W=fours(s.board,n,-p)
        count=cap[p]-c0
        assert count<=maxcap
        if s.term_reason!=1:
            assert count==0 or h0
            assert s.reserve_black==bank[1]-quiet[1]+4*cap[1]-empty[1]
            assert s.reserve_white==bank[-1]-quiet[-1]+4*cap[-1]-empty[-1]
            assert s.on_board_black==quiet[1]-4*cap[1]-cap[-1]+empty[1]
            assert s.on_board_white==quiet[-1]-4*cap[-1]-cap[1]+empty[-1]
        made=holes(fours(s.board,n,p))
        stood=holes(fours(s.board,n,-p))
        turn.append(dict(i=firsti,end=i-1,turn=len(turn)+1,p=p,u=u0,v=v0,board=own0,enemy=their0,
                         cap=c0,theirs=d0,my=len(h0),opp=len(e0),my4=len(B) if not count else -1,
                         potential=maxcap,got=count,miss=dropped,carry=len(made),left=len(stood),last=moves[i-1],
                         full=flags[firsti],won=int(g['winner']==p),done=int(s.done),first=int(first==p),
                         firstact=moves[firsti],w=sel0))
    assert s.done and s.winner==g['winner'] and i==len(moves)==s.ply
    assert s.total_captures==g['captures'] and s.max_chain==g['max_chain'] and s.term_reason==g['term_reason']
    if s.term_reason==2:
        assert (s.winner==1)==(bank[1]+4*cap[1]-empty[1]>bank[-1]+4*cap[-1]-empty[-1])
    for j,r in enumerate(turn):
        r['reply']=turn[j+1]['got'] if j+1<len(turn) else -1
        r['next']=turn[j+2]['got'] if j+2<len(turn) else -1
        r['opp_new']=turn[j+1]['carry'] if j+1<len(turn) else -1
    game=dict(gid=int(g['key'][1:]),it=g['iteration'],n=n,rb=bank[1],rw=bank[-1],winner=g['winner'],plies=i,
              black=cap[1],white=cap[-1],remb=s.reserve_black,remw=s.reserve_white,mc=s.max_chain,stockb=empty[1],
              stockw=empty[-1],first=first,turns=len(turn),ft=next((r['turn'] for r in turn if r['got']),-1))
    for table in (turn,put,remove,choose):
        for row in table: row['gid']=game['gid']; row['n']=n
    return [game],turn,put,remove,choose

TABLES=('games','turns','place','remove','choose')
def group(games):
    out=[[] for _ in TABLES]
    for g in games:
        for t,rows in zip(out,dataset(g)): t.extend(rows)
    return [pd.DataFrame(t).astype('int32') for t in out]
def get_table(name):
    with np.load(TMP/(name+'.npz'),allow_pickle=False) as f: return pd.DataFrame({k:f[k] for k in f.files})
def main():
    gs=load(TMP/'recent.json.gz')
    ts=time.perf_counter()
    with mp.get_context('fork').Pool(int(os.environ.get('CG_WORKERS',3))) as pool:
        out=[[] for _ in TABLES]
        for j,frames in enumerate(pool.imap(group,[gs[i:i+40] for i in range(0,len(gs),40)])):
            for t,df in zip(out,frames):
                if len(df): t.append(df)
            if j%10==0: print(40*j,round(time.perf_counter()-ts,1),flush=True)
    for name,parts in zip(TABLES,out):
        df=pd.concat(parts,ignore_index=True)
        print(name,len(df),flush=True)
        np.savez_compressed(TMP/(name+'.npz'),**{k:df[k].to_numpy() for k in df})
if __name__=='__main__': main()
