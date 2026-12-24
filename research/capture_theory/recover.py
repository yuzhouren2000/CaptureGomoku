"""Reconstruct all games from recent training shards (not the curated replays).
PLACE is identified by the following last_place_idx, REMOVE by the changed board,
CHOOSE by replaying its legal alternatives. The last board comes from ownership.
The archive omits forced single actions. Reinsert them, audit every board and target.
"""
from base import *
import io, re, tarfile, time
from assets import ASSETS
from capture_gomoku._capture_gomoku_cpp import CppGame

def recover(d,it,start_id):
    n=int(d['n'])
    gf=d['global_feats']
    sides=np.where(gf[:,15]>.5,1,-1).astype(np.int8)
    sp=d['spatial'][:,:2].astype(np.int8)
    D=(sp[:,0]-sp[:,1]).reshape(len(sp),-1)*sides[:,None]
    boards=D.tolist()
    own=d['ownership'].reshape(len(sp),-1)
    vals=(d['values']*sides).astype(int)
    rem=np.rint(np.expm1(d['aux_targets'][:,1]*5)).astype(int)
    dif=np.rint(d['aux_targets'][:,0]*20*sides).astype(int)
    L=d['last_place_idx'].tolist(); P=d['phases'].tolist()
    flags=d['train_policy'].tolist()
    res=(np.rint(gf[:,:2]*60).astype(np.int16))
    RB=np.where(sides>0,res[:,0],res[:,1]).tolist()
    RW=np.where(sides>0,res[:,1],res[:,0]).tolist()
    S=sides.tolist()
    gaps=[i for i,l in enumerate(L) if l<0]+[len(D)]
    assert gaps[0]==0
    for j,(lo,hi) in enumerate(zip(gaps,gaps[1:])):
        rb,rw=RB[lo],RW[lo]
        st=CppGame(n,rb,rw)
        terminal=(own[hi-1]*sides[hi-1]).tolist()
        moves=[]; full=[]
        for k in range(lo,hi):
            b=boards[k]
            assert not st.done and st.board==b and st.phase==P[k] and st.last_place_idx==L[k]
            assert st.to_play==S[k] and st.reserve_black==RB[k] and st.reserve_white==RW[k]
            assert rem[k]+st.ply==rem[lo]
            last=k+1==hi
            target=terminal if last else boards[k+1]
            if P[k]==PLACE:
                if not last: a=L[k+1]
                else:
                    a,=[i for i,v in enumerate(target) if v and not b[i]]
            elif P[k]==REMOVE:
                a,=[i for i,v in enumerate(b) if v and not target[i]]
            else:
                good=[]
                for alt in st.legal_actions():
                    after=advance(st,alt)
                    while not after.done and len(acts:=after.legal_actions())==1:
                        after.step(acts[0])
                    if after.board==target: good.append(alt)
                a,=good
            st.step(a); moves.append(a); full.append(flags[k])
            # In this regime empty cells are abundant. The only possible deterministic
            # action is deleting a lone opponent stone.
            if not st.done and st.phase==REMOVE:
                acts=st.legal_actions()
                if len(acts)==1:
                    moves.append(acts[0]); st.step(acts[0]); full.append(-1)
        assert st.done and st.board==terminal
        assert np.all(vals[lo:hi]==st.winner)
        assert np.all(dif[lo:hi]==st.total_stones(1)-st.total_stones(-1))
        assert st.ply==len(moves)==rem[lo]
        yield dict(key=f"r{start_id+j:05}",iteration=it,n=n,rb=rb,rw=rw,winner=st.winner,
               captures=st.total_captures,plies=st.ply,max_chain=st.max_chain,
               term_reason=st.term_reason,moves=moves,full=full)
def main():
    archive=TMP/'replay_recent.tar.gz'
    assert digest(archive)==ASSETS[archive.name][1]
    allgames=[]
    ts=time.perf_counter()
    with tarfile.open(archive,'r|gz') as t:
        for i,m in enumerate(t):
            name=re.fullmatch(r'iter_(\d+)_n(\d+)\.npz',m.name)
            assert name and m.isfile() and m.size<10000000
            it,n=map(int,name.groups())
            with np.load(io.BytesIO(t.extractfile(m).read()),allow_pickle=False) as d:
                assert int(d['n'])==n
                games=list(recover(d,it,len(allgames)))
            allgames.extend(games)
            if i%5==1: print(i,m.name,len(allgames),round(time.perf_counter()-ts,1),flush=True)
    save(TMP/'recent.json.gz',allgames)
    metrics=[json.loads(row) for row in git('show',LOG+':runs/main_v4/metrics.jsonl').splitlines()]
    its=sorted(set(g['iteration'] for g in allgames))
    assert its==list(range(161,221))
    for it in its:
        gs=[g for g in allgames if g['iteration']==it]
        m=metrics[it-1]
        assert len(gs)==m['sp_games'] and sum(g['winner']==1 for g in gs)==m['sp_black_wins']
        assert sum(len(g['moves'])-g['full'].count(-1) for g in gs)==m['sp_samples']
        assert sum(g['full'].count(1) for g in gs)==m['sp_policy_samples']
        assert abs(sum(g['captures'] for g in gs)/len(gs)-m['avg_captures'])<.005001
    key=lambda g:(g['iteration'],g['n'],g['rb'],g['rw'],tuple(g['moves']))
    selected=set(key(g) for g in load(TMP/'examples.json.gz') if g['iteration']>=161)
    keys=set(map(key,allgames))
    assert selected<=keys
    summary=dict(games=len(allgames),plies=sum(g['plies'] for g in allgames),forced=sum(g['full'].count(-1) for g in allgames),
             full=sum(g['full'].count(1) for g in allgames),by_size=Counter(g['n'] for g in allgames),
             terminal=Counter(g['term_reason'] for g in allgames),selected_overlap=len(selected),unique=len(keys),
             total_captures=sum(g['captures'] for g in allgames))
    print(summary)
    save(DATA/'archive.json',summary,True)
if __name__=='__main__': main()
