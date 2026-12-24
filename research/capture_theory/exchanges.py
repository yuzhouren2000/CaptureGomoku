"""Material changes during collection. Exactly one row per collected five in the archive."""
from base import *
from ledger import best_unions
from patterns import get_table
import pandas as pd, time
def outcomes(g):
    s=State(g['n'],g['rb'],g['rw'])
    moves=g['moves'];i=0;n=s.n;gid=int(g['key'][1:])
    while i<len(moves):
        assert s.phase==PLACE
        p=s.to_play
        u,v=side(s);a=moves[i]
        board=s.board.copy()
        s.step(a);i+=1
        if s.to_play!=p: continue
        alt=0
        if s.phase==CHOOSE:
            alt=len(s.legal_actions())
            s.step(moves[i]);i+=1
        assert s.phase==REMOVE
        assert s._get_reserve(p)==u+4
        F=fours(board,n,p);G=fours(board,n,-p)
        removed=bitset(board,p)^bitset(s.board,p)
        assert removed.bit_count()==4
        assert any(w==removed and y==a for w,y,*_ in F)
        q,comb=best_unions(F)
        lost=q-best_unions([f for f in F if not f[0]&removed])[0]
        assert 1<=lost<=4
        q2,union2=best_unions(G)
        critical=bitset(s.board,-p)
        for union in union2: critical &= union
        hit=moves[i]
        oppn=s._get_on_board(-p); node=i
        loss=int(bool(critical&(1<<hit)))
        open_after=holes(fours(s.board,n,-p)); exposed=len(open_after-holes(G))
        s.step(hit);i+=1
        assert not s.done and s.phase==PLACE and s.to_play==p and s._get_reserve(-p)==v
        alive=holes(fours(s.board,n,-p))
        assert q2-best_unions(fours(s.board,n,-p))[0]==loss and alive<=open_after
        next_a=moves[i]
        Q_after=q-lost
        own=fours(s.board,n,p)
        assert best_unions(own)[0]==Q_after
        carry=next_a in holes(own)
        if not carry:
            next_s=advance(s,next_a)
            assert next_s.to_play==-p
            growth=best_unions(fours(next_s.board,n,p))[0]-Q_after
            assert growth in (0,1)
        else: growth=-1
        yield dict(gid=gid,n=n,i=node,u=u,v=v,first=int(s.chain_length==1),q=q,opp=q2,ownlost=lost,opplost=loss,
                   mandatory=critical.bit_count(),oppn=oppn,new=exposed,opened=len(open_after),post=len(alive),
                   cut=len(open_after-alive),replace=int(hit==next_a),more=int(carry),growth=growth,
                   score=4*(1-lost+loss),nopt=alt,won=int(g['winner']==p))
def main():
    gs=load(TMP/'recent.json.gz'); ts=time.perf_counter()
    out=[]
    for j,g in enumerate(gs):
        out.extend(outcomes(g))
        if j%500==0: print(j,len(out),round(time.perf_counter()-ts,1),flush=True)
    df=pd.DataFrame(out)
    r=get_table('remove')
    for x,y in [('gid','gid'),('i','i'),('more','more'),('cut','cut'),('new','new'),('replace','same')]: assert (df[x]==r[y]).all()
    print(len(df));print(df.groupby(['ownlost','opplost']).size())
    np.savez_compressed(TMP/'exchanges.npz',**{k:df[k].to_numpy(dtype=np.int32) for k in df})
if __name__=='__main__': main()
