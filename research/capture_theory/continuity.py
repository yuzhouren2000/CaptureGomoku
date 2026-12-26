"""Trace formation and use of the first live four, before either side can remove a stone."""
from base import *
from patterns import get_table
import pandas as pd


def trace(g,first,collect):
    # All moves up to the first collection are alternating placements.
    moves=g['moves']
    t=int(first.turn)
    assert first.i==t-1 and first.carry>0
    board=replay(g,t).board
    original={frozenset(a for a in w if board[a]==first.p)
              for w in bycell(15)[moves[t-1]]
              if sum(board[a]==first.p for a in w)==4 and all(board[a]!=-first.p for a in w)}
    assert original and all(len(v)==4 for v in original)
    i=int(collect.turn)-1
    s=replay(g,i)
    assert s.total_captures==0 and collect.i==i
    a=moves[i]
    side=s.to_play
    before=s.board.copy()
    # Before the first harvest no occupied point ever reopens. If an
    # original group is still live, it stayed available for this whole gap.
    still_live=any(sum(before[b]==first.p for b in w)==4 and
                   all(before[b]!=-first.p for b in w) and
                   frozenset(b for b in w if before[b]==first.p) in original
                   for w in bycell(15)[moves[t-1]])
    s.step(a)
    if s.phase==CHOOSE:s.step(moves[i+1])
    assert s.phase==REMOVE
    used={b for b in range(225) if before[b]==side and s.board[b]==0}
    assert len(used)==4
    ages=[i-moves.index(b) for b in used]
    return dict(gid=first.gid,it=g['iteration'],bank=g['rb'],formed=t,first_capture=i+1,
                gap=i+1-t,same_side=int(side==first.p),same_four=int(used in original),
                live=int(still_live),
                oldest=max(ages),youngest=min(ages),opening=int(any(b in used for b in moves[:10])),
                first_four='|'.join(sorted(' '.join(coord(x,15) for x in sorted(v)) for v in original)),
                collected=' '.join(coord(x,15) for x in sorted(used)),first_holes=int(first.carry),
                first_won=int(g['winner']==first.p))


def summary(df):
    live=df[df.live==1]
    return dict(n=len(df),**{k:int(df[k].sum()) for k in ['same_side','same_four','opening','first_won']},
                live=len(live),live_delay=np.median(live.gap),
                live_repeat=int((live.gap>=4).sum()),
                live_went_elsewhere=int((live.same_side>live.same_four).sum()),
                live_other_side=int((live.same_side==0).sum()),
                **{k:np.percentile(df[k],[25,50,75]) for k in ['formed','first_capture','gap','oldest','youngest']})


if __name__=='__main__':
    games=load(TMP/'recent.json.gz')
    g=get_table('games').query('n==15 and rb==rw')
    ids=g.gid
    z=get_table('turns').query('gid in @ids and cap==0 and theirs==0')
    ready=z.query('got==0 and carry>0').sort_values(['gid','turn']).drop_duplicates('gid')
    t={r.gid:r for r in ready.itertuples()}
    rows=[trace(games[r.gid],t[r.gid],r) for r in z.query('got>0').itertuples()]
    df=pd.DataFrame(rows).sort_values('gid')
    assert len(df)==df.gid.nunique()==len(g[g.ft>0])
    report=dict(eligible=len(g),ready=len(t),all=summary(df),forty=summary(df[df.bank==40]),
                recent=summary(df[df['it']>200]))
    print(report)
    print(df[df.gid==6821].to_string(index=False))
    df.to_csv(DATA/'continuity.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    save(DATA/'continuity.json',report,True)
