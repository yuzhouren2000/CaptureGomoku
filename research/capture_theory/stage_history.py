"""Move geometry and follow-through. One decision per eligible game per stratum."""
from base import *
from patterns import get_table

def describe(g,i,a):
    # Only before the first collection. Every position is the alternating prefix.
    board=[0]*225
    for j,b in enumerate(g['moves'][:i]):
        assert not board[b]
        board[b]=1 if (i-j)%2==0 else -1
    assert not board[a]
    w=Counter()
    dirs=defaultdict(set)
    for cells in bycell(15)[a]:
        stones=[board[x] for x in cells]
        m,o=stones.count(1),stones.count(-1)
        if m and o:continue
        d=cells[1]-cells[0]
        if m or o:w[m-o]+=1
        dirs[m-o].add(d)
    return w,dirs

def distance(a,b):
    return max(abs(a//15-b//15),abs(a%15-b%15))

def first_hole(t,gs):
    # Rows with exactly one enemy completion and no completion of our own.
    cohort=t.query('20<=i<=45 and my==0 and opp==1').sort_values(['gid','i']).drop_duplicates('gid')
    groups=defaultdict(Counter)
    for r in cohort.itertuples():
        g=gs[r.gid]
        s=replay(g,r.i)
        pt,=holes(fours(s.board,15,-r.p))
        w,_=describe(g,r.i,pt)
        mx=max([0]+[m for m in w if m>0])
        assert r.got==0 and (pt==r.last)==(r.left==0)
        for c in ['all','max'+str(mx),'link' if mx>=2 else 'low']:
            groups[c].update(n=1,blocked=int(r.left==0),ignored=int(r.left==1),
                 followed=int(r.reply>0),double=int(r.carry>=2))
    return groups

def main():
    gs=load(TMP/'recent.json.gz')
    G,T=get_table('games'),get_table('turns')
    g=G.query('n==15 and rb==rw')
    ids=g.gid
    z=T.query('gid in @ids and u>=10 and v>=10')
    early=z.query('cap==0 and theirs==0')
    out={'single':first_hole(early,gs),'progression':{},'first':{},'after':{}}
    for lo,hi in [(4,11),(12,19),(20,29),(30,45)]:
        cohort=early.query('@lo<=i<=@hi and got==0').sample(frac=1,random_state=651+lo).drop_duplicates('gid')
        c=Counter()
        for r in cohort.itertuples():
            b=gs[r.gid]
            w,dirs=describe(b,r.i,r.last)
            assert w[4]==0
            d=distance(r.last,b['moves'][r.i-1])
            c.update(n=1,near=int(d==1),far=int(d>=4),
                 pair=int(w[2]>0),four=int(w[3]>0),cut=int(w[-2]+w[-3]>0),
                 both=int(w[2]>0 and w[-2]+w[-3]>0),bridge=int(len(dirs[1]|dirs[2]|dirs[3])>=2))
        out['progression'][lo+1]=c
    for r,x in g.groupby('rb'):
        y=x[x.ft>0]
        out['first'][int(r)]=dict(n=len(x),scored=len(y),percentiles=np.percentile(y.ft,[25,50,75]))
    # After at least one collection. Compute the first eligible replacement per game.
    eligible=z.query('cap+theirs>=1 and got>=1').sort_values(['gid','i']).drop_duplicates('gid')
    c=Counter()
    for row in eligible.itertuples():
        s=replay(gs[row.gid],row.i)
        for a in gs[row.gid]['moves'][row.i:row.end+1]:
            if s.phase==REMOVE:break
            s.step(a)
        assert s.phase==REMOVE
        following=gs[row.gid]['moves'][s.ply+1]
        dst=advance(s,a)
        c.update(n=1,replace=int(following==a),continue_chain=int(following in capture_points(dst)),
                 kept=int(following==a and following not in capture_points(dst)))
    out['after']=c
    save(DATA/'stage_history.json',out,True)
    print(out['single'],out['progression'],out['after'])
if __name__=='__main__':main()
