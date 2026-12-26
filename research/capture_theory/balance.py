"""Follow every source/use of disjoint quartets. No network and no outcome features."""
from base import *
import pandas as pd


@functools.lru_cache(None)
def incident(n):
    return tuple(tuple((j,mask) for j,mask in enumerate(masks(n)) if mask>>i&1)
                 for i in range(n*n))


def maximum(cards):
    best=0
    def visit(j,used,count):
        nonlocal best
        if count>best:best=count
        while j<len(cards) and len(cards)-j+count>best:
            u=cards[j]
            j+=1
            if not used&u:visit(j,used|u,count+1)
    visit(0,0,0)
    return best


class Account:
    def __init__(self,n):
        self.seq=incident(n)
        self.board=0
        self.fours={}
        self.q=0
        self.t=self.earned=self.spent=self.extra=self.lost=0

    def change(self,delta):
        self.board^=delta
        dirty=False
        for a in bits(delta):
            for j,w in self.seq[a]:
                v=self.board&w
                if v.bit_count()==4:
                    self.fours[j]=v
                    dirty=True
                elif j in self.fours:
                    del self.fours[j]
                    dirty=True
        prev=self.q
        if dirty:self.q=maximum(list(set(self.fours.values())))
        return self.q-prev

    def read(self):
        assert self.q==self.earned-self.spent-self.extra-self.lost
        return [self.q,self.earned,self.spent,self.extra,self.lost]


def inspect(g,gid):
    n,r=g['n'],g['rb']
    assert r==g['rw'] and r+r<n*n
    s=State(n,r,r)
    acc={p:Account(n) for p in [1,-1]}
    checkpoints=defaultdict(list)
    for k,v in [('o4',4),('o8',8),('o12',12),('m16',16),('r8',r-8),
                ('r4',r-4),('r1',r-1),('p8',r+8),('p24',r+24)]:
        checkpoints[v].append(k)
        checkpoints[v+4].append(k+'_four')
    stamps=[]
    cols=['Q','built','cashed','waste','broken']
    def snap(mark):
        row=dict(n=n,gid=gid,bank=r,it=g['iteration'],i=i,turn=acc[1].t,mark=mark)
        for p,side in [(1,'b'),(-1,'w')]:
            h=acc[p]
            row.update(zip([side+c for c in cols],h.read()))
            assert h.board==bitset(s.board,p)
            assert h.q==len(pack(fours(s.board,n,p),True))
            assert s._get_reserve(p)==r-h.t+4*h.spent
            row[side+'R']=s._get_reserve(p)
        return row
    actions=g['moves']
    i=0
    while not s.done:
        assert s.phase==PLACE and not s.is_bonus_move
        p=s.to_play
        if p==1:
            for mark in checkpoints.get(acc[1].t,[]):stamps.append(snap(mark))
        h=acc[p]
        while True:
            a=actions[i]
            i+=1
            s.step(a)
            if s.phase==PLACE:
                assert s.to_play==-p
                build=h.change(1<<a)
                assert build in (0,1)
                h.earned+=build
                h.t+=1
                break
            if s.phase==CHOOSE:
                w=axis_line(actions[i],a,n)
                s.step(actions[i])
                i+=1
                old=sum(1<<k for k in w if k!=a)
            else:
                old=next(h.fours[j] for j,w in h.seq[a] if j in h.fours)
            assert s.phase==REMOVE and old.bit_count()==4
            change=-h.change(old)
            assert 1<=change<=4
            h.spent+=1
            h.extra+=change-1
            b=actions[i]
            i+=1
            s.step(b)
            loss=-acc[-p].change(1<<b)
            assert loss in (0,1)
            acc[-p].lost+=loss
            assert s.to_play==p and not s.done
    end=snap('end')
    assert i==len(actions) and s.winner==g['winner'] and s.term_reason==2
    for row in stamps+[end]:
        row['won']=int(s.winner==1)
        for col in cols:
            for pref in ('b','w'):
                key=pref+col
                row['next_'+key]=end[key]-row[key]
        row['endb']=end['bQ']
        row['endw']=end['wQ']
        diff=row['bR']-row['wR']
        for pref,sign in [('b',1),('w',-1)]:
            budget=row[pref+'Q']-row['end'+pref]
            for name,mul in [('built',1),('waste',-1),('broken',-1)]:
                budget+=mul*row['next_'+pref+name]
            assert budget==row['next_'+pref+'cashed']
            diff+=4*sign*budget
        if row is not end:
            assert diff==4*(end['bcashed']-end['wcashed'])
            assert (diff>0)==bool(row['won'])
    return stamps+[end]


def main():
    gs=load(TMP/'recent.json.gz')
    rows=[]
    for gid,g in enumerate(gs):
        if g['n'] in (13,15) and g['rb']==g['rw']:
            rows.extend(inspect(g,gid))
    df=pd.DataFrame(rows)
    key=['gid','mark']
    short=df[df.mark.str.endswith('_four')][key+['bQ','wQ','bR','wR']].copy()
    short['mark']=short.mark.str.removesuffix('_four')
    short=short.rename(columns={k:'after_'+k for k in ['bQ','wQ','bR','wR']})
    df=df[~df.mark.str.endswith('_four')].merge(short,on=key,how='left',validate='1:1')
    df.to_csv(DATA/'balance.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print('audited',len(df),'rows',df.gid.nunique(),'games')


if __name__=='__main__':main()
