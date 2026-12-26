"""Check minimax of one ordinary exchange in positions with no immediate capture."""
from base import *
from value_features import describe
from global_value import sample
import _checkgrowth


def run():
    gs=load(TMP/'recent.json.gz')
    d,_=sample()
    quiet=d[(d.n==15)&(d.it>200)&(d.mark=='o8')&(d.bH==0)&(d.wH==0)]
    cases=Counter()
    tested=branches=0
    for i,z in enumerate(quiet.sample(frac=1,random_state=91002).itertuples()):
        s=replay(gs[z.gid],z.i)
        a,b=[describe(s,p,True)[0] for p in (1,-1)]
        assert len(a)==z.bgrowth and len(b)==z.wgrowth
        score=max(int(x in a)-int(bool(b-{x})) for x in s.legal_actions())
        assert (score==1)==(bool(a) and (not b or len(b)==1 and b<=a))
        assert (score==-1)==(not a and len(b)>=2)
        cases[score]+=1
        if i<64:
            branches+=_checkgrowth.verify(cppgame(s),[int(x in a) for x in range(225)],
                                           [int(x in b) for x in range(225)])
            tested+=1
    summary=dict(roots=len(quiet),minimax=cases,checked=tested,pairs=branches)
    print(summary)
    save(DATA/'verified_growth.json',summary,True)


if __name__=='__main__':run()
