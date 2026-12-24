"""Cross-check the first-score computation and the actual game certificates."""
from base import *
import _checkthird

def as_int(v):
    return {int(k):value for k,value in v.items()}

def verify(rows):
    results=Counter()
    for i,r in enumerate(rows):
        s=cppgame(replay(r))
        defenders={int(x):(row['y'],as_int(row.get('special',{}))) for x,row in r['defend'].items()}
        race,*counts=_checkthird.objective(s,defenders)
        assert race==r['race']
        fields=['firsts','possible_blocks','seconds_tested','all_denials','scoring_responses','quiet_responses']
        results.update(dict(zip(fields,counts)))
        if r['proven']==-1:
            assert len(defenders)==len(s.legal_actions()) and not race
            results['losing_roots']+=1
        elif r['proven']==1:
            assert r['wins']
            results['winning_roots']+=1
        else:
            results['unresolved']+=1
        results['roots']+=1
        for x,d in r['wins'].items():
            assert int(x) in race
            t=advance(s,int(x))
            miss,n,f=_checkthird.finish(t,as_int(d.get('quick',{})))
            results['quick_replies']+=n
            results['cover_replies']+=f
            assert set(miss)==set(as_int(d.get('late',{})))
            for y,cert in d.get('late',{}).items():
                u=advance(t,int(y))
                assert not u.done and u.phase==PLACE and u.to_play==s.to_play and side(u)==(2,2)
                v=advance(u,cert['z'])
                assert not v.done and v.to_play==-s.to_play
                missing,ct,fc=_checkthird.finish(v,as_int(cert['finish']))
                assert not missing and not fc
                results['late_replies']+=ct
        if i%100==0: print(i,results,flush=True)
    print(results,flush=True)
    return results
if __name__=='__main__':
    save(DATA/'third_verify.json',verify(load(DATA/'third.json.gz')),True)
