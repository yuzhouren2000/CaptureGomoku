"""Locate the first particular action that destroys all immediate ending certificates.
Only classify missed opportunities. The classifier is not an evaluation of later play.
"""
from base import *
from finish import denials
from patterns import cuts
from functools import lru_cache
import pandas as pd

memo={}
def viable(s):
    assert not s.done and side(s)[1]==1
    key=s.n,s.to_play,s.phase,side(s),tuple(s.board),s.last_place_idx if s.phase==CHOOSE else -1
    if key in memo:return memo[key]
    line=None
    if s.phase==PLACE:
        options=denials(s)
        if options:line=options[min(options)]
    else:
        choices=s.legal_actions()
        if s.phase==REMOVE:
            p=s.to_play
            E=fours(s.board,s.n,-p);targets=holes(E);after=cuts(E)
            F=fours(s.board,s.n,p);free=holes(F)
            locks={u for _,u,ok,_ in F if not ok}
            # A simple ending, without another collection, is cheap to certify.
            for a in sorted(choices):
                bad=after.get(a,targets)
                if len(bad)>1 or bad&free:continue
                u=advance(s,a)
                avail=set(u.legal_actions())-capture_points(u)
                if bad:avail&=bad
                if avail:
                    line=[a,min(avail)]
                    break
            choices=sorted((a for a in choices if free or a in locks),key=lambda a:len(after.get(a,targets)))
        if not line:
            for a in choices:
                t=advance(s,a)
                if t.done:raise ValueError('outside the deletion-only domain')
                alt=viable(t)
                if alt:
                    line=[a]+alt;break
    if line:
        t=s.clone()
        for a in line:
            assert t.to_play==s.to_play and not t.done
            t.step(a)
        assert t.to_play==-s.to_play and not t.done and side(t)[0]==1 and side(t)[1]>0 and not capture_points(t)
    if len(memo)>160000:memo.clear()
    memo[key]=line
    return line

def reason(s,a,other):
    if s.phase==REMOVE:return 'delete'
    if s.phase==CHOOSE:return 'select'
    if a not in capture_points(s):return 'stop' if s.is_bonus_move else 'wait'
    if other[0] not in capture_points(s):return 'extra'
    return 'continuation' if s.is_bonus_move else 'starter'

def locate(root,seq):
    states=[];s=root.clone()
    for a in seq:
        assert s.to_play==root.to_play and not s.done
        states.append(s);s=advance(s,a)
    assert s.to_play==-root.to_play and not s.done and side(s)[0]==1
    assert side(s)[1]==0 or capture_points(s)
    for i in range(len(states)-1,-1,-1):
        s=states[i]
        opt=viable(s)
        if not opt:continue
        assert opt[0]!=seq[i]
        return dict(at=i,act=seq[i],possible=opt,phase=s.phase,after=s.total_captures-root.total_captures,
             spot=label(s,seq[i]),alt=label(s,opt[0]),kind=reason(s,seq[i],opt))
    raise ValueError('miss at a root without certificate')
def network(name):
    for item in load(DATA/(name+'.json.gz')):
        job=item['job']
        for x,y in zip(job['rows'],item['out']):
            if y['best']<0:continue
            yield x,y

def historic():
    games=load(TMP/'recent.json.gz')
    for r in load(DATA/'finish.json.gz'):
        if r['best']<0:continue
        g=games[r['gid']];i=r['i']
        x=dict(n=g['n'],rb=g['rb'],rw=g['rw'],prefix=g['moves'][:i])
        sig=dict(r,it=0,sims=0,secure=r['actual'],group=min(4,r['best']),sequence=[])
        if not r['actual']:
            s=replay(g,i)
            for a in g['moves'][i:]:
                sig['sequence'].append(a)
                s.step(a)
                if s.to_play!=r['p']:break
        yield x,sig
def summarize(name):
    rows=[]
    for k,(x,y) in enumerate(historic() if name=='archive' else network(name)):
        sig={key:y[key] for key in ['gid','it','sims','group','best','got','secure']}
        sig.update(i=len(x['prefix']),u=x['rb']-23 if name=='clock_close' else None)
        if not y['secure']:
            error=locate(replay(dict(x,moves=x['prefix'])),y['sequence'])
            sig.update(error)
        rows.append(sig)
        if k%500==0:print(name,k,len(memo),flush=True)
    save(DATA/f'{name}_misses.json.gz',rows)
    d=pd.DataFrame(rows)
    fields={}
    for (it,v),df in d.groupby(['it','sims']):
        fields[f'{it}-{v}']=dict(n=len(df),good=df.secure.sum(),bad=len(df)-df.secure.sum(),
              bad_first=(df['at']==0).sum(),kind=Counter(df.kind.dropna()),stage=Counter(df['after'].dropna().astype(int)))
    print(fields,flush=True)
    save(DATA/f'{name}_misses_stats.json',fields,True)
def roots():
    gs=load(TMP/'recent.json.gz')
    results=[]
    for gid,i in [(6331,69),(8158,153),(8158,155),(7633,85),(7954,38),(5315,121),(3781,35)]:
        t=replay(gs[gid],i)
        good={}
        for a in t.legal_actions():
            u=advance(t,a)
            if u.to_play==t.to_play:
                path=viable(u)
                if path:good[label(t,a)]=[a]+path
            elif side(u)[1]>0 and not capture_points(u):
                good[label(t,a)]=[a]
        print(gid,i,len(good),list(good)[:20],flush=True)
        results.append(dict(gid=gid,i=i,count=len(t.legal_actions()),good=good))
    save(DATA/'first_choices.json',results,True)
if __name__=='__main__':
    for k in sys.argv[1:] or ['roots','archive','close_stratified','clock_close']:
        if k=='roots':roots()
        else:summarize(k)
