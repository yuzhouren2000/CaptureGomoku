"""Extend the 3v3 certificates by allowing other removals, counters and waits.
Returns only constructive wins. An unsuccessful search supplies no outcome label.
"""
from third import *
from patterns import cuts

def replyset_after_quiet(s):
    # The other side has two stones. Check the actual counter against every
    # response that cannot be answered by quietly occupying a single point.
    p=s.to_play
    assert side(s)[0]==2 and side(s)[1]>=2 and not s.done and not capture_points(s)
    H=holes(fours(s.board,s.n,-p))
    assert len(s.legal_actions())-len(H)>=2
    G=graph(s,p)
    special={}
    for y in sorted(G,key=lambda a:-len(G[a])):
        if len(G[y])<2 and G[y].isdisjoint(H):continue
        if not H-{y}:return
        m=advance(s,y);assert side(m)[1]==1
        opt=denials(m)
        if not opt:return
        special[y]=opt[min(opt)]
    return special

def final_quiet(s,extra=False):
    assert side(s)[0]>=3 and side(s)[1]==2 and not s.done and s.phase==PLACE
    theirs=holes(fours(s.board,s.n,-s.to_play))
    if len(theirs)>1:return
    G,forks,clear,quiet=quiet_options(s)
    if quiet:return dict(actions=[min(quiet)],special={})
    if not extra or not capture_points(s):return
    # Without at least one of our own open gaps, an opposing fork cannot
    # be fought by counter-collection.
    friendly=graph(s,s.to_play)
    candidates=theirs or (set(G)|set(friendly))
    allowed=candidates-capture_points(s)
    for a in sorted(allowed,key=lambda x:(x not in clear,x not in forks,-len(G.get(x,{})),x))[:10]:
        t=advance(s,a)
        m=replyset_after_quiet(t)
        if m is not None:return dict(actions=[a],special=m)

def take_two(s,d0,depth=1,extra=False):
    p=s.to_play;n=s.n
    assert not s.done and s.phase==PLACE and side(s)[1]==2
    for h in sorted(capture_points(s)):
        v=advance(s,h)
        for moves in ([[h,j] for j in v.legal_actions()] if v.phase==CHOOSE else [[h]]):
            t=advance(v,moves[-1]) if v.phase==CHOOSE else v
            assert t.phase==REMOVE
            E=fours(t.board,n,-p)
            cover=cuts(E);H=holes(E)
            other={u for _,u,ok,j in fours(t.board,n,p) if not ok}
            free=capture_points(t)
            for d in sorted(t.legal_actions(),key=lambda a:(d0!=a,len(cover.get(a,H)),a not in other,a)):
                h2=cover.get(d,H)
                again=depth>=2 and (free or d in other)
                if len(h2)>1 and not again:continue
                u=advance(t,d)
                sol=final_quiet(u,extra)
                if not sol and again:sol=take_two(u,d0,depth-1,extra)
                if sol:
                    sol['actions']=moves+[d]+sol['actions']
                    return sol

def wait_two(s,extra=False):
    assert side(s)==(2,2)
    p=s.to_play;n=s.n
    opp=holes(fours(s.board,n,-p))
    if len(opp)>1:return
    H=capture_points(s);G=graph(s,p)
    # A remote quiet placement may keep two existing threats. Try it too.
    pool=opp or set(s.legal_actions())
    good={z:len(H|G.get(z,set())) for z in pool-H if len(H|G.get(z,set()))>=2}
    for z in sorted(good,key=lambda z:(-good[z],z))[:6]:
        t=advance(s,z)
        assert not capture_points(t)
        d=opening_lines(t,2)
        if d:return dict(z=z,finish=d)
        if not extra:continue
        parts=opening_lines(t,1) or {}
        forced=next(iter(parts)) if parts else None
        ys=[forced] if parts else t.legal_actions()
        cases={}
        for y in ys:
            v=advance(t,y);ans=denials(v)
            if not ans:break
            cases[y]=ans[min(ans)]
        else:
            return dict(z=z,finish=parts,replies=cases)

def extend_root(s,x,level):
    t=advance(s,x)
    assert not capture_points(t)
    H=holes(fours(t.board,t.n,s.to_play))
    # Test replies in likely order of difficulty. Verify the full legal set for any success.
    other=graph(t,-s.to_play)
    entries={}
    ys=t.legal_actions()
    for y in sorted(ys,key=lambda a:(a not in H,-len(other.get(a,())),a)):
        u=advance(t,y)
        assert u.to_play==s.to_play and side(u)==(2,2)
        work=wait_two(u)
        if not work and H-{y}:work=take_two(u,y)
        if not work and level>=2:
            work=wait_two(u,True)
            if not work and H-{y}:work=take_two(u,y,2,True)
        if not work:return None,y
        entries[y]=work
    return entries,None

def run(level=1):
    rows=load(DATA/'third.json.gz')
    results=[];ts=time.perf_counter()
    first={r['key']:r for r in load(DATA/'third_more1.json.gz')} if level>1 else {}
    for j,r in enumerate(rows):
        if r['proven']:continue
        s=replay(r);sol=None;stops={};key=str(r['gid'])+'-'+str(r['i'])
        if first.get(key,{}).get('winner'):continue
        for x in sorted(r['race'],key=lambda a:(a!=r['move'],a not in r['double'],a)):
            work,y=extend_root(s,x,level)
            if work:
                sol=dict(x=x,reply=work);break
            stops[x]=y
        print(j,key,'level',level,'found',bool(sol),'played',r['won'],'tests',len(stops),'elapsed',round(time.perf_counter()-ts,1),flush=True)
        results.append(dict(key=key,j=j,winner=sol,stops=stops))
    print('proved',sum(bool(r['winner']) for r in results),len(results),flush=True)
    save(DATA/f'third_more{level}.json.gz',results)

def certify(level):
    # Replay each extension with the original game rules, including every
    # possible first and second reply, independently of the search above.
    from verifythird import as_int,_checkthird
    rows=load(DATA/'third.json.gz');checks=Counter()
    for case in load(DATA/f'third_more{level}.json.gz'):
        a=case['winner']
        if not a:continue
        s=cppgame(replay(rows[case['j']]))
        p=s.to_play
        x=a['x'];t=advance(s,x);proof=as_int(a['reply'])
        assert t.to_play==-p and not t.done and set(t.legal_actions())==set(proof)
        checks['extra_wins']+=1
        for y,item in proof.items():
            checks['all_y']+=1
            u=advance(t,y)
            assert u.to_play==p and not u.done and side(u)==(2,2)
            if 'z' in item:
                v=advance(u,item['z'])
                assert v.to_play==-p and not v.done and side(v)==(2,1)
                w,ct,followed=_checkthird.finish(v,as_int(item.get('finish',{})))
                assert not followed
                checks['verified_late']+=ct
                assert set(w)==set(as_int(item.get('replies',{})))
                for i in w:
                    b=advance(v,i)
                    for move in item['replies'][str(i)]:
                        assert b.to_play==p and not b.done
                        b.step(move)
                    assert b.to_play==-p and not b.done and side(b)[0]==1 and side(b)[1]>=1
                    assert not b.encode_features()[0][5].any()
                    checks['special_late']+=1
                continue
            for move in item['actions']:
                assert u.to_play==p and not u.done
                u.step(move)
            assert u.to_play==-p and not u.done and side(u)[0]==2 and side(u)[1]>=2
            assert not u.encode_features()[0][5].any()
            specials=as_int(item['special'])
            for w in u.legal_actions():
                v=advance(u,w)
                assert v.to_play==p and not v.done and side(v)[1]==1
                if w in specials:
                    moves=specials[w];checks['special_quick']+=1
                else:
                    f=v.encode_features()[0]
                    opp=np.flatnonzero(f[6])
                    assert len(opp)<=1
                    moves=[int(opp[0]) if len(opp)==1 else next(a for a in v.legal_actions() if not f[5].flat[a])]
                for move in moves:
                    assert v.to_play==p and not v.done
                    v.step(move)
                assert v.to_play==-p and not v.done and side(v)[0]==1 and side(v)[1]>=1
                assert not v.encode_features()[0][5].any()
                checks['verified_quick']+=1
    save(DATA/f'third_more{level}_verify.json',checks,True)
    print(checks,flush=True)

if __name__=='__main__':
    for mode in sys.argv[1:] or ['1','2','check1','check2']:
        if mode.startswith('check'):certify(int(mode[-1]))
        else:run(int(mode))
