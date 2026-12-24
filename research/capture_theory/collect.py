"""Recover v4 dashboard examples from pinned Git history. These are selected games."""
from base import *
from datetime import datetime
import itertools

def examples():
    rows=git('log','--format=%H %s',PAGE,'--','data/games.json').decode().splitlines()
    commits=[r.split()[0] for r in rows if r.endswith('(main_v4)')][::-1]
    # Use one cat-file process, so the git pack is read only once on slower disks.
    games={}
    logs={}
    p=subprocess.Popen(['git','cat-file','--batch'],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def cat(c,path):
        p.stdin.write((c+':data/'+path+'\n').encode()); p.stdin.flush()
        line=p.stdout.readline().split()
        buf=p.stdout.read(int(line[-1])); assert p.stdout.read(1)==b'\n'
        return json.loads(buf)
    for c in commits:
        meta=cat(c,'summary.json')
        if meta['run_name']!='main_v4': continue
        it=meta['iteration']
        gs=cat(c,'games.json')
        logs[it]={'head':c,'iteration':it,'train_games':meta['total_games'],'new':0}
        for g in gs:
            key=(g['n'],g['rb'],g['rw'],tuple(g['moves']))
            if key not in games:
                assert g['iteration']<=it
                g['key']=f"ex{len(games):04}"
                games[key]=g
                logs[it]['new']+=1
    p.stdin.close()
    assert p.wait()==0
    s=list(games.values())
    save(TMP/'examples.json.gz',s)
    print('Unique selected games',len(s),Counter(g['n'] for g in s),sum(g['plies'] for g in s))
    print('iterations',len(logs),Counter(r['new'] for r in logs.values()))
    print('recent',Counter(g['iteration'] for g in s if g['iteration']>=210))
    save(DATA/'sources.json',dict(main=MAIN,page=PAGE,log=LOG,counts=Counter(g['n'] for g in s),
          games=len(s),plies=sum(g['plies'] for g in s),history=list(logs.values())),True)
    return s

def totals():
    stats=json.loads(git('show',PAGE+':data/komi_stats.json'))
    metrics=[json.loads(row) for row in git('show',LOG+':runs/main_v4/metrics.jsonl').splitlines()]
    assert [m['iteration'] for m in metrics]==list(range(1,221))
    for k in stats['term_counts']:
        assert sum(m['term_counts'][k] for m in metrics)==stats['term_counts'][k]
    assert sum(m['sp_games'] for m in metrics)==sum(m['games'] for m in stats['buckets'].values())==stats['total_games']
    for f in ['black_wins','white_wins','draws']:
        assert sum(r[f] for r in stats['buckets'].values())==sum(m['sp_'+f] for m in metrics)
    stats['final_evals']=[{k:m[k] for k in ('iteration','vs_best_score','promoted_best','anchor_iter','vs_anchor_score','elo_estimate')} for m in metrics if m['iteration'] in (210,215,220)]
    stats['stages']={k:{'games':sum(x['sp_games'] for x in metrics if x['stage']==k),
                         'iters':[x['iteration'] for x in metrics if x['stage']==k]} for k in sorted(set(m['stage'] for m in metrics))}
    print(stats['total_games'],stats['term_counts'], {k:(v['games'],min(v['iters']),max(v['iters'])) for k,v in stats['stages'].items()})
    save(DATA/'v4.json',stats,True)

def audit(games,check_cpp=True):
    if check_cpp: from capture_gomoku._capture_gomoku_cpp import CppGame
    checks=Counter()
    for g in games:
        s=State(g['n'],g['rb'],g['rw'])
        if check_cpp: c=CppGame(g['n'],g['rb'],g['rw'])
        bank={1:g['rb'],-1:g['rw']}
        quiet=Counter(); cap=Counter(); empty=Counter()
        for a in g['moves']:
            me,ph,old=s.to_play,s.phase,s.total_captures
            s.step(a)
            if check_cpp:
                c.step(a)
                assert (s.board,s.phase,s.to_play,s.reserve_black,s.reserve_white,s.candidate_lines_mask,s.done)==(c.board,c.phase,c.to_play,c.reserve_black,c.reserve_white,c.candidate_lines_mask,c.done)
            checks['actions']+=1
            if old<s.total_captures:
                cap[me]+=1
                if s.phase!=REMOVE:
                    empty[-me]+=1
                    checks['stock_hits']+=1
            if s.to_play!=me:
                quiet[me]+=1
                checks['handoffs']+=1
            # CHOOSE has spent an unresolved stone. REMOVE has not deleted its target yet.
            if s.phase==PLACE:
                for p in (1,-1):
                    assert s._get_reserve(p)==bank[p]-quiet[p]+4*cap[p]-empty[p]
                    assert s._get_on_board(p)==quiet[p]-4*cap[p]-cap[-p]+empty[p]
                checks['clean_states']+=1
        assert s.done and s.winner==g['winner'] and s.ply==g.get('plies',s.ply)
        assert s.max_chain==g.get('max_chain',s.max_chain) and s.total_captures==g.get('captures',s.total_captures)
        if s.term_reason==2:
            assert (s.winner==1)==(g['rb']+4*cap[1]-empty[1]>g['rw']+4*cap[-1]-empty[-1])
            checks['clock_verified']+=1
        checks['games']+=1
        checks['captures']+=sum(cap.values())
    return dict(checks)

if __name__=='__main__':
    totals()
    games=examples()
    checks=audit(games)
    print(checks)
    save(DATA/'audit_examples.json',checks,True)
