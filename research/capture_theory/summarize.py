"""Tables used by the report. Explicit denominators and sampling units."""
from base import *
from patterns import get_table
import pandas as pd
def simple(v):
    return dict(k=int(np.sum(v)),n=len(v),rate=float(np.mean(v)) if len(v) else None)
def stats():
    g,t,pl,r,c,e=map(get_table,('games','turns','place','remove','choose','exchanges'))
    games=load(TMP/'recent.json.gz')
    for col in ('black','white','winner','remb','remw','turns','first','ft','stockb','stockw'):
        assert g[col].notna().all()
    assert g.stockw.sum()+g.stockb.sum()==0
    assert (g.winner.eq(1)==(g.rb+4*g.black>g.rw+4*g.white)).all()
    assert len(t)==g.turns.sum() and t.got.sum()==len(r)==len(e)
    assert len(pl)==len(t)+len(r)
    assert len(pl)+len(c)+len(r)==g.plies.sum()
    g['total']=g.black+g.white
    g['diff']=g.black-g.white
    g['start']=g.rb-g.rw
    g.to_csv(DATA/'game_stats.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    eq=g[g.rb==g.rw]; same15=eq[eq.n==15]
    archive=load(DATA/'archive.json')
    sel=[a for a in load(TMP/'examples.json.gz') if a['iteration']>=161]
    d=dict(actions=len(pl)+len(c)+len(r),placings=len(pl),turns=len(t),lines=len(c),removes=len(r),
           selections=len(sel),selected_mean=np.mean([a['captures'] for a in sel]),mean=g.total.mean(),
           stock_hits=int(g.stockb.sum()+g.stockw.sum()),selected7=sum(x['max_chain']==7 for x in sel),
           games=len(g),sum_res_lt_area=int((g.rb+g.rw<g.n*g.n).sum()))
    assert d['actions']==archive['plies']
    d['equal']={}
    for n,y in eq.groupby('n'):
        x=y[y.total>0]
        d['equal'][int(n)]=dict(n=len(y),reserve=[y.rb.min(),y.rb.max()],black=summarize(y.winner==1),
               no_score=simple(y.total==0),max_chain_y=simple(y.mc>=2),max_ge3=simple(y.mc>=3),
               max_ge4=simple(y.mc>=4),mean=y.total.mean(),median=y.total.median(),first_median=x.ft.median(),
               tie=simple(y['diff']==0),black_more=simple(y['diff']>0),white_more=simple(y['diff']<0),
               first_won=summarize(x['first']==x.winner),black_first=simple(x['first']==1),
               black_when_first_black=simple(x[x['first']==1].winner==1),
               black_when_first_white=simple(x[x['first']==-1].winner==1))
    d['15_delta']={int(k):dict(black=summarize(y.winner==1),total_mean=y.total.mean(),ties=simple(y['diff']==0))
                   for k,y in g[g.n==15].groupby('start')}
    d['15_fixed']={int(k):dict(black=summarize(y.winner==1),total_mean=y.total.mean(),ties=simple(y['diff']==0))
                   for k,y in same15.groupby('rb')}
    d['subsets']={}
    for name,ids in [('all',g.gid),('equal15',same15.gid),('finetune',g[g.it>=213].gid),
                     ('finetune_eq15',same15[same15.it>=213].gid)]:
        z=t[t.gid.isin(ids)&(t.v>0)]
        y=z[z.my>0]
        a=y[y.got>0]
        rr=r[r.gid.isin(ids)&(r.v>0)]
        ex=e[e.gid.isin(ids)&(e.v>0)]
        zz=rr.query('v==1 and free==0 and locks==0 and enemy>0 and can==1 and eligible<oppstones')
        cr=c[c.gid.isin(ids)&(c.v>0)]
        diff=cr[cr.dmin<cr.dmax]; risk=cr[cr.emin<cr.emax]
        quiet=y[(y.opp==1)&(y.got==0)]
        first=y[(y.cap+y.theirs==0)&(y.u>=6)&(y.v>=6)].groupby('gid').first()
        dx=dict(opportunities=len(y),take=simple(y.got>0),full_take=simple(y[y.full==1].got>0),
               mutual6=simple(y[(y.u>=6)&(y.v>=6)].got>0),
               first_mutual6=simple(first.got>0),
               take_u={int(k):simple(pts.got>0) for k,pts in y.groupby(y.u.clip(upper=8))},
               take_size={int(k):simple(pts.got>0) for k,pts in y.groupby(y.n)},
               both={int(k):simple(pts.got>0) for k,pts in y[y.opp>0].groupby(y[y.opp>0].u.clip(upper=8))},
               single_block=simple(quiet.left==0),hold_one_opp=simple(z.query('my==0 and opp==1').left==0),
               quiet_build_two=simple(z.query('my==0 and got==0 and u>=2').carry>=2),
               max_taken=simple(a.got==a.potential),many_max=simple(a[a.potential>=2].got==a[a.potential>=2].potential),
               cascade=simple(a.got>=2),max_reached=simple(y[y.potential>=2].got==y[y.potential>=2].potential),
               count_gt1=simple(y.potential>=2),pool8=simple(z.potential==8),
               take_when2={int(k):simple(yy.got>0) for k,yy in y[y.u==2].groupby(y[y.u==2].v.clip(upper=7))},
               refill=simple(rr['same']),replace_no_chain=simple(rr[rr.more==0]['same']),
               refill_chain=simple(rr[rr.more==1]['same']),reuse_fifth=simple(rr.reuse),
               immediate_opened=simple(rr.new>0),open_opportunity=simple(rr.enemy>0),
               refill_u1=simple(rr[rr.v==1]['same']),refill_vplus=simple(rr[rr.v>1]['same']),
               only_unlock=simple(rr.query('free==0 and locks>0').more),follow_locked=simple(rr[rr.more==1].unlock),
               choose_max=simple(diff.depth==diff.dmax),choose_lowrisk=simple(risk.exposed==risk.emin),
               choose_size=len(cr),
               essential=simple(ex.opplost),essential_random=(ex.mandatory/ex.oppn).mean(),
               save_q=simple(ex.ownlost==1),ownloss=Counter(ex.ownlost),q_growth=simple(ex[ex.growth>=0].growth),
               safe_one=simple(zz.secure),safe_then_win=simple(zz[zz.secure==1].won),
               suppress_only=simple(zz[zz.pending==1].secure),missed=[[int(v.gid),int(v.i)] for v in zz[zz.secure==0].itertuples()])
        d['subsets'][name]=dx
    d['capacity_vs_taken']={int(k):Counter(s.got) for k,s in t.groupby('potential')}
    d['preterminal_nonzero']=simple(t[t.v==0].got>0)
    for q in ('all','equal15','finetune_eq15'):
        print(q,{k:d['subsets'][q][k] for k in ('take','refill','mutual6','first_mutual6','max_taken','safe_one')})
    save(DATA/'stats.json',d,True)
def opening():
    raw=load(DATA/'open.json.gz'); confirms=load(DATA/'confirm.json.gz')
    out=[]
    for group in raw:
        j=group['job'];n=j['n']
        for x in group['out']:
            row=dict(n=n,black=x['b'],white=x['w'],it=j['it'],first=coord(x['move'],n) if 'move' in x else '-',
                     root_raw=x['p0'],search=x['score'],reply=coord(x['top'][0][0],n),visits=x['top'][0][1])
            if 'move' in x:
                r=[z['score'] for item in confirms if item['job']['n']==n and item['job']['r']==x['b'] and item['job']['it']==j['it']
                      for z in item['out'] if z['move']==x['move']]
                if r:
                    assert len(r)==3
                    row.update(mean2048=np.mean(r),lo2048=min(r),hi2048=max(r))
            out.append(row)
    pd.DataFrame(out).to_csv(DATA/'openings.csv',index=False)
def stocks():
    raw=load(DATA/'stock.json.gz')
    df=pd.DataFrame(r for d in raw for r in d['out'])
    out={}
    for it,z in df.groupby('it'):
        out[str(it)]={int(k):dict(take=summarize(g['take']),prior=g.prior.mean(),mass=g.mass.mean(),
             p0=g.value.mean(),score=g.score.mean()) for k,g in z.groupby('stock')}
    tab=df.pivot_table(index='gid',columns=['it','stock'],values='take')
    out['agreement']={int(k):simple(tab[(215,k)]==tab[(220,k)]) for k in df.stock.unique()}
    for it in (215,220):
        out[str(it)]['change_2_to_4']=paired(tab[(it,2)].values,tab[(it,4)].values)
        out[str(it)]['change_3_to_4']=paired(tab[(it,3)].values,tab[(it,4)].values)
    df.to_csv(DATA/'stock.csv',index=False)
    save(DATA/'stock_stats.json',out,True)
def main():
    stats();opening();stocks()
if __name__=='__main__':main()
