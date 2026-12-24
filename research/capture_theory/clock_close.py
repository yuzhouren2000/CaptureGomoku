"""At one remaining white stone, relate the paired stock decisions to concrete proofs."""
from close_net import close, runset
from base import *
from finish import denials
import pandas as pd

def make_jobs():
    rows=load(DATA/'clockgrid.json.gz')
    entries=load(TMP/'cases.json')['stock']
    key={}
    for item in entries:
        s=replay(dict(n=15,rb=35,rw=24,moves=item['prefix']))
        d=denials(s)
        key[item['gid']]=dict(n=15,group='grid',prefix=item['prefix'],rw=24,possible=sorted(d),
                best=min(d,default=-1),h=len(holes(fours(s.board,s.n,-1))))
    for row in rows:
        j=row['job']
        if j['w']!=1: continue
        cc=[]
        for y in row['out']:
            cc.append(dict(key[y['gid']],rb=23+j['b'],gid=y['gid'],expected=y['move']))
        yield dict(it=j['it'],sims=j['sims'],orient=j['orient'],rows=cc)

def evaluate(data):
    out=[]
    for line in data:
        j=line['job']
        for x,y in zip(j['rows'],line['out']):
            assert x['expected']==y['sequence'][0]
            assert x['best']>=0 or not y['secure']
            out.append(dict(it=j['it'],gid=x['gid'],u=x['rb']-23,best=x['best'],h=x['h'],take=int(y['got']>0),
                     got=y['got'],first=y['sequence'][0],left=y['left'],secure=y['secure']))
    df=pd.DataFrame(out)
    result={}
    for (it,u),f in df.groupby(['it','u']):
        result[f'{it}-{u}']={int(k):dict(n=len(z),take=z['take'].sum(),secure=z['secure'].sum(),
            mean=z.got.mean()) for k,z in f.groupby('best')}
    print(df.groupby(['it','u'])[['take','secure']].sum())
    print(df.loc[(df.it==220) & (df.u==12)].groupby('best')[['take','secure']].sum())
    df.to_csv(DATA/'clock_close.csv',index=False)
    save(DATA/'clock_close_stats.json',result,True)
if __name__=='__main__':
    evaluate(runset('clock_close',make_jobs(),close))
