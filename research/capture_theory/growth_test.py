"""After matching the current balance, does the ability to add Q matter?"""
from base import *
from global_value import sample
from balance import inspect
from value_features import measure
import pandas as pd


def check11():
    rows=[]
    for gid,g in enumerate(load(TMP/'recent.json.gz')):
        if g['n']!=11 or g['rb']!=g['rw']:continue
        stamps={v['mark']:v for v in inspect(g,gid)}
        for v in stamps.values():
            if v['mark'] not in ['o4','o8','o12','m16']:continue
            s=replay(g,v['i'])
            v.update(measure(s))
            future=stamps.get(v['mark']+'_four',{})
            v.update({'after_'+col:future.get(col) for col in ('bQ','bR','wQ','wR')})
            rows.append(v)
    result=pd.DataFrame(rows)
    result['paper']=result.bR-result.wR+4*(result.bQ-result.wQ)
    result['future']=result.after_bR-result.after_wR+4*(result.after_bQ-result.after_wQ)
    result['growth']=result.bgrowth-result.wgrowth
    result.to_csv(DATA/'growth11.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    return result


def measure_group(t):
    side=np.sign(t.growth)
    finished=(side*(2*t.won-1)>0)
    d=np.sign((side*t.future).dropna().to_numpy())
    return dict(n=len(t),won=summarize(finished.tolist()),short=len(d),
                ahead=sum(d>0),even=sum(d==0),behind=sum(d<0),gap=paired(d,np.zeros(len(d))))


def run():
    df,_=sample()
    result={}
    for n,z in [(15,df[(df.n==15)&(df.it>200)]),(13,df[df.n==13]),(11,check11())]:
        result[n]={}
        for k in ['o4','o8','o12','m16']:
            t=z[(z.mark==k)&(z.paper==0)&(z.growth!=0)]
            r=measure_group(t)
            result[n][k]=dict(full=len(z[z.mark==k]),equal=len(z[(z.mark==k)&(z.paper==0)]),
                              pooled=r,black=measure_group(t[t.growth>0]),white=measure_group(t[t.growth<0]))
            print(n,k,r['n'],r['ahead'],r['even'],r['behind'],r['won']['k'],
                  np.round(r['gap']['ci'],3),np.round(r['won']['ci'],3))
    save(DATA/'growth_test.json',result,True)


if __name__=='__main__':run()
