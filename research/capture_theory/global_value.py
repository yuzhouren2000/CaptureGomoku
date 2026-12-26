"""Out-of-time and cross-size checks of the proposed measurements. See global_plan.md."""
from base import *
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

SIMPLE=['R','Q','M','H']
ALL=SIMPLE+['T','exposed','vulnerable','unblocked','fork','growth','ready','two',
            'cross','robust','prepare','pairs']
MARKS=['o4','o8','o12','m16','r8','r4','r1','p8','p24']


def sample():
    x=pd.read_csv(DATA/'balance.csv.gz')
    f=pd.read_csv(DATA/'value_features.csv.gz')
    df=x[x.mark!='end'].merge(f,on=['gid','mark','bQ','wQ','bR','wR'],validate='1:1')
    assert len(df)==len(f)==len(x[x.mark!='end'])
    for k in ALL:df[k]=df['b'+k]-df['w'+k]
    df['paper']=df.R+4*df.Q
    df['now']=df.R+4*df.M
    df['future']=df.after_bR-df.after_wR+4*(df.after_bQ-df.after_wQ)
    for key in ['b','w']:
        # Four more handovers imply at most four new ordinary stones.
        r=df[key+'R']
        c=(df['after_'+key+'R']-r+4)/4
        k=c+df['after_'+key+'Q']
        q=df[key+'Q']
        t=df[key+'T']
        valid=k.notna()
        assert (c[valid]%1==0).all()
        need=(k-q).clip(lower=0)+(k-t).clip(lower=0)
        assert (need[valid]<=4).all()
        bound=np.minimum(q+4,(q+t+4)//2)
        other='b' if key=='w' else 'w'
        on_board=df.bank-df[other+'cashed']-r
        material=(on_board+4)//4
        assert (k[valid]<=material[valid]).all()
        df[key+'simple']=np.minimum(q+4,material)
        df[key+'joint']=np.minimum(bound,material)
        df[key+'bound']=bound
        df[key+'use']=k
    df['ceiling']=df.R+4*(df.bbound-df.wbound)
    return df,x[x.mark=='end']


def estimate(train,test,cols):
    mu=train[cols].mean().to_numpy()
    std=train[cols].std().to_numpy()
    std[std<1e-8]=1
    m=LogisticRegression(C=1,max_iter=1000)
    m.fit((train[cols].to_numpy()-mu)/std,train.won)
    return m.predict_proba((test[cols].to_numpy()-mu)/std)[:,1]


def compare(df,mark,target):
    a=df[df.mark==mark]
    train=a[(a.n==15)&(a.it<=200)]
    test=a[(a.n==target)&((a.it>200)|(target==13))]
    assert not set(train.gid)&set(test.gid)
    y=test.won.to_numpy()
    p=train.won.mean()
    auc=lambda v:roc_auc_score(y,v)
    record=dict(n=len(test),train=len(train),base=y.mean(),
                auc={c:auc(test[c]) for c in ('R','Q','H','paper','now','T','ceiling')})
    record['groups']={}
    for c in ('paper','now'):
        for name,mask in [('ahead',test[c]>0),('even',test[c]==0),('behind',test[c]<0)]:
            record['groups'][c+'_'+name]=summarize(y[mask].tolist())
    for kind,cols in [('basic',SIMPLE),('all',ALL)]:
        pred=estimate(train,test,cols)
        record[kind]=dict(auc=auc(pred),brier=np.mean((pred-y)**2),
                   baseline_brier=np.mean((p-y)**2),
                   gain=paired((p-y)**2,(pred-y)**2,it=3000),
                   confidence=int(np.sum((pred>=.65)|(pred<=.35))))
    # The target here is the sign of the later balance, not the game outcome.
    keep=test[test.future.notna()]
    short=keep[keep.future!=0]
    record['four']=dict(n=len(keep),nonzero=len(short),ties=len(keep)-len(short),
        auc={c:roc_auc_score(short.future>0,short[c]) for c in
             ('R','paper','now','T','ceiling')} if short.future.nunique()>1 and
             short.future.min()<0<short.future.max() else {})
    print(target,mark,len(test),'auc',*[round(v,3) for v in record['auc'].values()],
        'fit',*[round(record[k]['auc'],3) for k in ('basic','all')],
        'short',len(short),*[round(v,3) for v in record['four']['auc'].values()])
    return record


def totals(df):
    ans={}
    for key in ['built','cashed','waste','broken','Q']:
        ans[key]=sum(df[p+key].sum() for p in ['b','w'])
    assert ans['built']==sum(v for k,v in ans.items() if k!='built')
    ans['n']=len(df)
    return ans


def run():
    df,d=sample()
    main=df[(df.n==15)&(df.it>200)]
    fixed=main[main.future.notna()]
    info=dict(n=len(fixed),sides=2*len(fixed),
        tighter=sum((fixed[k+'bound']<fixed[k+'Q']+4).sum() for k in ['b','w']),
        reached=sum((fixed[k+'bound']==fixed[k+'use']).sum() for k in ['b','w']),
        tighter_than_material_and_q=sum((fixed[k+'joint']<fixed[k+'simple']).sum() for k in ['b','w']),
        reached_joint=sum((fixed[k+'joint']==fixed[k+'use']).sum() for k in ['b','w']))
    out=dict(ledger={n:totals(d[d.n==n]) for n in (13,15)},four_bound=info,
             evaluation={n:{m:compare(df,m,n) for m in MARKS} for n in (15,13)})
    print(out['ledger'],info)
    save(DATA/'global_value.json',out,True)


if __name__=='__main__':run()
