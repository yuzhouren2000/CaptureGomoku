"""Alternative stopping points within the actual seven. Fixed past, restricted final
placement, new tree from the resulting board. The prefixes are not optimized for stopping.
"""
from compute import *
from intervene import separate
from restraint import setup,setup9
from trap import trap
from ledger import profile

def prep():
    d=load(DATA/'seven.json');g=d['game']
    s=replay(g,113);start=s.total_captures
    choices=[]
    for i in range(113,129):
        if s.phase==PLACE:choices.append((i,s.clone()))
        s.step(g['moves'][i])
    assert len(choices)==8 and s.to_play==-1
    return choices

def stop_jobs():
    g=load(DATA/'seven.json')['game'];choices=prep()
    for i in [0,4]:yield dict(root=[j for j,s in choices[i:i+4]],game=g,sims=512)
def select(j):
    t=[replay(j['game'],i) for i in j['root']]
    allowed=[sorted(set(s.legal_actions())-capture_points(s)) for s in t]
    res=separate(t,allowed,220,j['sims'],orient=5)
    return [dict(i=i,action=m[1][0][0],top=m[1],evals=m[2]) for i,m in zip(j['root'],res)]
def compare_jobs():
    data=load(DATA/'seven.json')
    g=data['game'];d=load(DATA/'seven_residues.json.gz')
    rows=[]
    for row in load(DATA/'stop_choice.json.gz'):
        for x in row['out']:
            start=x['i']
            rows.append(dict(point='stop'+str(len(rows)),actions=g['moves'][113:start]+[x['action']]))
    rows.append(dict(point='actual',actions=g['moves'][113:129]))
    for i in [65,102,109]:
        rows.append(dict(point='alternative'+str(i),actions=d[i]['sequence']))
    assert len(rows)==12
    for it in [220,215]:
        for orient in [0,3,6]:
            for i in (0,4,8):
                yield dict(rows=rows[i:i+4],it=it,orient=orient,sims=2048)
def assess(j):
    g=load(DATA/'seven.json')['game']
    t=[];out=[]
    for q in j['rows']:
        s=replay(g,113);c=s.total_captures
        for a in q['actions']:s.step(a)
        assert s.to_play==-1 and not s.done
        t.append(s)
        out.append(dict(point=q['point'],candidate=coord(q['actions'][-1],15),count=s.total_captures-c,
           black=profile(s.board,15,1)[0],white=profile(s.board,15,-1)[0]))
    vals=search(t,j['it'],j['sims'],orient=j['orient'],top=4)
    for a,s,m in zip(out,t,vals):
        a.update(value=rate(s,m,1),reply=m[1],depth=m[3],evals=m[2])
    return out
def tactical_jobs():
    g=load(DATA/'defence.json.gz')['game']
    other=load(DATA/'restraint.json.gz')
    t=trap()
    force=other['loss'][0]; nine=other['asymmetric']
    for it in [215,220]:
        for sims in (128,1024):
            for n,cases in [
                (7,[('false',t,[]),('afterD4',t,[24]),('afterA4',t,[24,21]),('afterF4',t,[24,21,26])]),
                (7,[('seven',setup(),[]),('seven_lift',setup(),force[:1]),('seven_end',setup(),force[:3])]),
                (9,[('defence',dict(g,moves=g['moves'][:83]),[]),('nine',setup9(),[]),
                    ('nine_lift',setup9(),nine['line'][:1]),('nine_end',setup9(),nine['line'][:3])])]:
                yield dict(cases=cases,it=it,sims=sims,n=n)
def tactical(j):
    t=[]
    for tag,g,tail in j['cases']:
        s=replay(g)
        for a in tail:s.step(a)
        t.append(s)
    priors=d4(t,j['it'])
    results=search(t,j['it'],j['sims'],top=5)
    ans=[]
    for (tag,g,tail),s,(p,r,sd,_),m in zip(j['cases'],t,priors,results):
        ans.append(dict(key=tag,evals=m[2]+8,prior=p,raw= r if s.to_play==1 else 1-r,
              policy=label(s,int(np.argmax(p))),black=rate(s,m,1),sd=sd,top=m[1],choice=label(s,m[1][0][0])))
    return ans
if __name__=='__main__':
    for k in sys.argv[1:] or ['tactical','stop_choice','stop_values']:
        if k=='tactical':runset(k,tactical_jobs(),tactical)
        elif k=='stop_choice':runset(k,stop_jobs(),select)
        elif k=='stop_values':runset(k,compare_jobs(),assess)
        else:raise ValueError(k)
