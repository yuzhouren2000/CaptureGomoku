"""Offline exercises. Each answer is certified geometrically, independent of the neural label."""
from base import *
from twoturns import graph
def drills():
    raw=load(DATA/'suite.json.gz')
    net=load(DATA/'suite_search.json.gz')
    lookup={(g['job']['it'],r['key']):r for g in net for r in g['out']}
    groups=defaultdict(list)
    for item in raw['cases']:
        if item['name'] in ('motif','natural'):continue
        g=item['game'];s=replay(g)
        assert side(s)==(2,2) and s.to_play==1 and not capture_points(s) and not fours(s.board,s.n,-1)
        G=graph(s,1); good=[a for a in sorted(G) if len(G[a])>1]
        assert good==([] if item['answer']<0 else [item['answer']])
        key=item['key']
        net_data=[]
        for it in [220,215]:
            r=lookup[it,key]
            top=r['512']['top'][0][0] if '512' in r else None
            if good: assert top==good[0]
            net_data.append(dict(it=it,policy=r['best'],prior=round(r['prior'],5),
                 value=round(r['raw'],5),top=top))
        groups[item['name']].append(dict(key=key,kind=item['name'],moves=g['moves'],answer=item['answer'],
                   graph={str(k):sorted(v) for k,v in G.items()},net=net_data))
    rng=random.Random(302612)
    cases=[]
    for rows in groups.values():
        assert len(rows)==64
        rng.shuffle(rows)
    for k in range(64):
        batch=[group[k] for group in groups.values()]
        rng.shuffle(batch); cases.extend(batch)
    assert len(cases)==320
    return cases

def advanced():
    raw=load(DATA/'third_composed.json.gz')['positions']
    net={}
    path=DATA/'third_net.json.gz'
    if path.exists():
        net={r['gid']:r for row in load(path) for r in row['out'] if r['gid']<0 and r['it']==220}
        assert len(net)==len(raw)
    cases=[]
    for row in raw:
        ans=row['move'];sol=row['wins'][str(ans)]
        replies={}
        quick=sol.get('quick',{})
        for y in replay(row).legal_actions():
            if y==ans:continue
            if str(y) in sol['late']:
                seq=sol['late'][str(y)]
                a,b=map(int,seq['finish'])
                replies[y]=[seq['z'],a,b]
            else:
                line=next(v for k,v in quick.items() if int(k)!=y)
                assert line[-2]==-1
                replies[y]=[-1,line[0],line[-1]]
        assert len(replies)==58 and len(row['defend'])==58
        code=row['gid']
        info=None
        if code in net:
            v=net[code]
            assert v['winner']==[ans]
            info=dict(policy=v['best'],prior=round(v['prior'],5),top=v['512']['move'])
        cases.append(dict(key='advanced-'+str(-code),kind=row['tag'],moves=row['moves'],answer=ans,
                          counter={x:v['y'] for x,v in row['defend'].items()},responses=replies,net=info,
                          threat=next((int(a) for a in quick),-1)))
    random.Random(90422).shuffle(cases)
    return cases
if __name__=='__main__':
    d=drills()
    print(len(d),[a['key'] for a in d[:7]],len(advanced()))
