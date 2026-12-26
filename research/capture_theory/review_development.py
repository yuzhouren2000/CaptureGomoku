"""Deeper, unrestricted rechecks for the examples highlighted in the article."""
from compute import *
# Each line probes a position and its candidate children, not an opening book.
SPOTS=[
(4541,10,'H10 E10'),(5879,7,'O11 K12'),(3876,16,'H8 M3'),(6093,17,'A10 F10 G11'),
(3700,23,'B2 J10'),(52,20,'D4 G8'),(4453,43,'E8 D7'),(3624,20,'H4 F11'),
(5125,29,'F2 J2'),(6821,5,'F3 H11 D11 G10'),(6821,15,'H6 E8'),(6821,16,'F6 I6 D6'),
(6821,25,'H8 E10'),(2362,33,'I7 L7'),(2095,27,'D4 M5'),(1631,48,'K15 F14'),(2352,68,'O8 F11'),
(6821,18,'F8 I5'),(6821,20,'F7 E8'),(6821,23,'E8 H8'),(6821,28,'H11 I11')]
def groups():
    gs=load(TMP/'recent.json.gz')
    for i,(gid,k,pts) in enumerate(SPOTS):
        g=gs[gid]
        for it in (215,220):
            yield dict(it=it,gid=gid,k=k,n=15,rb=g['rb'],rw=g['rw'],moves=g['moves'][:k],
                    sims=512,orient=i%8,points=pts.split())
def probe(j):
    s=replay(j)
    pts=[None]+j['points']
    ss=[s]+[advance(s,idx(a,15)) for a in j['points']]
    rows=search(ss,j['it'],j['sims'],j['orient'],top=3)
    return [dict(pt=a,value=rate(t,r,s.to_play),evals=r[2],leaders=r[1]) for t,a,r in zip(ss,pts,rows)]
def report(result):
    for b in result:
        j=b['job'];z=b['out']
        print(j['gid'],j['k'],j['it'],coord(z[0]['leaders'][0][0],15),
             ' '.join((e['pt'] or 'root')+'='+str(round(e['value']*100,2)) for e in z))
if __name__=='__main__':
    if 'run' in sys.argv:
        result=runset('development_depth',groups(),probe)
    else: result=load(DATA/'development_depth.json.gz')
    report(result)
