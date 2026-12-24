"""Download public v4 assets only and check fixed GitHub release digests before reading."""
from base import *
from concurrent.futures import ThreadPoolExecutor
import os, time

BASE_URL='https://github.com/yuzhouren2000/CaptureGomoku/releases/download/run-main_v4/'
ASSETS = {
'best.pt':(12141171,'eeb5757257195e4e4d6b5eb1e68a9eb33d13440f07c1f16c8d90b29c19a88113'),
'latest.pt':(48577739,'3898a1c16dcc302aff30f74a666968718cace19494e64bfac36361414fe942f5'),
'replay_recent.tar.gz':(223920528,'dde4b267852e049db2b60bbfb90479cc90eb63c045c58333efd0b559853bc132'),
'anchor_iter_0215.pt':(12142779,'c5a9edcc171d7d8c00f56503b0f875243addd23a4ee817aa34f6117b5a099517')}
def get(name, threads=4):
    size,check=ASSETS[name]
    out=TMP/name
    if out.exists() and digest(out)==check: return out
    chunk=2**20
    def part(i):
        lo=i*chunk; hi=min(lo+chunk,size)-1
        dest=TMP/f'{name}.part{i}'
        if dest.exists() and dest.stat().st_size==hi-lo+1: return dest
        for trial in range(5):
            cmd=['curl','-fsSL','--connect-timeout','12','--max-time','50','--range',f'{lo}-{hi}',BASE_URL+name,'-o',str(dest)]
            if not subprocess.run(cmd).returncode and dest.stat().st_size==hi-lo+1: return dest
            time.sleep(1+trial)
        raise RuntimeError(f'{name} chunk {i} failed. Re-run to continue.')
    tmp=TMP/(name+'.complete')
    with ThreadPoolExecutor(threads) as pool, tmp.open('wb') as f:
        parts=[]
        for i,d in enumerate(pool.map(part,range(math.ceil(size/chunk)))):
            f.write(d.read_bytes())
            parts.append(d)
            if i%20==0: print(name,i,len(range(math.ceil(size/chunk))),flush=True)
    assert digest(tmp)==check, name
    tmp.replace(out)
    for d in parts: d.unlink()
    print('verified',name,check,flush=True)
    return out
if __name__=='__main__':
    for name in sys.argv[1:] or ASSETS: get(name)
