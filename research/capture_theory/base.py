"""Shared, read-only analysis helpers. Run from the repository root."""
from pathlib import Path
import sys, subprocess, json, functools, math, gzip, hashlib, random
from collections import Counter, defaultdict
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from capture_gomoku.game_py import (CaptureGomokuState as State, BLACK, WHITE, EMPTY,
    PHASE_PLACE as PLACE, PHASE_CHOOSE_LINE as CHOOSE, PHASE_REMOVE as REMOVE,
    AXES, LINE_D4_PERM, d4_transform_coord, d4_transform_policy)
DATA = HERE / 'data'
TMP = ROOT / 'runs' / 'capture_theory'
DATA.mkdir(exist_ok=True)
TMP.mkdir(exist_ok=True, parents=True)
MAIN = 'c6aff581f2d819d0e73722d34e1f47b11a22e6f1'
LOG = '36115656cf897dcf13b7c833464ad0e8a17490f6'
PAGE = 'e626798b7db8403ea9b55ba07356b1aefbbd6c8b'
def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)
def obj(x):
    if isinstance(x, (np.ndarray,)): return x.tolist()
    if isinstance(x, (np.generic,)): return x.item()
    if isinstance(x, (set, frozenset)): return sorted(x)
    raise TypeError(repr(x)[:100])
def load(p):
    op = gzip.open if str(p).endswith('.gz') else open
    with op(p, 'rt', encoding='utf8') as f: return json.load(f)
def save(p, data, pretty=False):
    op = gzip.open if str(p).endswith('.gz') else open
    with op(p, 'wt', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, default=obj,
                  **({'indent':2} if pretty else {'separators':(',',':')}))
        f.write('\n')
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''): h.update(chunk)
    return h.hexdigest()
def coord(a,n):
    return chr(65+a%n)+str(a//n+1)
def idx(label,n):
    return ord(label[0].upper())-65+n*(int(label[1:])-1)
def axis_line(a, anchor, n):
    ax,o = divmod(a-n*n,5)
    dr,dc=AXES[ax]
    return tuple(anchor+(k-o)*(n*dr+dc) for k in range(5))
def label(st,a):
    if st.phase==CHOOSE:
        row=axis_line(a,st.last_place_idx,st.n)
        return '收'+coord(row[0],st.n)+'–'+coord(row[-1],st.n)
    return ('提' if st.phase==REMOVE else '')+coord(a,st.n)
def side(s, me=None):
    return (s.reserve_black,s.reserve_white) if (s.to_play if me is None else me)==1 else (s.reserve_white,s.reserve_black)
def advance(s,a):
    t=s.clone()
    t.step(int(a))
    return t
def replay(g, stop=None, typ=State):
    s=typ(g['n'],g['rb'],g['rw'])
    for a in g['moves'][:stop]: s.step(int(a))
    return s
def seq(g,typ=State):
    s=typ(g['n'],g['rb'],g['rw'])
    for i,a in enumerate(g['moves']):
        yield i,s,a
        s.step(a)
def state_dict(s):
    return {k:getattr(s,k) for k in State.__slots__}
def restore(d):
    s=State.__new__(State)
    for key in State.__slots__: setattr(s,key,d[key])
    return s
def cppgame(s):
    from capture_gomoku._capture_gomoku_cpp import CppGame
    if isinstance(s,CppGame): return s
    return CppGame.from_state(*(getattr(s,k) for k in State.__slots__))
def wilson(w,n,z=1.95996398454):
    if n==0: return [None,None]
    v=w/n
    e=z*math.sqrt(v*(1-v)/n+z*z/(4*n*n))
    return [(v+z*z/(2*n)+a*e)/(1+z*z/n) for a in (-1,1)]
def summarize(flags):
    w,n=int(sum(flags)),len(flags)
    return {'k':w,'n':n,'p':w/n if n else None,'ci':wilson(w,n)}
def paired(a,b,seed=20261224,it=8000):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    d=a-b; n=len(d)
    if not n: return {'n':0}
    rng=np.random.default_rng(seed)
    bs=np.concatenate([rng.choice(d,(min(128,it-i),n)).mean(axis=1) for i in range(0,it,128)])
    return dict(n=n,a=a.mean(),b=b.mean(),delta=d.mean(),ci=np.quantile(bs,[.025,.975]),
                positive=(d>0).sum(),negative=(d<0).sum(),tied=(d==0).sum())
@functools.lru_cache(None)
def windows(n):
    return tuple(tuple((r+k*dr)*n+c+k*dc for k in range(5))
         for dr,dc in AXES for r in range(n) for c in range(n)
         if 0<=r+4*dr<n and 0<=c+4*dc<n)
@functools.lru_cache(None)
def winarr(n): return np.array(windows(n),dtype=np.int32)
@functools.lru_cache(None)
def bycell(n):
    return tuple(tuple(w for w in windows(n) if a in w) for a in range(n*n))
@functools.lru_cache(None)
def masks(n):
    return tuple(sum(1<<i for i in w) for w in windows(n))
def bitset(board, who):
    return sum(1<<i for i,x in enumerate(board) if x==who)
def bits(bitboard):
    while bitboard:
        x=bitboard & -bitboard
        yield x.bit_length()-1
        bitboard^=x
def fours(board,n,who):
    """(old-four bitmask, gap, currently playable, window id)."""
    b=bitset(board,who)
    return [(u,(w^u).bit_length()-1,not board[(w^u).bit_length()-1],j)
        for j,w in enumerate(masks(n)) if (u:=w&b).bit_count()==4]
def holes(F):
    return {h for _,h,ok,_ in F if ok}
def pack(F, started=False, first=None):
    """Longest disjoint-support sequence, with optional specified opening window."""
    free={u:j for u,h,ok,j in F if ok}
    cards={u:j for u,h,ok,j in F}
    def best(tail):
        sol=()
        for i,(u,j) in enumerate(tail):
            if len(tail)-i<=len(sol): break
            cand=(j,)+best([p for p in tail[i+1:] if not p[0]&u])
            if len(cand)>len(sol): sol=cand
        return sol
    if started: return best(list(cards.items()))
    firsts=free.items() if first is None else [(u,j) for u,h,ok,j in F if j==first and ok]
    return max(((j,)+best([(v,k) for v,k in cards.items() if not u&v]) for u,j in firsts),
               key=len,default=())
def capture_points(st):
    return holes(fours(st.board,st.n,st.to_play))
def actual_line(s, actions):
    """Return window ID given a PLACE followed by optional CHOOSE."""
    a=actions[0]
    after=advance(s,a)
    if after.phase==CHOOSE:
        w=axis_line(actions[1],a,s.n)
    elif after.total_captures==s.total_captures+1:
        w=next(w for w in bycell(s.n)[a] if all(x==a or s.board[x]==s.to_play for x in w))
    else:
        return None
    return windows(s.n).index(w)
def canonical(board,n):
    b=np.array(board,dtype=np.int8).reshape(n,n)
    return min(np.rot90(a,t).tobytes() for a in [b,b[:,::-1]] for t in range(4))
