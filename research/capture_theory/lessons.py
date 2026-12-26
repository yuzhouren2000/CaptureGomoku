"""Build the teaching lines from actual moves, checked alternative sequences and
proofs. The reader displays recorded positions only. It never simulates a rule.
"""
from base import *
from ledger import profile
from twoturns import graph
from finish import denials
from patterns import cuts
import csv
def names(xs,n):return '、'.join(coord(a,n) for a in sorted(xs))

def snap(s,desc='起点',a=-1,removed=(),picked=(),add=-1):
    flags=[s.reserve_black,s.reserve_white,s.on_board_black,s.on_board_white]
    info=[];markers=[]
    for p in (1,-1):
        F=fours(s.board,s.n,p) if s.phase!=CHOOSE else []
        h=sorted(holes(F))
        m=min(len(pack(F)),s.total_stones(-p)) if s._get_reserve(p) and not s.done else 0
        info.append([len(h),m,len(pack(F,True))])
        markers.append(h)
    grow=[sorted(profile(s.board,s.n,p)[2]) for p in (1,-1)] if s.phase==PLACE and not s.done else None
    return dict(p=s.to_play,ph=s.phase,z=int(s.is_bonus_move),done=int(s.done),winner=s.winner,grow=grow,
       reason=s.term_reason,ply=s.ply,c=s.total_captures,t=s.chain_length,s=flags,
       board=''.join('.bw'[i] for i in s.board),info=info,h=markers,
       a=a,name=desc,gone=list(removed),line=list(picked),mark=add)

def step(s,a):
    old=s.board.copy();p=s.to_play;ph=s.phase
    n=s.n;desc=('黑' if p==1 else '白')+('落 ' if ph==PLACE else '')+label(s,a)
    if ph==CHOOSE:
        chosen=axis_line(a,s.last_place_idx,n)
    else:chosen=[]
    last=a if ph==PLACE else s.last_place_idx
    c=s.total_captures
    s.step(a)
    if s.total_captures>c and ph==PLACE:
        chosen,=[w for w in bycell(n)[a] if all(x==a or old[x]==p for x in w)]
        desc+=' 收五'
    gone=[i for i,v in enumerate(old) if v and not s.board[i]]
    if chosen:
        assert set(gone)==set(chosen) or set(gone)==set(chosen)-{a}
    return snap(s,desc,a,gone,chosen,last if ph!=REMOVE else -1)

def parse(moves,n):
    if isinstance(moves,str):return [idx(a,n) for a in moves.split()]
    return list(moves)

def marks(focus='',other='',rays='',warn=''):
    return dict(focus=focus.split(),other=other.split(),rays=rays.split(),warn=warn.split())
def mark_check(mark,n):
    for k,q in mark.items():
        for part in q:
            for cell in part.split('-'):
                assert coord(idx(cell,n),n)==cell and 0<=idx(cell,n)<n*n, (mark,cell,n)
    return mark

def course():
    gs=load(TMP/'recent.json.gz')
    studies=load(DATA/'studies.json');sev=load(DATA/'seven.json')
    rest=load(DATA/'restraint.json.gz');trap=load(DATA/'trap.json.gz')
    df=load(DATA/'defence.json.gz')
    cases={(x['gid'],x['i']):x for x in load(DATA/'finish.json.gz')}
    games={};lessons=[];current=None
    def new(code,part,title,heading,body,fact,grade='规则证明'):
        nonlocal current
        current=dict(id=code,part=part,title=title,heading=heading,body=body,fact=fact,grade=grade,routes=[])
        lessons.append(current)
    def line(label1,record,moves,notes=None,labels=None,start=None,source=None,full=True):
        manual=type(record)!=int
        g=record if manual else gs[record]
        n=g['n']; code=(source or current['id']) if manual else g['key']
        if start is None:start=len(g['moves'])
        if code not in games:
            root=State(n,g['rb'],g['rw'])
            frames=[snap(root,'空盘')]
            for a in g['moves']:
                frames.append(step(root,a))
            info={k:g[k] for k in ('n','rb','rw','moves')}
            info.update(name=code,real=not manual,it=g.get('iteration'),frames=frames,
                        winner=root.winner,done=root.done,allowFull=bool(full and not manual))
            games[code]=info
        ref=games[code]
        assert ref['moves']==g['moves'] and (ref['rb'],ref['rw'])==(g['rb'],g['rw'])
        s=replay(g,start)
        if isinstance(moves,int):moves=g['moves'][start:start+moves]
        moves=parse(moves,n)
        frames=[snap(s)]
        for a in moves:frames.append(step(s,a))
        frames[0]['name']='局面' if start else '空盘'
        if labels is None:labels={}
        for k,m in labels.items():
            assert 0<=k<len(frames),(current['id'],k,len(frames))
            frames[k]['art']=mark_check(m,n)
        if isinstance(notes,list):notes={i:t for i,t in enumerate(notes) if t}
        for k,note in (notes or {}).items():
            assert 0<=k<len(frames),(current['id'],k,len(frames))
            frames[k]['note']=note
        if not manual and moves==g['moves'][start:start+len(moves)]:
            assert frames[-1]['board']==ref['frames'][start+len(moves)]['board']
        current['routes'].append(dict(name=label1,game=code,start=start,moves=moves,frames=frames))
        return s

    new('wait','收与不收','有五不收','白有两头可收，为什么两头都输？',
        '双方各带 13 子。现在白手里有 2 子，黑只剩 1 子。白的横四还压着黑的三条竖线。白只要保留这道封锁，黑就无处补充手子。',
        '26 个合法落点中，24 个不成五的点全赢。A4、F4 全输。验证覆盖 744 种白提子与奖励落子组合。')
    v=rest['game']
    first=marks('A4 F4','B4 D4 E4','B4-E4','B2-B6 D2-D6 E2-E6')
    s=line('白先等一手',v,'G4 C1 F1',[
        '先数黑棋。黑的三组四子都被白子挡着。白现在不动横四，黑下一手就没有成五点。',
        '白走 G4，不成五。白还留 1 子，三道封锁都在。G4 只是 24 个胜点之一。',
        '黑无论落在哪里，都得用掉最后一子。这里举 C1 为例。耗尽的判定要等到黑再次接手。',
        '白下 F1 并交手。黑轮到落子时无子可落，白胜。'],{0:first,1:marks('','B4 D4 E4','','B2-B6 D2-D6 E2-E6')})
    assert s.done and s.winner==-1
    loss=next(a for a in rest['loss'] if a[:3]==parse('A4 B2 D4',7))
    s=line('白立即收五',v,loss,[
        '用 A4 收，和用 F4 一样，都要拿走 B4、C4、D4、E4。这四颗旧子一直在替白防守。',
        '收五后，白手里从 2 变成 6。代价是同时给黑放出 B4、D4、E4 三个成五点。',
        '白提 B2，拆掉其中一组。三组黑子互不重叠，所以一颗提子最多拆一组。',
        '白的奖励着又堵住 D4。黑仍可从 E4 起收。被白堵住的 D4 其实还是下一条线的开关。',
        '黑用最后一子收 E 列，手子变成 5。接下来黑有权提任意一颗白子。',
        '黑提 D4，第二条线打开。白刚走的奖励着没有挡住连收。',
        '黑再落 D4，收掉 D 列，手子达到 9。白的两条赢法在收走自己的横四时已经消失。',
        '黑再提 A3。其他白提法对应的黑应法略有不同，证明文件逐个列出。',
        '黑在 D4 收尾后手子 8 比 5。固定黑的防守方法后，已验证白余下五次落子都不能再收。手子多本身还不足以判胜。'],
        {0:first,1:marks('','B4 D4 E4','','B2-B6 D2-D6 E2-E6'),2:marks('','D4 E4'),3:marks('','E4'),5:marks('','D4')})
    assert side(s)==(5,8) and s.to_play==-1

    new('capital','连收结构','两头只够一收','数缺口，也要数四颗旧子',
        '一个成五点是一处现在能收的位置。一组旧子是收五时要拿走的四颗原有棋子。这两个数回答不同的问题。',
        'B5 和 G5 指向同一组 C5、D5、E5、F5。两个成五点抵抗单次封堵，却只能收一次。')
    for x in ['B5','G5']:
        s=line('从 '+x+' 收',studies['ends']['game'],x+' A1 A1',[
            '黑有两个成五点。如果白只能下一手普通棋，两个点挡不完。但兑现其中一个会发生什么？',
            '成五后连新子带旧子一起收走。另一头还空着，可它背后的四颗旧子已经不在了。',
            '提 A1 只是一个合法示范。这里再怎么提，也变不出第二组旧子。',
            '奖励着补回 A1，交给白走。黑手子从 6 变成 9，比直接走一手普通棋多了 4 子。'],
            {0:marks('B5 G5','','C5-F5')})
        assert s.total_captures==1

    new('cross','连收结构','一处能收两次','同一个 E5，为什么可以连下两次？',
        '横竖两条线共用的是空点 E5，不共用旧子。新放的第五子会跟着整条五连回到手里，E5 随即又空出来。',
        '可重复使用的是落点。两条要连续收的线，不能共用已经消失的旧子。')
    c=studies['cross']
    s=line('先横后竖',c['game'],c['line'],[
        '黑只有一个成五点。横向四颗、纵向四颗，彼此没有重叠。',
        '黑下 E5，同时接成两条五连。规则只让黑选择一条收走。这时手子暂时少了 1。',
        '先收 C5 到 G5。中心又空，纵向的四颗原子还在，黑手里现在有 10 子。',
        '黑提 A1，得到一次奖励落子。想继续收，可以再用 E5。',
        '黑第二次下 E5，竖线也收走。两次都用了同一个第五子的位置。',
        '照例再提一颗白子。此时盘上已经没有黑子，连收结束。',
        '奖励着放到 A3。黑一回合收两条，手子净增 7。'],{0:marks('E5','','C5-G5 E3-E7'),2:marks('E5','','E3-E7'),3:marks('E5')})
    assert s.total_captures==2

    new('unlock','连收结构','提子开路','明明只看见一条线，第二条在哪里？',
        '先找一条现在能收的线，再找四颗不相交的旧子。下一组即使被一颗敌子堵着，也可以用上一次的提子权把门打开。',
        '只剩一个成五点不能说明只能收一次。一旦开始连收，提子可以逐条清除后续的阻挡。')
    e=studies['blocked']
    s=line('提 F7 开路',e['game'],e['line'],[
        'C3 现在可收。第 7 行的缺口 F7 上有白子，暂时不能落黑子。',
        '先从 C3 收走第 3 行的五连。第 7 行四颗黑子都保留着。',
        '提 F7。黑仍有行动权，白没机会把 F7 补回去。',
        '黑落 F7，再收一条。第二次用的旧子与第一次完全不同。',
        '黑提 B8，取得下一次奖励落子。',
        '黑在 B8 落子交手，两次收五和两次提子都在同一回合。'],{0:marks('C3','F7','A3-E3 D7-H7'),1:marks('','F7','D7-H7'),2:marks('F7','','D7-H7')})
    assert s.total_captures==2
    line('提别处就断了',e['game'],'C3 A1 A1',{
        0:'同一个局面，这次第一收之后不提 F7。',1:'黑提子之前，应先检查下一组四子缺哪一格。',2:'A1 被提走了，F7 仍由白占。当回合已经没有新的黑方成五点。',3:'黑补 A1，交手。第 7 行的四颗子还在，以后如果另有起点，仍有可能利用。'},
        {0:marks('C3','F7'),2:marks('','F7','D7-H7')})

    new('entry','连收结构','一收变五收','现在只能收一条，怎样保证下回合能收五条？',
        '九路，黑走。B、C、D、E 列分别有一组被堵的黑四。第 4 行看似有两处能收，可从哪一头开始，都会把这四组各拆掉一颗。',
        '41 个不成五的着法，每手都试了白的 42 种应法。只有 F9 把保底连收数提高到五。题目只比较下回合能收几条，不主张 F9 是唯一赢法。')
    x=load(DATA/'entry.json.gz')
    first=marks('F9','A4 F4','B1-B5 C3-C7 D1-D5 E2-E6','B4-E4')
    s=line('先补 F9',x['game'],x['demo'],[
        '四列的缺口是 B3、C6、D3、E5，都有白子。要保住这四组，需要找一条不用它们就能启动的新线。看第 9 行。',
        '黑 F9。C9、H9 现在都能启动一串五收。白没有成五点，只能选一处挡。',
        '白占 C9，黑就从另一头 H9 开始。若白挡 H9，黑就用 C9。',
        'H9 收回横线。四列原料全在。现在 A4、F4 也能收，但收了反而接不下去。',
        '提 B3，把第一列的缺口打开。',
        '再落 B3，第二收。第 4 行的横线已经没有了。还有三列，暂时都被白挡住。',
        '提 C6，向右一列。',
        '落 C6，第三收。',
        '提 D3，为下一条竖线开路。',
        '落 D3，第四收。最后还剩 E 列。',
        '提 E5，原来挡在那里的白子没有机会再回来。',
        '落 E5，第五收完成。黑盘上没有棋子了。',
        '最后一次提子可以用来防守。提掉白刚落的 C9，白又回到没有四子组的状态。',
        '黑再占 C9，交手时手子 20 对 1，白没有成五点。此例五收的路线已经能赢。'],
       {0:first,1:marks('C9 H9','A4 F4','C9-H9'),2:marks('H9'),3:marks('B3','A4 F4'),
        4:marks('B3','','B1-B5'),6:marks('C6','','C3-C7'),8:marks('D3','','D1-D5'),10:marks('E5','','E2-E6')})
    assert side(s)==(1,20) and not capture_points(s)
    s=line('立即收 A4',x['game'],'A4 B3 B3',[
        '黑若直接收 A4，四列会各少一子。注意横向收走的 B4、C4、D4、E4。',
        '四列同时散了。无论提哪颗，接下来都没有可以连收的四子组。',
        '即使提掉 B3，B 列也只剩 B1、B2、B5 三颗。',
        '黑下 B3，不能成五，只能交手。这一回合结束了。'],
        {0:first,1:marks('','B4 C4 D4 E4'),2:marks('B3','B4','B1-B5')})
    assert s.to_play==-1 and s.total_captures==1
    s=line('先走 C9',x['game'],'C9 F9',[
        '这里检验一个很接近的想法。黑也可以先把 C9 补上，从另一端做出新组。',
        '现在若轮到黑，只有 F9 能启动五收。从 A4 或 F4 启动都最多只收两条。',
        '白准确占 F9。黑仍然有两头可收，但最多只能连收两条。只看最好的起点，会高估真正能保证的条数。'],
        {0:marks('F9 C9'),1:marks('F9','A4 F4','C9-G9'),2:marks('A4 F4','F9')})
    assert len(pack(fours(s.board,9,1)))==2

    new('fork','最后两子','唯一胜点','同样看着像四，E5 与 D5 差在哪？',
        '黑白各剩 2 子。现在双方都没有成五点，白甚至没有被堵的四子组。黑这手必须让白下一手挡不完。',
        '57 个黑方首着中只有 E5 赢。逐一验证了它后面的 56 种白应手。Lv10 裸策略最爱 D5，搜索 512 次后首选 E5。')
    x=studies['two'];g=x['game']
    f=marks('E5 D5 E4','','B5-F5 E2-E6')
    s=line('黑 E5 胜',g,x['line'],[
       '看第 5 行和 E 列。两条线都只有三颗黑子，缺口分别是 D5、E5 和 E4、E5。它们共用 E5。',
       'E5 一下，D5 与 E4 都能成五。白下一手只能填一处。',
       '白挡 D5，顺便造出了 D2、D7 两个反击点。黑收完之后，还得处理这两个点。',
       '黑用最后一子在 E4 收回一列，手里重新有 5 子。白的两个成五点都依赖刚落的 D5。',
       '提掉 D5，一颗子同时拆掉白的两次成五机会。',
       '奖励着补回 D5，黑留 4 子。白只剩 1 子且不能成五，下一手耗尽，黑再交手就赢。'],
       {0:f,1:marks('D5 E4','','A5-F5 E2-E6'),2:marks('E4','D2 D7','E2-E6','D2-D7'),3:marks('','D2 D7','D3-D6'),4:marks('D5')})
    assert not capture_points(s)
    s=line('黑 D5 负',g,'D5 E5 B1 D1',[
       '把 D5 当作第一手。它能让横向出现两个不同的四子组。',
       '从 A5 到 E5、从 B5 到 F5，两个五格段都只缺同一个 E5。两段只算一处威胁。',
       '白占 E5，两段同时被封。黑最后一子无论放在哪里都不能收。',
       '黑落 B1 后手里归零。即使黑下别的点也是如此。',
       '白走 D1，轮到黑时黑手里没子。双方都是零，后交手的白赢。'],
       {0:f,1:marks('E5','','A5-F5'),2:marks('','E5')})
    assert s.done and s.winner==-1

    new('trap','最后两子','双威胁也会输','能保证收一次，还不能保证赢',
        '黑白各剩 2 子。D4 是黑唯一能造出两个成五点的地方。但 B4、C4、E4 同时是三条白竖线的堵子。先看收完以后释放了什么。',
        '黑 25 个首着全败。走到黑收 F4 后的提子阶段，220 版直接估黑约 99.96%，搜索 1,024 次后约 1.7%。胜负由穷举应法确定。')
    route=next(q for q in trap['branches'] if q[3:5]==parse('B2 C4',7))
    s=line('白以 A4 反击',trap['game'],route,[
       '黑 D4 可以造出 A4、F4 两个成五点。但黑收走横线，三条白竖线就都打开了。',
       '双威胁是真的。白现在挡不住黑收一次，却能选择让黑以何种方式收。',
       '白走 A4。黑只剩 1 子，除了 F4，任何一手都将耗尽。',
       '黑在 F4 收走横线。白已有 B4、C4、E4 三个成五点，分属三组独立的旧子。',
       '黑提 B2，破掉一组。',
       '黑奖励着 C4，再堵一组。白从另一组 E4 开始。',
       '白收 E 列，取得提子权。',
       '白提 C4，刚被堵的 C 列被重新放开。',
       '白再收一条，手子从 1 子变为 9 子。',
       '白提 D1，拆开黑在第一行的联系。',
       '白在 D4 交手，黑手里有 4 子，白有 8 子。穷举已验证白可守到黑耗尽。'],
       {0:marks('D4','B4 C4 E4','B4-E4','B2-B6 C2-C6 E2-E6'),1:marks('A4 F4'),2:marks('F4'),
        3:marks('','B4 C4 E4','','B2-B6 C2-C6 E2-E6'),5:marks('','E4'),7:marks('','C4')})
    assert side(s)==(4,8)

    new('defence','最后两子','提前防住双威胁','眼下没有四，为什么必须下 B6 或 F2？',
        '第 1289 局，白剩 3 子，黑剩 2 子。斜线上黑已有 C5、D4、E3。把每个三黑两空的五格段里那两个空点连起来，就得到一条小路径。',
        '68 个合法点仅 B6、F2 能赢。另 66 点逐一给出黑的反击，再覆盖白全部 4,356 种后续应手。')
    f=marks('B6 F2','G1 A7','G1-F2 F2-B6 B6-A7')
    s=line('实战 B6',1289,5,[
       '四个点依次是 G1、F2、B6、A7。黑若先抢两个中间点之一，下一手就有两个方向可收。白先抢其中一个即可。',
       '白 B6 后，黑只剩 G1 与 F2 这一对。黑先走任一端，白都能用另一端封住。',
       '实战黑走 F8，没有造出成五点。白仍有两子。',
       '白再下 F2，斜线上连最后一对应手都不存在了。',
       '黑下 B3 用完手里的子。',
       '白 E6 交手获胜。这个局部从头到尾没有发生一次收五。'],
       {0:f,1:marks('F2 G1','','F2-G1'),2:marks('F2 G1'),3:marks('B6 F2')},start=83)
    assert s.winner==-1
    fail=next(q for q in df['proofs'] if q[:3]==parse('A1 F2 B6',9))
    s=line('如果白脱先',1289,fail,[
       '白如果去别处，例如 A1，会漏掉一手没有明显四连的威胁。',
       '黑手里还有 2 子。F2 一下就会出现两个成五点。',
       '黑落 F2。G1 和 B6 至少有一个能留到下一回合。',
       '白堵 B6，黑就用 G1 兑现。',
       '黑收五后还有 5 子。白的余子只剩 1。',
       '提 A1 是程序找到的一种赢法，未要求唯一。',
       '黑在 A1 交手。白剩最后一子，且没有成五点。'],{0:f,1:marks('F2 B6'),2:marks('G1 B6','','G1-B6'),3:marks('G1')},start=83)
    assert not capture_points(s)

    new('third','最后三子','提前两步的交叉点','黑要先走一手，连一个成五点也不造',
        '第 2674 局，黑白各余三子。黑在横线有 C6、D6，在竖线有 F3、F5。现在双方都没有干净的三子两空。想想两手后哪些位置能把它们各自做成两头可收的四。',
        '99 个合法首着只有 F6 能赢。对 98 个其他起点，白均能只用普通落子阻止黑收五。F6 后的 98 种白应手和后续各 96 个白应手都已验证。')
    cross0=marks('F6','E6 F4','C6-F6 F3-F6')
    s=line('实战白 F4',2674,9,[
        '先看两个还没连成三的方向。若黑先补 F6，下一手去 E6 可以做横四，去 F4 可以做竖四。',
        '黑 F6。白若想让黑下一手做不出两头可收的四，横向要占 B6、E6、G6 之一，竖向要占 F2、F4、F7 之一。两组没有共同点。',
        '白走 F4，防了竖向。黑还能做横四。',
        '黑 E6，手里剩一子。现在 B6、G6 都能收。',
        '白 G6。黑留有 B6。',
        '黑 B6，收掉第 6 行。',
        '黑提白的 F4，这局实战选择提较早的那颗白子。',
        '黑落 F7，白只剩一子，没有成五点。',
        '白落 I7，用完最后一子。',
        '黑落 G7，交手即胜。F6 的价值要到第三次黑落子才能兑现。'],
        {0:cross0,1:marks('E6 F4','B6 G6 F2 F7','B6-G6 F2-F7'),2:marks('E6','','B6-G6'),
         3:marks('B6 G6','','B6-G6'),4:marks('B6')},start=78)
    assert s.done and s.winner==1
    s=line('白改防 E6',2674,'F6 E6 F4 F7 F2 F7 A1 B1 C1',[
        '把白的防守换一个方向。',
        '黑先走两条线的交叉点 F6。',
        '白抢 E6。横向的可能性被压住。',
        '黑走 F4。现在 F2、F7 两头都能收。',
        '白占 F7，只能挡一头。',
        '黑 F2，收五。',
        '黑提掉白刚下的 F7，白连一组四子都没有。',
        '黑补在 A1 也足够。白手里只有一颗。',
        '白落 B1。',
        '黑走 C1 即胜。'],
        {0:cross0,1:marks('E6 F4','B6 G6 F2 F7','B6-G6 F2-F7'),2:marks('F4','','F2-F7'),
         3:marks('F2 F7','','F2-F7')},start=78)
    assert s.done and s.winner==1
    s=line('黑先走 E6',2674,'E6 B6 F6 G6 A1 B1',[
        '把黑的前两手交换一下。先接上 C6、D6，外观看起来更紧凑。',
        '黑 E6，只有横向这一组连续三子。',
        '白 B6。黑若走 F6，横向只有 G6 一个空缺口。白也没有立即成五的机会。',
        '黑补 F6。竖线还得再多走一步才能形成双威胁，黑手子已经只余一颗。',
        '白 G6，唯一缺口被堵。黑已没有办法收五。',
        '黑随便走一手用完手子。',
        '白交手获胜。'],
        {0:cross0,1:marks('B6 F6 G6','','B6-G6'),2:marks('G6 F6','B6'),3:marks('G6')},start=78)
    assert s.done and s.winner==-1

    new('tempo','最后三子','让对方忙于应手','先造一个缺口，迫使对方离开战场',
        '第 2394 局，白走，双方各余三子。白想在 C 列做出两个成五点，黑却能提前干预。白需要找一手，同时走在竖线上，又迫使黑应在别处。',
        '95 个合法点中只有 C6 能赢。黑若不占 A6，白可以立即横收。黑占 A6，白转攻 C 列。这两种情况都有对所有应手生效的赢法。')
    middle=marks('C6','A6','A6-E6 C4-C9')
    s=line('实战先横后竖',2394,9,[
        '第 6 行的白子在 B6、D6、E6，C 列则有 C5、C7。横向缺 A6、C6。白用 C6 把两边连在一起。',
        '白走 C6，只造出 A6 一个成五点。目的之一是让黑去 A6，来不及干预 C 列。',
        '黑挡 A6。白在 C 列有 C5、C6、C7，接下来走 C8 或 C4 都可制造两个缺口。',
        '白 C8，出现 C4、C9 两处成五点。',
        '实战黑 F5，白两个点都能收。',
        '白在 C9 走完最后一子，刚好收回五颗。',
        '白提 G6。',
        '白补 G6。轮到黑，黑仅一子，没有成五点。',
        '黑走 I5，手子归零。',
        '白走 G7 获胜。'],
        {0:middle,1:marks('A6','C4 C8','A6-E6 C4-C9'),2:marks('C4 C8','','C4-C9'),
         3:marks('C4 C9','','C4-C9')},start=75)
    assert s.done and s.winner==-1
    s=line('黑脱先',2394,'C6 K11 A6 K11 D4',[
        '若黑无视横线，白就有先收的机会。',
        '白 C6。',
        '黑走远处 K11，白能从 A6 收。',
        '白 A6。手子从 2 变为 6。',
        '白提 K11。消掉黑刚走的这手后，黑只剩两子。',
        '白走 D4，黑没有成五点。黑下一手无论走在哪里，都做不出两个不同的成五点。白有足够时间封住。'],
        {0:middle,1:marks('A6'),2:marks('A6','','A6-E6'),5:marks('D4')},start=75)
    assert side(s)==(2,5) and not capture_points(s)

    new('switch','最后三子','同一开头，不同收法','黑 F11 后，白的应手决定收不收',
        '第 5731 局，双方各剩三子。实战黑 K10，下一回合成功收五，最终仍然输了。另有一条从 F11 开始、能对付所有白应手的赢法。比较白 D9、F5、F10 后黑该做什么。',
        'F11 后白有 168 个合法应手。验证过的这套赢法在 166 个应手后先不收，另两个应手 F10、J10 后立即收。它证明 F11 必胜，没有证明其他首着必败。')
    proof=next(x['winner'] for x in load(DATA/'third_more1.json.gz') if x['key']=='5731-197')
    assert proof['x']==idx('F11',15) and len(proof['reply'])==168
    assert {coord(int(y),15) for y,v in proof['reply'].items() if 'z' not in v}=={'J10','F10'}
    root=marks('F11','K10','D9-I14')
    nextmark=marks('D9 I14','','D9-I14')
    s=line('白挡 D9',5731,'F11 D9 F10 I14 I7 I14 I14 H10 G9',[
        '黑 F11 能把 E10、G12、H13 连成斜四，下一手有两处能收。',
        '白只能直接挡住 D9、I14 中的一处。黑手子还剩两颗。',
        '白 D9。黑如果只想尽快收，现在已有 I14。这里先看多等一手的效果。',
        '黑 F10，用掉倒数第二颗子。I14 仍在，又新增 I7、D12。白没有直接成五点。',
        '白再占 I14，把最早两个缺口都堵住了。黑从新开的 I7 入手。',
        '黑在 I7 收回斜线。现在 H8、G9 让给了白。白只剩 1 子，两个点都要处理。',
        '黑提掉刚下的 I14。原来被封的斜线现在又能用了。',
        '黑落 I14，第二收。黑把 H13 一起拿走，白的成五点有 H8、G9、H13 三处。',
        '提 H10，拆掉其中两处，只剩 G9。',
        '奖励着占 G9。黑有 8 子，白最后一子必定用尽。'],
        {0:root,1:nextmark,2:marks('F10','I14','D12-I7'),3:marks('I7 D12 I14'),
         4:marks('I7','I14','E11-I7'),5:marks('I14','H8 G9'),6:marks('I14','','E10-I14'),
         7:marks('H10','H8 G9 H13'),8:marks('G9')},start=197)
    assert side(s)==(1,8) and not capture_points(s)
    s=line('白反击 F5',5731,'F11 F5 H5 D9 I14 D9 H13',[
        '还是同一个起点。这次白不急着挡。',
        '黑 F11。两处成五点可以保留一手吗？要看白能否先收。',
        '白 F5，给自己造出 H5。若黑也去远处下一手，白就能从 H5 启动。',
        '黑 H5，既堵住反击，又保留原来的 D9、I14。白现在只够挡一头。',
        '白挡 D9，黑就去另一头。',
        '黑收 I14，释放出白的 H13。',
        '黑提 D9。H13 还在。',
        '黑把最后的奖励着留给 H13，白无处续上最后一子。'],
        {0:root,1:nextmark,2:marks('H5','F5'),3:nextmark,4:marks('I14'),5:marks('','H13'),6:marks('H13')},start=197)
    assert side(s)==(1,4) and not capture_points(s)
    s=line('白反击 F10',5731,'F11 F10 D9 H10 H10',[
        '白若抢在黑前面走 F10，就换一种办法。',
        '黑下 F11，威胁 D9 和 I14。',
        '白 F10，下一手能从 J10 收。黑这次主动收五。',
        '黑收 D9 后，白有 E10、J10、H13 三处成五点，但都依赖 H10。',
        '提 H10，三处同时消失。白手中还剩两子，仍需防白再做双威胁。',
        '黑补 H10。白能构成下一手威胁的空点对只有 F5 与 H5、H13 与 H15、C3 与 F6。每对都独立，白走一端，黑堵另一端就行。'],
        {0:root,1:nextmark,2:marks('D9','J10'),3:marks('H10','E10 J10 H13'),4:marks('H10'),
         5:marks('F5 H5 H13 H15 C3 F6','','F5-H5 H13-H15 C3-F6')},start=197)
    assert side(s)==(2,5) and not capture_points(s)
    line('实战黑 K10',5731,10,[
        '换回实战。第一手 K10 也能带来一次收五，不过白的反击方向不同。',
        '黑 K10，只出现 L9 一个成五点。',
        '白 F10，已经能从 J10 反击。',
        '黑先收 L9。拿走 I12、H13，白可收的点变成三个。',
        '黑提白 H11，J10 仍然可用。',
        '黑补 H11。这一手没有消除 J10 的威胁。双方都有能收的地方，白先用。',
        '白 J10 收五。',
        '白提 G9，打开 G 列的下一组四子。',
        '白 G9 再收一次。',
        '白提 H11，消除黑的 F11。',
        '白在 H11 交手，手子 9 比 5。实战后来白胜。只凭这个结果，不能断定黑 K10 之后已经无救。'],
        {0:root,1:marks('L9'),2:marks('L9','J10'),3:marks('H11','J10 I12 H13'),
         5:marks('F11','J10'),7:marks('G9','','G5-G9')},start=197)

    new('cover','提什么、补哪里','一个堵点胜过收五','真实棋局里，黑要怎么守住最后一个缺口？',
        '第 7954 局，黑 9 子、白 1 子。黑能在 D4 收一条，白现在只有 D7 一个成五点。先看两个选择分别留给白什么。',
        '实战和两版网络重算都下 D7。收 D4 后无论提哪一颗，都不能当回合消灭白的全部成五点。这不等于 D4 全局必败。')
    f=marks('D7','D4')
    s=line('实战 D7',7954,5,{
       0:'D4 是黑的成五点，D7 是白的。黑不用再增加手子，只要让白的最后一子不能成五。',
       1:'D7 一下，白无处成五。黑手里还有 8 子，胜负已定。',
       2:'白落完最后一子，虽然造出 B3 和 G8，手里却已经空了。',
       3:'黑这时才收 D4。和两手以前同一个点，同一条线。现在白一子都没有，再多的成五点也用不上。',
       4:'黑还要按规则提一颗。此处实战提 C4。',5:'黑在 B2 交手获胜。等白耗尽之后，黑其实只要走一手不成五的棋就能结束。'}, {0:f,1:marks('D7')},start=38)
    assert s.done and s.winner==1
    s=line('改收 D4',7954,'D4 C4 D7',[
       '试试先收再防。',
       'D4 收完，黑的旧子让出了 B2 和 C3 两个点。连同 D7，白有三处能收。',
       '这里举提 C4 为例。C3 被破掉，B2、D7 仍在。15 种提法都最多破掉一处。',
       '奖励着即使挡住 D7，白还可以从 B2 收五。原本能确定结束的局面又要继续下。'],
       {0:f,1:marks('','B2 C3 D7'),2:marks('','B2 D7'),3:marks('','B2')},start=38)
    assert len(capture_points(s))==1

    new('pivot','提什么、补哪里','一提拆六处','白有七个成五点，黑只用一提一挡',
        '第 3781 局，白手里只剩一子。黑在 F2 收完后，先别急着把奖励着补在刚提走的点。找一颗被多条白线共同依赖的棋子。',
        '15 个可提的白子中，只有 C4 可以让黑立刻锁定胜局。白后来真把 C4 补回去了，却已来不及再用那些线。')
    s=line('实战提 C4，补 F3',3781,6,[
       '黑有 F2、G3、B8 三个成五点。先看黑实战选择的 F2。',
       '黑收 F 列，白有 F1、B3、F3、A4、F4、A6、G8 七处可收。圈出的 C4 支撑其中六处。',
       '提 C4。现在 F3 是白唯一的成五点。',
       '奖励着下 F3，堵死最后一处。黑 8 子对白 1 子，白用这 1 子收不到五。',
       '白把 C4 补回，立刻又有五个成五点。可白手里已经空了，得等到下一手才能用它们。',
       '黑落 F4，交手即胜。白刚才造出的五个机会都没有兑现的时间。'],
       {0:marks('F2','C4'),1:marks('C4','F1 B3 F3 A4 F4 A6 G8'),2:marks('F3'),3:marks('F3'),
        4:marks('','F1 B3 A4 A6 G8')},start=34)
    assert s.done and s.winner==1
    s=line('提后照例补回？',3781,'F2 C4 C4 F3',[
       '再看同一局，保留前两步。',
       'F2 收掉整列黑子。注意白在 F3 的独立威胁。',
       '提 C4 仍然是对的。接下来要不要补在 C4？',
       '黑补 C4，白唯一的成五点 F3 还在。',
       '白用最后一子收五，保住继续下的机会。'],{1:marks('C4','F3'),2:marks('F3'),3:marks('','F3')},start=34)
    assert s.to_play==-1 and s.total_captures>replay(gs[3781],34).total_captures

    new('repeat','提什么、补哪里','原地再落','收过的第五子，还得再下一次',
        '第 7633 局，黑有能力连收两条，白剩 1 子。C1、A4 都是双方能用的成五点。黑必须把“我收了”和“我占住了”分开计算。',
        '逐项检查所有提子与奖励着，黑要当回合封死白，只能恰好收一条。两版网络在 2,048 次搜索下都走出了实战三步。')
    s=line('C1、提 D4、再 C1',7633,3,[
       '黑走 C1 之前，白也能用 C1 收。收五会把 C1 自己一起拿走。',
       '黑在 C1 收完，白此时有四处可收。黑还有 A4、F9，可以继续，但先算白的最后一子。',
       '黑提 D4，白只剩 C1 一个成五点。它正是黑刚才收五时用过的地方。',
       '黑再次落 C1。这次黑子留下来，白无法再收。手里保留 8 子已经足够。'],
       {0:marks('C1 A4'),1:marks('D4','C1 A4 E3 F4'),2:marks('C1','A4 F9'),3:marks('C1')},start=85)
    assert not capture_points(s)

    new('almost','提什么、补哪里','相差一格','J3 和 J5 都能提，差别是能否当场结束',
        '第 5315 局，白刚在 I3 到 M7 收五。黑只剩 1 子，但 H3、I3、I6 都能成五。白提完只能再堵一处。',
        '32 个可提点中，只有 J5 能让白直接取胜。实战提 J3，黑最终获胜。两版网络各搜索 1,024 次都改选 J5。')
    f=marks('J5 J3','H3 I3 I6')
    s=line('白提 J5',5315,'J5 I3',[
        '看共同支撑。J5 同时出现在以 H3 和 I6 为成五点的两组黑子里。',
        '提 J5，黑只剩 I3。刚被白收走的 I3 如今要由白再落一次。',
        '白补 I3。手里还剩 17 子，黑只剩 1 子且不能成五，白胜已定。'],{0:f,1:marks('I3')},start=121)
    assert not capture_points(s)
    s=line('实战提 J3',5315,4,[
        '提 J3 也能拆掉一处，但需要的是一颗同时拆两处的子。',
        '提完 J3，H3、I6 仍然同时可用。',
        '白挡 H3，留下 I6。',
        '黑在 I6 收五，重新有了 5 子。白刚才可以确定结束棋局的机会消失了。',
        '黑提掉白刚落的 H3。后来黑棋最终赢了这一局。'],{0:f,1:marks('','H3 I6'),2:marks('','I6')},start=121)

    new('three','连收次序','恰好三收','能收四条，为什么必须停在第三条？',
        '第 6331 局。白有 6 子，黑只剩 1 子却有六个成五点。要让黑这一子收不成，白的提子既要打开下一组白子，又要拆掉黑线。',
        '白最多连收四条，只有恰收三条能当回合封死黑。两版网络每个动作搜索 2,048 次，都先走了实战的 D2。它们错过这条确定赢法。')
    cl=cases[6331,69]
    assert cl['possible']==[3] and cl['potential']==4
    s=line('改走三连收',6331,cl['line'],[
        '白现在的两个成五点是 B5、B10，共用一组旧子。E 列和 C 列的白四都被黑挡着。',
        '白 B5 收掉 B 列的五连。白现在一个可直接成五的地方也没有，提子要兼顾下一收。',
        '白提 E4，打开 E 列。这一步没减少黑的成五点，却换来下一次提子的机会。',
        '白在 E4 继续收。接下来要观察被黑 C2 卡住的白四。',
        '白提 C2，打开 C 列，同时使黑不能在 D2 成五。',
        '白再落 C2，已连收三次。黑还有五个成五点，但其中四处都依赖 H5。',
        '提 H5，一次拆掉 D1、H4、I6 和 H9，只余 F1。',
        '白奖励着落 F1。黑无处收五，白留 17 子，取胜已定。'],
       {0:marks('B5 B10','E4 C2','B5-B10 E4-E8 C2-C6'),1:marks('E4','','E4-E8'),2:marks('E4'),
        3:marks('C2','','C2-C6'),4:marks('C2'),5:marks('H5','D1 F1 H4 I6 H9'),6:marks('F1')},start=69)
    assert not capture_points(s)
    line('实战只挡 D2',6331,3,[
        '黑六个成五点都能让手子续上。仅用普通落子，最多堵一处。',
        '白走 D2 后，黑还有五个成五点。',
        '黑落 H9，收掉 H5 到 H9。刚才白本可提掉的 H5 被黑自己收回。',
        '黑提 J6，取得奖励着。这盘最后黑胜。'],{0:marks('B5 B10','D1 F1 D2 H4 I6 H9'),1:marks('','H9')},start=69)

    new('five','连收次序','漏掉的五连收','第一手和提子都对，问题出在第三个动作',
        '第 8158 局，白手里 4 子，黑剩 1 子却有 11 个成五点。白先走 K1、提 J3 后仍可立刻锁定胜局。对比三条路线，留意白在何时交手。',
        '至少要连收五条才可当回合封死黑。第 215 轮模型每步搜索 2,048 次找到了另一条五收路线。220 版同样搜索量只收一次，留下九处。')
    cl=cases[8158,153];assert cl['possible']==[5] and cl['potential']==5
    st=replay(gs[8158],155);options=denials(st)
    assert list(options)==[4]
    best=gs[8158]['moves'][153:155]+options[4]
    s=line('保留前两步',8158,best,[
        '先保留白实战的前两个动作。黑子分散，共有 11 个成五点。',
        '白在 K1 斜收。注意拿走 J2、I3 后，也会给黑开出新点。',
        '白提 J3 后，黑还有九处能收。白现在最好继续收，让余下的四次提子都发挥作用。',
        '改走 N8，斜收一条。接下来 M6 是同时支撑两处黑威胁的点。',
        '提 M6，黑只剩七处。',
        '白在 K5 收一条竖线。K5 又空了，并没有被白永久占住。',
        '提 I7，去掉两处黑威胁，还为后续的 I 列打开缺口。',
        '白在 H2 斜收。这次先用别处的五连，保留 I7。',
        '提 G8，黑剩 E6、D9、E11 三处。',
        '白走 I7，有多个可收的五格段。现在必须选线。',
        '选 I6 到 I10。这会给黑新开一处 I9，先把它记下来。',
        '白提 E9，一颗子拆掉原先的 E6、D9、E11。黑只剩刚露出的 I9。',
        '奖励着挡住 I9。黑没有成五点，白手子 23 比 1，胜负已定。'],
       {0:marks('K1'),2:marks('N8','M6'),4:marks('K5'),6:marks('H2 I7'),8:marks('I7','E6 D9 E11'),
        9:marks('I7','','I6-I10'),10:marks('E9','E6 D9 I9 E11'),11:marks('I9')},start=153)
    assert not capture_points(s) and side(s)==(1,23)
    line('实战提前停手',8158,6,{
        0:'这是公开训练档中第 220 轮生成的实战。',1:'第一手 K1 是确定赢法的一种起点。',2:'提 J3 之后，完整的五连收路线仍在。',
        3:'白用奖励着走了 G5，交手。黑还有九个成五点。此刻只能说错过了立刻封死的机会，不能断言这个局面已必败。',
        4:'黑 M2 收五，最后一子的限制解除。',5:'黑提 K6。',6:'黑补 K6，重新进入双方都能收的局面。实战最终黑胜。'},
        {2:marks('N8 G5'),3:marks('','M2')},start=153)
    spec=load(DATA/'close_specific.json.gz')
    route,=[r['sequence'] for row in spec if row['job']['it']==215 and row['job']['sims']==2048
           for r in row['out'] if r['gid']==8158]
    s=line('215 版的五连收',8158,route,{
        0:'同一盘面、每个动作独立搜索 2,048 次。白第一手依旧是 K1。',
        1:'这次白盯住的是 E10。',2:'白先提 E10，一边减少黑的成五点，一边打开横向白四。',
        3:'E10 再落，先用掉另一组白子。',4:'这时才提 J3。',5:'白 K5 收。',6:'提 M6，黑的 M2、K6、M7 同时消失。',
        7:'白 I13 斜收。',8:'提 H8，黑只剩 F7、D9。',9:'白 H2 收下第五条。',10:'提 F9，黑只剩 F7。',
        11:'补 F7 交手。两条路线都留下白 23 子、黑 1 子，所收的五格段、所提的目标和最终堵点可以不同。'},
        {2:marks('E10'),8:marks('H2','F7 D9'),10:marks('F7')},start=153)
    assert side(s)==(1,23) and not capture_points(s)

    new('seven','七连收实战','黑一口气收七条','双方各剩两子，黑为什么一口气收七条？',
        '第 8157 局，15 路，各带 40 子。双方已经各收 3 次，盘上各 35 子。黑现在有 15 个成五点，白有 14 个。目标是交手前让白一个也用不上。',
        '逐一检查了 152,601,737 种可行的旧子组与提子集合组合。收零到六条都挡不完。收七条后只有 135 种不同的交手盘面能清空白的即时威胁。','实战与穷举')
    s=line('实战七连收',8157,16,[
       '先记住白的 B10 和空点 H2。B10 是黑第一颗要提的子，H2 则是黑这个回合要用两次的成五点。',
       '第一收走 I14。收走四颗旧子时，连原来挡着白的 E10 也空了。',
       '提 B10。白的 B7、A11、B12、F14 等机会消失。后面还会再看到这个位置。',
       '黑落 H2 形成多条线。此时只选一条，另一组要留到后面。',
       '第二收选 H2 到 L6。H2 又空出来，另一条斜线仍能用。',
       '提 E9。白眼下的成五点从 12 处降到 8 处。',
       '第三收走 I2。黑的手子增长到 14，但白仍剩 2 子。',
       '提 E11，白只剩五处可收。别忘了，后续的收五还可能放出新的点。',
       '第四收走 J3。拿掉 I4、G6 后，白能用的新点真的出现了。',
       '提 K6，白还剩四处。',
       '第五收走 J13。黑手里有 22 子，但交手前还有防守任务。',
       '提 I7，白剩 C8 和 D11。仅靠一手普通棋还堵不完。',
       '第六收走 H12。白多出 L8、I11 两处。',
       '提 F8，白只剩 L8 和 D11。黑还需要再提一次。',
       '第七收又是 H2，这次拿走另一条斜线。收掉 G3 时，白又多了一个成五点。',
       '提 J6，白只剩 D11。至此才可以用一子封死所有立即成五的机会。',
       '黑把奖励着落在 D11，手子 29 比 2，盘上 8 比 28。白确实不能立刻收，但白还有两手。下一课接着看。'],
       {0:marks('I14 H2','B10'),1:marks('B10'),3:marks('H2','','H2-L6 H2-D6'),
        5:marks('I2'),11:marks('H12','C8 D11'),13:marks('H2','L8 D11'),14:marks('J6','G3 L8 D11'),
        15:marks('D11'),16:marks('D11','B10')},start=113)
    assert side(s)==(2,29) and not capture_points(s)

    new('recall','七连收实战','白从 B10 反击','白只剩两子，怎样保证再收三条？',
        '紧接上一课。黑已经清空了白的全部即时成五点。但黑自己也没有成五点，白还有一手造威胁的时间。B10 正是刚才黑第一颗提掉的白子。',
        '白补 B10 后，黑有 188 种合法应手。每一种都逐一回放过，白下回合的最大连收都是三条。这个局部结论没有判定整盘必胜。','实战与穷举')
    s=line('实战 B10',8157,10,[
       '白棋盘上还有 28 子。黑盘上只剩 8 子，而且现在不能收五，所以下一手只能普通落子。',
       '白补 B10，造出 B7、A9、A11、B12、F14 五个成五点。黑用一手最多挡住一个。',
       '黑走 G7，自己也有 E5 和 J10 两个威胁。白可以用自己的收提动作一并处理。',
       '白用最后一子收 F14。B10 又消失，刚才那五个点都依赖它。现在白没有直接成五点，必须靠提子继续。',
       '白提 F6，黑两个反击点一起消失，白自己又打开 F6。一次提子解决了两件事。',
       '白走 F6，出现选线。看 G5 到 C9 这条斜线。',
       '白选这条斜线，手子又增加。下一条线的空点被黑 I9 占着。',
       '提 I9，白能立即在同一点继续。',
       '白落 I9，第三收完成。手子从最初的 2 子，经 B10 消耗 1 子，三收后达到 13 子。',
       '白提 H8。盘上还剩六颗黑子。',
       '白奖励着下 K8，交手时手子 12 比 28。这盘最终白胜，白全局收 17 条，黑收 13 条。'],
       {0:marks('B10'),1:marks('B7 A9 A11 B12 F14','','B10-B7 B10-A9 B10-A11 B10-B12 B10-F14'),
        2:marks('F14','E5 J10'),3:marks('F6','E5 J10'),4:marks('F6'),5:marks('F6','','G5-C9'),
        6:marks('I9','','K7-G11'),7:marks('I9')},start=129)
    assert side(s,1)==(28,12)

    new('finish7','七连收实战','最后一提','真正结束这盘棋的是哪两步？',
        '还是第 8157 局，已经来到第 243 个动作。黑手里只有 2 子。黑落 C12 后只剩 1 子，却造出三个成五点。白不能只看眼前的三个点。',
        '白收 F3 后释放出黑的 J7。提 C12 拆掉原来的三处，再用奖励着占 J7。对方只余一子时，别让自己刚收走的线成为对方的出口。','实战与证明')
    s=line('实战收尾',8157,6,[
       '从黑的倒数第二颗手子开始。看 C12 周围的黑线。',
       '黑落 C12，造出 C9、B13、C14 三个成五点。白现在有 F3、K8 两个收五点。',
       '白落 F3 收五，刚拿回的 J7 又成了黑的成五点。黑可用的点从三处变为四处。',
       '白提 C12。原来的三处同时消失，只剩白刚露出的 J7。这已经是白第三次提 C12。',
       '奖励着不补 C12，改下 J7。黑再也收不到五，胜负已定。',
       '黑落 A5，手子归零。',
       '白最后才补 C12，交手即胜。这次在 C12 落子，只是结束对局。'],
       {0:marks('C12'),1:marks('F3','C9 B13 C14'),2:marks('C12','C9 B13 C14 J7'),3:marks('J7','C12')},start=242)
    assert s.done and s.winner==-1

    new('eight','七连收实战','能收八条也不收','上限是八条，实战却只下一手普通棋',
        '第 8009 局，白手里 5 子，黑 4 子。白能一次收八条，实战却走 H9，挡掉黑的一处成五点。对比两条路线的盘上子数和交手条件。',
        '最近 8,176 局中有 9 个回合具备八连收的条件，实战最高是七连收。两版网络各搜索 4,096 次也选 H9，仍不能证明八连收全局更差。','实战与构造')
    s=line('实战白 H9',8009,1,[
       '白可收的位置很多。其中八组所需的旧子互不重叠。白也可以选择一条都不收。',
       '白落 H9，交手后双方各有 4 子。这局白最终获胜。不要从这一局反推“八连收一定不好”。'],
       {0:marks('H9','D2'),1:marks('H9')},start=69)
    full8=sev['available8'][0]['line']
    s=line('合法八连收',8009,full8,{
       0:'这条路线只用来证明上限。程序选定八组不相交的四子，再逐次提掉下一组的堵子。',
       1:'第一收 D2。',2:'提 H5，接下来黑无法抢先补回。',3:'第二收 H5。',4:'提 K7 继续。',
       5:'第三收 K7。',6:'提 E1。下一组的缺口 I8 本来就空着，不必把奖励着放在 E1。',
       7:'第四收 I8。',8:'提 J4。接下来换到左下方的 G12。',
       9:'第五收 G12。',10:'提 D5。余下的三组分别可由 I12、I13、H14 开始。',
       11:'第六收 I12。',12:'提 K5，保留奖励着走 I13。',
       13:'第七收 I13。',14:'提 D6。下一处 H14 仍然可用。此时已达到公开实战中的最高连收数。',
       15:'第八收 H14。',16:'白提 E6 后手里有 37 子。现在还轮到白下奖励着，尚未交手。这里停在达到八连收的证明点。'},
       {0:marks('D2'),2:marks('H5'),4:marks('K7')},start=69)
    assert s.is_bonus_move and s.chain_length==8 and side(s)[0]==37

    new('stock','布局与时机','同盘换手子','同一个盘面，最后的决定会变吗？',
        '取第 775 局的前 46 手，双方各落 23 子，尚未收五。黑只有 G7 一个成五点。保持棋盘和行动方完全相同，只调整双方的初始配额。',
        '两版网络每局面各搜索 96 次。余 1、2、3 子都选 G7，余 4 子都改选 N8。这是特意选出的清楚例子，96 个盘面的总体结果见正文。','网络实验')
    gs0=gs[775]
    with open(DATA/'stock.csv',encoding='utf8') as f:
        z=[r for r in csv.DictReader(f) if int(r['gid'])==775]
    for k in [3,4,2,12]:
        game=dict(n=15,rb=23+k,rw=23+k,moves=gs0['moves'][:46])
        res=[int(r['top']) for r in z if int(r['stock'])==k]
        assert len(set(res))==1
        a=res[0]
        start='改变的是手子。黑可以在 G7 收回 G4 到 G8。白有 B3 和 G3 两处成五点。'
        if k<4:
            tip='这一盘两版模型都先补 G7。黑手子从 '+str(k)+' 增加到 '+str(k+4)+'，接下来还可以提白子和下奖励着。'
        elif k==4:
            tip='两版都选 N8。K5、L6、M7、N8 连成一组，J4、O9 成为两个新成五点。旧的 G7 也保留着。'
        else:
            tip='余量充足时两版都选了 F1。这仍是一手普通棋，G7 的四颗旧子继续留在盘上。'
        s=line('各余 '+str(k)+' 子',game,[a],[start,tip],
           {0:marks('G7 N8','B3 G3','G4-G8 K5-M7'),1:marks('G7 J4 O9','','J4-O9') if k==4 else marks(coord(a,15))},
           source='stock-'+str(k))
        assert coord(a,15)==('G7' if k<4 else 'N8' if k==4 else 'F1')

    new('start','布局 · 第一片棋','开局七手','从 E5 起手，前七手在争什么？',
        '15 路各 40 子。固定第一手后，分别让 215 和 220 两版网络每一步重新搜索 384 次。两条变化前七手一致。可以沿途数一数，哪些五格段被占用，哪些被切断。',
        '对照首着位置时，先验偏好、强制落下后的估值和实际对弈结果是三个不同问题。E5 是观察起点，未证明是唯一最佳首着。','网络实验')
    startgame=dict(n=15,rb=40,rw=40,moves=[])
    traces=load(DATA/'traces.json')
    for it in [220,215]:
        mv,=[x['line'] for x in traces if x['it']==it and x['n']==15 and x['line'][0]=='E5']
        common=[
          'E5 距左、上边各四格。它和正中心 H8 都穿过 20 段可能的五连。仅凭这个数无法选出唯一首着。',
          '黑 E5。向右、向下、向斜线延伸的空间都够用。15 路上达到 20 段上限的点有 49 个。',
          '白 F6。它和 E5 同处四个五格段，白一步就让这四段都不能直接给黑连五。',
          '黑 E7。它与 E5 之间虽隔一格，却有三段五格线可以同时容纳两子。',
          '白 G5 贴住 F6。黑的 E7 限制了这条斜线，白仍可以向外延伸。',
          '黑 F4。它经过的五格段只有 17 条，但它同时与 E5 扩展四条黑线，并切断七条只有一颗白子的线。',
          '白 H6 与 G5 构成斜向两子。由于黑在 F4，白要用这两子做五，只有 G5 到 K9 这一个完全干净的五格段。',
          '黑 I7 切断了白的 G5 到 K9，同时又与 E7 处在同一个横向五格段。前七手到此，两版开始分歧。']
        if it==220:
            common+=['220 版走 I5，继续在右上方展开。','黑 J6，紧邻 I7，也在挡白的发展。','白 G7 有双重作用。它让三个只有两颗白子的五格段各多一子，也截住了黑 E7 到 I7。']
        else:
            common+=['215 版先占 J6，次序不同。','黑 K5 跟进，右侧多了一颗黑子。','白 I5。局部开始分岔，不必把这十手背成定式。']
        s=line(str(it)+' 版',startgame,' '.join(mv),common,
            {0:marks('E5 H8'),1:marks('E5'),2:marks('F6','','E5-F6'),3:marks('E7','','E5-E7'),
             5:marks('F4','','E5-F4'),6:marks('I7','','G5-K9'),7:marks('I7','','E7-I7','G5-K9')})
    from fieldnotes import add_field_lessons
    prior={x['id']:x for x in lessons}
    lessons[:]=[prior.pop('start')]
    last_opening=add_field_lessons(new,line,marks,gs)
    stage='opening'
    for x in lessons:
        x['stage']=stage
        if x['id']==last_opening:stage='middle'
    for code in ('capital','cross','unlock','entry','stock'):
        x=prior.pop(code)
        x.update(stage='middle',part='中盘 · '+('手子与时机' if code=='stock' else '连收结构'))
        lessons.append(x)
    from value_replays import balances
    start=len(lessons)
    balances(new,line,marks)
    for x in lessons[start:]:
        x['stage']='value'
    for x in prior.values():
        x['stage']='ending'
        lessons.append(x)
    assert len(lessons)==len({x['id'] for x in lessons})
    return dict(lessons=lessons,games=games)

if __name__=='__main__':
    d=course()
    print(len(d['lessons']),len(d['games']),sum(len(x['routes']) for x in d['lessons']))
    save(TMP/'lessons.json',d)
