
/** Run against the actual embedded data and Studio's JavaScript rules. No DOM needed. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {GameState}=require('../../capture_gomoku/studio_ui/engine_worker.js');
const html=fs.readFileSync(path.join(__dirname,'study.html'),'utf8');
const essay=html.split('<article id="article">')[1].split('</article>')[0];
assert(!essay.includes('#drill/'));
assert.equal(essay.match(/class="diagramLink"/g).length,14);
for(const section of ['opening','middle','value','match','1','10','methods'])assert(essay.includes('data-key="'+section+'"'));
const {lessons,games,drills}=JSON.parse(html.split('<script id="source" type="application/json">')[1].split('</script>')[0]);
function replay(g,moves){
  const s=new GameState(g.n,g.rb,g.rw);
  for (const a of moves){ assert(s.legalActions().includes(a)); s.step(a); }
  return s;
}
const windows=new Map();
function cells(n){
  if(windows.has(n))return windows.get(n);
  const result=[];
  for (let y=0;y<n;y++) for(let x=0;x<n;x++) for(const [dy,dx] of [[-1,1],[0,1],[1,0],[1,1]]){
    if(y+4*dy<0||y+4*dy>=n||x+4*dx>=n)continue;
    result.push(Array.from({length:5},(_,i)=>(y+i*dy)*n+x+i*dx));
  }
  windows.set(n,result);return result;
}
function diagrams(s,col){
  const groups=[],gaps=new Set();
  for(const w of cells(s.n)){
    const active=w.filter(a=>s.board[a]===col);
    if(active.length!==4) continue;
    const hole=w.find(a=>s.board[a]!==col),free=s.board[hole]===0;
    groups.push({active,free});
    if(free)gaps.add(hole);
  }
  const used=new Set();
  let M=0,Q=0;
  function visit(j,count,started){
    if(started)M=Math.max(count,M);
    Q=Math.max(count,Q);
    for(let i=j;i<groups.length;i++) {
      const {active,free}=groups[i];
      if(active.some(a=>used.has(a)))continue;
      active.forEach(a=>used.add(a));visit(i+1,count+1,started||free);active.forEach(a=>used.delete(a));
    }
  }
  visit(0,0,false);
  if(s.done || !s.getReserve(col))M=0;
  M=Math.min(M,s.getOnBoard(-col)+s.getReserve(-col));
  return [[gaps.size,M,Q],Array.from(gaps).sort((x,y)=>x-y)];
}
function check(s,f){
  assert.equal(f.board,s.board.map(c=>c===1?'b':c===-1?'w':'.').join(''));
  assert.deepEqual(f.s,[s.reserve_black,s.reserve_white,s.on_board_black,s.on_board_white]);
  assert.equal(f.p,s.to_play);assert.equal(f.ph,s.phase);
  assert.equal(f.z,+s.is_bonus_move);assert.equal(f.done,+s.done);
  assert.equal(f.winner,s.winner);assert.equal(f.c,s.total_captures);
  assert.equal(f.ply,s.ply);assert.equal(f.reason,s.term_reason);assert.equal(f.t,s.chain_length);
  assert.equal(Boolean(f.grow),!s.done&&s.phase===0);
  if(s.phase!==1) for (let i=0;i<2;i++){
    const [stats,h]=diagrams(s,i===0?1:-1);
    assert.deepEqual(f.info[i],stats);assert.deepEqual(f.h[i],h);
  }
}
let frames=0,routes=0;
function checkLine(game,prefix,moves,images){
  assert.equal(images.length,moves.length+1);
  const s=replay(game,prefix);check(s,images[0]);
  moves.forEach((a,i)=>{
    assert(!s.done);assert(s.legalActions().includes(a));
    assert.equal(images[i+1].a,a);
    s.step(a);check(s,images[i+1]);
  });
  frames+=images.length;
}
for(const g of Object.values(games)) checkLine(g,[],g.moves,g.frames);
for(const l of lessons)for(const d of l.routes){
  routes++;
  const g=games[d.game];checkLine(g,g.moves.slice(0,d.start),d.moves,d.frames);
  if(l.stage==='value')for(const f of d.frames){
    if(!f.grow)continue;
    for(const i of [0,1]){
      const board=Array.from(f.board,c=>c==='.'?0:c==='b'?1:-1),col=i?-1:1;
      const points=[];
      for(let j=0;j<board.length;j++){
        if(board[j]||f.h[i].includes(j))continue;
        board[j]=col;
        const q=diagrams({n:g.n,board,done:true,getOnBoard:()=>0,getReserve:()=>0},col)[0][2];
        if(q>f.info[i][2])points.push(j);
        board[j]=0;
      }
      assert.deepEqual(f.grow[i],points);
    }
  }
}
let tested=0,wins=0,three=0,defences=0;
for(const d of drills) {
  const s=replay({n:9,rb:14,rw:14},d.moves);
  if(d.responses){
    three++;assert.equal(s.reserve_black,3);assert.equal(s.reserve_white,3);
    assert.equal(s.total_captures,0);assert.equal(s.legalActions().length,59);
    assert.equal(s.to_play,1);assert(s.legalActions().includes(d.answer));
    for(const x of s.legalActions()){
      if(x===d.answer)continue;
      const v=s.clone();v.step(x);v.step(d.counter[x]);assert.equal(v.to_play,1);
      const u=s.clone();u.step(d.answer);u.step(x);assert.equal(u.to_play,1);
      const [z,left,right]=d.responses[x];
      if(z===-1){
        u.step(left);assert.equal(u.phase,2);u.step(x);u.step(right);
        assert.equal(u.to_play,-1);assert.equal(diagrams(u,-1)[0][0],0);
        for(const a of u.legalActions()){
          const w=u.clone();w.step(a);const holes=diagrams(w,-1)[1];
          assert(holes.length<=1);
          if(holes.length){w.step(holes[0]);assert.equal(w.to_play,-1);assert.equal(diagrams(w,-1)[0][0],0);}
        }
      } else {
        u.step(z);assert.equal(u.to_play,-1);assert.equal(diagrams(u,-1)[0][0],0);
        const gaps=diagrams(u,1)[1];assert(left!==right&&gaps.includes(left)&&gaps.includes(right));
      }
      defences++;
    }
    continue;
  }
  assert.equal(s.reserve_black,2);assert.equal(s.reserve_white,2);assert.equal(s.total_captures,0);
  assert.equal(s.to_play,1);assert.equal(s.legalActions().length,57);
  assert.equal(diagrams(s,-1)[0][2],0);
  const valid=[];
  for(const a of s.legalActions()){
    const t=s.clone();t.step(a);assert.equal(t.to_play,-1);
    const [,h]=diagrams(t,1);
    assert.deepEqual(h,d.graph[a]||[]);
    if(h.length>1) valid.push(a);
    tested++;
    // If the defence has just one point, a placement there really does shut down the attacker.
    if(h.length===1){ t.step(h[0]);assert.equal(t.to_play,1);assert.equal(diagrams(t,1)[0][0],0); }
  }
  assert.deepEqual(valid,d.answer<0?[]:[d.answer]);
  if(valid.length){
    assert(d.net.every(v=>v.top===valid[0]));wins++;
    const t=s.clone();t.step(valid[0]);
    for(const b of t.legalActions()){
      const u=t.clone();u.step(b);
      assert.equal(u.to_play,1);assert.equal(u.reserve_white,1);
      u.step(d.graph[valid[0]].find(x=>x!==b));
      if(u.phase===1)u.step(u.legalActions()[0]);
      assert.equal(u.phase,2);u.step(b);
      assert.equal(diagrams(u,-1)[0][2],0);
      const gaps=diagrams(u,1)[1];u.step(u.legalActions().find(a=>!gaps.includes(a)));
      assert.equal(u.to_play,-1);assert.equal(u.reserve_black,4);assert.equal(diagrams(u,-1)[0][0],0);
    }
  }
}
assert.equal(lessons.length,new Set(lessons.map(l=>l.id)).size);
for (const link of essay.matchAll(/href="#lesson\/(\w+)(?:\/(\d+)\/(\d+))?"/g)){
  const route=lessons.find(l=>l.id===link[1]).routes[Number(link[2]||0)];
  assert(route.frames[Number(link[3]||0)],link[0]);
}
assert.equal(drills.length,384);assert.equal(wins,256);assert.equal(three,64);assert.equal(defences,3712);
console.log({lessons:lessons.length,records:Object.keys(games).length,routes,frames,drills:drills.length,tested,wins,replies:wins*56,three,defences});
