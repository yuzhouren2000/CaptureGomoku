
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const {lessons, games, drills} = JSON.parse($('source').textContent);
  const icons = {
    left: 'M15 5L8 12L15 19', right:'M9 5L16 12L9 19', down:'M5 9L12 16L19 9',
    grid:'M3 3H10V10H3Z M14 3H21V10H14Z M3 14H10V21H3Z M14 14H21V21H14Z',
    out:'M6 18L18 6 M7 6H18V17',
    theme:'M20 15A9 9 0 0 1 9 4A8.6 8.6 0 1 0 20 15Z',
    info:'M12 21A9 9 0 1 0 12 3A9 9 0 1 0 12 21ZM12 11V16M12 7.4V7.8',
    close:'M6 6L18 18M6 18L18 6', list:'M4 6H5M4 12H5M4 18H5M9 6H20M9 12H20M9 18H20',
    begin:'M6 5V19M18 5L11 12L18 19',
    film:'M3 5H21V19H3ZM7 5V19M17 5V19M3 10H7M3 14H7M17 10H21M17 14H21',
    download:'M12 3V15M7 10L12 15L17 10M4 15V20H20V15',
    print:'M6 9V3H18V9M6 17H3V9H21V17H18M6 14H18V21H6ZM17 12H18'
  };
  function icon(id) {
    return '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[id]+'"/></svg>';
  }
  for (const el of document.querySelectorAll('[data-icon]')) el.innerHTML=icon(el.dataset.icon);
  const add=(parent,tag,value='',className='')=>{
    const el=document.createElement(tag);
    if (className) el.className=className;
    el.textContent=value; parent.append(el);return el;
  };
  const set=(id,txt)=>$(id).textContent=txt;
  const flag=(el,value)=>value?el.setAttribute('aria-current','page'):el.removeAttribute('aria-current');
  const number=(k,a,b)=>Math.max(a,Math.min(b,Math.floor(Number(k)||0)));
  const serial=k=>String(k+1).padStart(2,'0');
  const names=p=>p===1?'黑':p===-1?'白':'和';
  const letter=c=>String.fromCharCode(65+c);
  const point=(i,n)=>letter(i%n)+(1+Math.floor(i/n));
  const at=(s,n)=>typeof s==='number'?s:(s.charCodeAt(0)-65)+(Number(s.slice(1))-1)*n;
  const lab=i=>point(i,9);
  let section='lesson',k=0,r=0,j=0,full=false,step=0,display=0,previousStep=0;
  let f,g,frameList,geometry,request;
  const attempted = new Map();
  const hosted=/^https?:$/.test(location.protocol) && /\/theory\/(?:index\.html)?$/.test(location.pathname);
  if(hosted) {
    $('dashboard').href='../';
    $('offline').hidden=false;
  }
  const studioUrl=new URL('studio/', $('dashboard').href);
  const lesson=()=>lessons[k], route=()=>lesson().routes[r], exercise=()=>drills[j];
  const palette=matchMedia('(prefers-color-scheme:dark)');
  let followDevice=true;
  function theme(dark) {
    document.documentElement.dataset.dark=dark?'yes':'no';
    $('theme').setAttribute('aria-label',dark?'切换浅色':'切换深色');
  }
  theme(palette.matches);
  palette.addEventListener('change',e=>{ if(followDevice) theme(e.matches) });
  $('theme').onclick=()=>{followDevice=false;theme(document.documentElement.dataset.dark!=='yes')};
  const help=()=>$('help').showModal();
  $('info').onclick=$('explainCount').onclick=help;
  $('openIndex').onclick=()=>$('directory').showModal();
  for (const b of document.querySelectorAll('[data-close]')) b.onclick=()=>b.closest('dialog').close();
  for(const box of document.querySelectorAll('dialog')) box.onclick=e=>{
    if(e.target===box) {
      const z=box.getBoundingClientRect();
      if(e.clientX<z.left||e.clientX>z.right||e.clientY<z.top||e.clientY>z.bottom) box.close();
    }
  };
  const groups=new Map();
  const directoryLinks=lessons.map((l,i)=>{
    if(!groups.has(l.part)) {
      const el=add($('links'),'div');
      add(el,'h3',l.part); groups.set(l.part,el);
    }
    const link=add(groups.get(l.part),'a');
    add(link,'span',serial(i)); link.append(l.title);link.href='#lesson/'+l.id;
    link.onclick=()=>{$('directory').close();if(location.hash===link.hash) navigate()};
    return link;
  });
  const parts=Array.from(document.querySelectorAll('#article h2'));
  const shortTitle={
    opening:'布局　什么样的三能留住',
    middle:'中盘　两个点能保证什么',
    value:'全局　怎样判断谁占优',
    match:'复盘　一组四的去向',
    2:'二　手子能撑几个回合',
    4:'四　找第二个启动点',
    5:'五　两子残局，数缺口',
    6:'六　三子残局，抢先手',
    7:'七　最后一子怎么封',
    9:'九　领先 27 颗为何还输',
    11:'十一　手子与棋盘大小',
    12:'十二　临局五问'
  };
  const index=parts.map((el,i)=>{
    const a=add($('paperNav'),'a',shortTitle[el.dataset.key]||el.textContent);
    a.title=el.textContent;
    a.href='#read/'+(el.dataset.key||String(i+1));
    a.onclick=()=>{if(location.hash===a.hash) el.scrollIntoView()};
    return a;
  });
  function selectChapter(current){
    for(const tab of document.querySelectorAll('#sections a'))flag(tab,tab.id===current+'Tab');
  }
  let articleTick=false;
  function markArticle(){
    articleTick=false;
    if(section!=='read')return;
    let i=-1;
    for(let a=0;a<parts.length;a++) if(parts[a].getBoundingClientRect().top<135) i=a;
    if(innerHeight+scrollY>=document.documentElement.scrollHeight-2)i=parts.length-1;
    const key=parts[i]?.dataset.key;
    selectChapter(!key?'read':/^\d+$/.test(key)?'ending':key);
    index.forEach((a,m)=>flag(a,m===i));
    if(i>=0 && matchMedia('(min-width:781px)').matches){
      const box=$('paperNav').parentElement;
      const t=index[i].offsetTop;
      if (t+index[i].offsetHeight>box.scrollTop+box.clientHeight||t<box.scrollTop)box.scrollTop=t-40;
    }
  }
  window.addEventListener('scroll',()=>{
    if(!articleTick && section==='read'){articleTick=true; requestAnimationFrame(markArticle)}
  },{passive:true});
  $('print').onclick=()=>window.print();

  // The diagrams are recorded engine positions. Only the blocked gap overlay
  // is recomputed from a diagram, as it is also useful on the removal step.
  function blocked(board,n,col) {
    const answer=new Set(),other=col==='b'?'w':'b';
    for(let i=0;i<n*n;i++){
      if(board[i]!==other) continue;
      for (const [dx,dy] of [[1,0],[0,1],[1,1],[1,-1]]) {
        let sum=0;
        for (const sign of [-1,1]) {
          let x=i%n, y=Math.floor(i/n);
          for(let a=0;a<4;a++){
            x+=dx*sign;y+=dy*sign;
            if(x<0||y<0||x>=n||y>=n||board[x+y*n]!==col) break;
            sum++;
          }
        }
        if(sum>=4)answer.add(i);
      }
    }
    return answer;
  }
  const gradients='<defs><radialGradient id="black" cx=".32" cy=".26" r=".74">'+
    '<stop stop-color="#54585a"/><stop offset=".48" stop-color="#262929"/><stop offset=".87" stop-color="#121415"/><stop offset="1" stop-color="#222324"/></radialGradient>'+
    '<radialGradient id="white" cx=".30" cy=".28" r=".77"><stop stop-color="#fff"/><stop offset=".58" stop-color="#fbfaf4"/><stop offset=".87" stop-color="#e8e5d9"/><stop offset="1" stop-color="#d3cfc0"/></radialGradient></defs>';
  // Enumerate five-cell segments once per board size. A segment with both
  // colours has no immediate use for either side until a stone disappears.
  const geometryCache=new Map();
  function segments(n){
    if(geometryCache.has(n))return geometryCache.get(n);
    const lines=[];
    for(let y=0;y<n;y++)for(let x=0;x<n;x++)for(const [dx,dy] of [[1,0],[0,1],[1,1],[-1,1]]){
      if(x+4*dx<0||x+4*dx>=n||y+4*dy>=n)continue;
      lines.push(Array.from({length:5},(_,t)=>(y+t*dy)*n+x+t*dx));
    }
    geometryCache.set(n,lines);
    return lines;
  }
  function analyse(board,n,p,a=null){
    const counts=[[0,0,0,0,0],[0,0,0,0,0]],best=[new Map(),new Map()];
    let through=0;
    for(const cells of segments(n)){
      if(a!==null&&!cells.includes(a))continue;
      through++;
      let b=0,w=0;
      for(const i of cells){
        if(board[i]==='b')b++;
        if(board[i]==='w')w++;
      }
      if((b&&w)||(!b&&!w))continue;
      const side=(b?1:-1)===p?0:1, amount=b+w, axis=cells[1]-cells[0];
      if(amount<5)counts[side][amount]++;
      if(a!==null && (best[side].get(axis)?.amount||0)<amount)
        best[side].set(axis,{amount,ray:point(cells[0],n)+'-'+point(cells[4],n)});
    }
    const rays=i=>Array.from(best[i].values(),v=>v.ray);
    const words=counts.map(row=>row.map((c,i)=>c?c+' 段'+['','一子','两子','三子','四子'][i]:'').filter(Boolean).join('、')||'无');
    if(a===null)return {counts};
    const note=point(a,n)+' 经过 '+through+' 个五格段。可接'+names(p)+'棋（绿）'+words[0]+'。可截'+names(-p)+'棋（红）'+words[1]+'。'+(counts[0][4]?'落下会收五，图示为收五前。':'');
    return {counts,note,art:{focus:[a],rays:rays(0),warn:rays(1)}};
  }
  let probeArt=null;
  function preview(a){
    if(a===null){renderStep();return}
    if(f.board[a]!=='.'||$('probe').hidden)return;
    const {note,art}=analyse(f.board,g.n,f.p,a);
    probeArt=art;
    display=0;
    modes.forEach(b=>b.setAttribute('aria-pressed','false'));
    $('square').value=String(a);
    $('resetProbe').hidden=false;
    set('effect',note);
    draw();
  }
  $('square').onchange=e=>preview(e.target.value===''?null:Number(e.target.value));
  $('resetProbe').onclick=()=>preview(null);
  function prepareProbe(){
    probeArt=null;
    const enabled=lesson().stage!=='ending'&&!f.done&&f.ph===0;
    $('probe').hidden=!enabled;
    $('wood').classList.toggle('ask',enabled);
    if(!enabled)return;
    $('square').replaceChildren();
    add($('square'),'option','点棋盘空位').value='';
    Array.from(f.board).forEach((s,i)=>{if(s==='.')add($('square'),'option',point(i,g.n)).value=i});
    $('resetProbe').hidden=true;
    set('effect','看这手能接哪些己方棋子、截哪些对方线路。棋谱保持原样。');
  }
  function draw(){
    if(section==='read'||!f)return;
    const W=$('wood').getBoundingClientRect().width;
    if(!W)return;
    const n=g.n, pitch=(W-10)/(n+1.35),m=.5*(W-(n-1)*pitch);
    geometry={m,pitch,W};
    const R=pitch*.447, green='#00604a', red='#a23012', parchment='#fff1cc',text='#594225';
    const b=f.board,art=display===0?probeArt||f.art||{}:{};
    const c=q=>m+pitch*q;
    const pair=i=>[c(i%n),c(Math.floor(i/n))];
    const axy=i=>pair(at(i,n));
    const circle=(x,y,r,attr)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" '+attr+'/>';
    const line=(x,y,X,Y,attr)=>'<path d="M'+x+' '+y+'L'+X+' '+Y+'" '+attr+'/>';
    const label=(x,y,v)=>'<text x="'+x+'" y="'+y+'">'+v+'</text>';
    let v=gradients,grid='',labels='',stones='',over='';
    const edge=W-m,font=Math.max(10.5,Math.min(14,pitch*.41)),ofs=Math.max(8.7,(m-R)*.55);
    for(let a=0;a<n;a++){
      const x=c(a);
      grid+='M'+m+' '+x+'H'+edge+'M'+x+' '+m+'V'+edge;
      labels+=label(x,ofs,letter(a))+label(ofs,x,a+1)+label(x,W-ofs,letter(a))+label(W-ofs,x,a+1);
    }
    v+='<path d="'+grid+'" fill="none" stroke="#704617" stroke-opacity=".72" stroke-width="'+Math.min(1.05,pitch*.038)+'"/>';
    v+='<rect x="'+m+'" y="'+m+'" width="'+(edge-m)+'" height="'+(edge-m)+'" stroke-width="1.15" fill="none" stroke="#714d25"/>';
    v+='<g fill="'+text+'" font-size="'+font+'" font-weight="500" dominant-baseline="central" text-anchor="middle">'+labels+'</g>';
    if(n%2===1){
      const mid=n>>1, h=n>=13?3:2;
      for(const [x,y] of n<=7?[[mid,mid]]:[[mid,mid],[h,h],[n-1-h,h],[h,n-1-h],[n-1-h,n-1-h]]){
        v+=circle(c(x),c(y),pitch*.085,'fill="#704c26"');
      }
    }
    for(let i=0;i<n*n;i++)if(b[i]!=='.'){
      const [x,y]=pair(i),black=b[i]==='b';
      stones+=circle(x+pitch*.026,y+pitch*.054,R,'fill="#592d08" opacity=".28"');
      stones+=circle(x,y,R,'fill="url(#'+(black?'black':'white')+')" stroke="'+(black?'#090b0a':'#a49980')+'" stroke-width=".65" data-stone="'+point(i,n)+'"');
    }
    const stroke=Math.max(1.8,pitch*.073);
    function segment(i,j,color,dash){
      const [x,y]=axy(i),[u,w]=axy(j);
      const dotted=dash?'stroke-dasharray="'+pitch*.20+' '+pitch*.15+'" ':'';
      v+=line(x,y,u,w,'stroke="'+parchment+'" stroke-opacity=".92" stroke-width="'+stroke*2.5+'" stroke-linecap="round"');
      v+=line(x,y,u,w,dotted+'stroke="'+color+'" stroke-width="'+stroke*1.3+'" stroke-linecap="round"');
      for(const z of [at(i,n),at(j,n)]) if(b[z]==='.'){
        const [a,d]=pair(z);
        v+=circle(a,d,pitch*.111,'fill="'+color+'"');
      }
    }
    if(display===0) {
      for(const ray of art.rays||[])segment(...ray.split('-'),green,false);
      for(const ray of art.warn||[])segment(...ray.split('-'),red,true);
      if(f.line.length){
        const light=f.name.startsWith('白');
        for(const i of f.line){
          const [x,y]=pair(i);
          v+=circle(x,y,R*.91,'fill="'+(light?'#fffef3':'#1e221f')+'" opacity=".35" stroke="#4f3c29"');
        }
        segment(f.line[0],f.line[4],green,false);
      }else if(f.gone.length) for(const i of f.gone){
        const [x,y]=pair(i),d=pitch*.23;
        const path='M'+(x-d)+' '+(y-d)+'l'+2*d+' '+2*d+'M'+(x-d)+' '+(y+d)+'l'+2*d+' '+(-2*d);
        v+='<path d="'+path+'" stroke="'+parchment+'" stroke-width="'+stroke*2.2+'"/><path d="'+path+'" stroke="'+red+'" stroke-width="'+stroke*1.35+'" stroke-linecap="round"/>';
      }
      if(f.mark>=0 && b[f.mark]!=='.'){
        const [x,y]=pair(f.mark);
        over+=circle(x,y,pitch*.122,'fill="'+(b[f.mark]==='b'?'#fff2cc':'#8f3518')+'"');
      }
    }
    function ring(i,color,dash=false) {
      const [x,y]=axy(i);
      const rad=b[at(i,n)]==='.'?pitch*.325:pitch*.30;
      const d=dash?'stroke-dasharray="'+pitch*.20+' '+pitch*.085+'"':'';
      over+=circle(x,y,rad,'fill="none" stroke="'+parchment+'" stroke-width="'+stroke*1.95+'" opacity=".88"');
      over+=circle(x,y,rad,'fill="none" stroke="'+color+'" stroke-width="'+stroke*1.24+'" '+d);
    }
    if(display===0) {
      for(const q of art.focus||[])ring(q,green);
      for(const q of art.other||[])ring(q,red,true);
    }
    if(display===1||display===2){
      const black=display===1;
      for(const i of blocked(b,n,black?'b':'w'))ring(i,red,true);
      for(const i of f.h[display-1]){
        const [x,y]=pair(i),rad=pitch*.30;
        over+='<path d="M'+x+' '+(y-rad)+'l'+rad+' '+rad+' -'+rad+' '+rad+' -'+rad+' -'+rad+'Z" fill="'+(black?'#132321':'#fffef5')+'" stroke="'+green+'" stroke-width="'+stroke*1.1+'"/>';
      }
    }
    if(display>=4 && f.grow)for(const i of f.grow[display-4])ring(i,green);
    $('board').setAttribute('viewBox','0 0 '+W+' '+W);
    $('board').innerHTML=v+stones+over;
    const coordlist=col=>Array.from(b,(ch,i)=>ch===col?point(i,n):null).filter(Boolean).join('、')||'无';
    $('board').setAttribute('aria-label',n+' 路，黑子 '+coordlist('b')+'。白子 '+coordlist('w')+'。'+(f.note||''));
  }
  new ResizeObserver(()=>{
    cancelAnimationFrame(request);request=requestAnimationFrame(draw);
  }).observe($('wood'));
  function boardInfo(){
    const record=currentRecord();
    const at=section==='drill'?'drill/'+(j+1):lessonPath();
    studioUrl.hash=new URLSearchParams({study:[record.n,record.rb,record.rw,...record.moves].join('.'),at}).toString();
    $('studio').href=studioUrl.href;
    set('blackBank',f.s[0]);set('whiteBank',f.s[1]);
    set('blackCount','盘上 '+f.s[2]);set('whiteCount','盘上 '+f.s[3]);
    set('size',g.n+' 路 · 初始 '+(g.rb===g.rw?'各 '+g.rb:g.rb+' / '+g.rw)+' 子');
    set('status',f.done?(f.winner?names(f.winner)+'胜':'和棋'):names(f.p)+(f.ph===1?'选线':f.ph===2?'提子':f.z?'再落':'落子'));
    draw();
  }
  const modes=['讲解','黑成五点','白成五点','净盘','黑增组点','白增组点'].map((key,i)=>{
    const b=add($('viewTools'),'button',key);
    b.type='button';b.onclick=()=>{display=i;renderStep()};return b;
  });
  function lessonPath(){
    return 'lesson/'+lesson().id+'/'+r+'/'+(full?'all/':'')+step;
  }
  function updateURL(){
    const url='#'+lessonPath();
    history.replaceState(history.state,'',url);

  }
  function renderStep(){
    const max=frameList.length-1;
    f=frameList[step];
    prepareProbe();
    const latent=f.done||f.ph===1;
    if((latent && (display===1||display===2)) || (!f.grow && display>=4)) display=0;
    modes.forEach((b,i)=>{
      b.setAttribute('aria-pressed',String(display===i));b.disabled=i>=4?!f.grow:Boolean(latent&&(i===1||i===2));
    });
    boardInfo();
    $('slide').max=max;$('slide').value=step;
    $('homeMove').disabled=$('backMove').disabled=!step;
    $('nextMove').disabled=max===0;
    set('stepIndex',step+' / '+max);set('nextText',max===step?'重看':'下一步');
    set('notation',f.name);
    const count=full?step:route().start+step;
    set('where',(full?'全局 · ':'')+'动作 '+count);
    let detail=f.done?'对局结束。'+names(f.winner)+'胜。':names(f.p)+(f.ph===1?'要选出本次收走的五子。':f.ph===2?'可以提掉一颗对方棋子。':f.z?'获得奖励落子。':'接手。');
    if(full && count===route().start)detail='这里是讲解的起点。'+detail;
    if(!f.note && count===0) detail='从空盘开始，依次查看每次落子、选线和提子。';
    set('narration',f.note||detail);
    const body=$('numbers').tBodies[0];
    body.replaceChildren();
    const early=['opening','middle'].includes(lesson().stage) && f.c===0 && !f.done && f.ph===0;
    $('balanceReadout').hidden=!f.grow;
    if(f.grow){
      const pair=fn=>'黑 '+fn(0)+'，白 '+fn(1);
      set('balanceReadout','账面 '+pair(i=>f.s[i]+4*f.info[i][2])+'　·　增组点 '+pair(i=>f.grow[i].length));
    }
    const headers=early?['两子段','三子段','成五点']:['成五点','最多连收','独立四子组'];
    headers.forEach((s,i)=>$('numbers').tHead.rows[0].cells[i+1].textContent=s);
    const rows=early?analyse(f.board,g.n,1).counts.map((row,i)=>[row[2],row[3],f.info[i][0]]):f.info;
    rows.forEach((values,i)=>{
      const row=body.insertRow();
      row.insertCell().innerHTML='<i class="stone '+(i?'wht':'blk')+'"></i>'+(i?'白':'黑');
      values.forEach((value,t)=>row.insertCell().textContent=latent||(t===1&&f.ph===2)?'—':value);
    });
    $('fullReplay').hidden=!g.allowFull;
    set('fullLabel',full?'返回讲解':'全局棋谱');
    $('choices').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',String(!full&&i===r)));
    if(full)set('byline','第 '+Number(g.name.slice(1))+' 局 · 原始棋谱');
    else {
      set('byline',lesson().grade);
      add($('byline'),'span',g.real?'第 '+Number(g.name.slice(1))+' 局 · 训练第 '+g.it+' 轮':lesson().grade==='网络实验'?'对照局面':'构造局面');
    }
    updateURL();
  }
  function chooseRoute(i,idx=0,raw=false){
    r=i;g=games[route().game];
    full=Boolean(raw&&g.allowFull);
    frameList=full?g.frames:route().frames;
    step=number(idx,0,frameList.length-1);
    display=0;
    renderStep();
  }
  function showLesson(raw,id,atIndex){
    const study=lesson();
    const group=lessons.filter(x=>x.stage===study.stage);
    const chapter={opening:'opening',middle:'middle',value:'value',ending:'1'}[study.stage];
    const link=$('sectionArticle');
    const source=history.state?.source;
    link.href=source||'#read/'+chapter;
    link.onclick=source?e=>{e.preventDefault();history.back()}:null;
    set('topic',study.part);set('count',serial(group.indexOf(study))+' / '+group.length);
    set('heading',study.heading);set('lead',study.body);
    set('fact',study.fact);set('factLabel',study.grade==='同盘对照'?'两版网络怎样看':study.grade==='网络实验'?'实验结果':'验证结果');
    $('choices').replaceChildren();
    if(study.routes.length>1) study.routes.forEach((item,i)=>{
      const b=add($('choices'),'button',item.name);
      b.type='button';b.onclick=()=>chooseRoute(i);
    });
    directoryLinks.forEach((link,i)=>flag(link,i===k));
    previousStep=0;
    chooseRoute(number(id,0,study.routes.length-1),atIndex,raw);
  }
  function go(value) {
    if(section!=='lesson')return;
    step=number(value,0,frameList.length-1);renderStep();
  }
  $('slide').oninput=e=>go(e.target.valueAsNumber);
  $('backMove').onclick=()=>go(step-1);
  $('nextMove').onclick=()=>go(step===frameList.length-1?0:step+1);
  $('homeMove').onclick=()=>go(0);
  $('fullReplay').onclick=()=>{
    if(full){chooseRoute(r,previousStep);return}
    previousStep=step;
    const prefix=route().moves.slice(0,step);
    const same=prefix.every((a,i)=>g.moves[route().start+i]===a);
    chooseRoute(r,route().start+(same?step:0),true);
  };

  // Support saved links from the original reader.
  function submit(choice){
    if(section!=='drill'||attempted.has(j))return;
    if(choice!==null && choice>=0 && f.board[choice]!=='.')return;
    attempted.set(j,choice);
    showDrill();
  }
  function explainThird(d,box,selected){
    const a=d.answer,ok=selected===a;
    const prefix=selected===null?'答案':ok?'答对了':'再看一眼';
    box.dataset.success=ok||selected===null?'yes':'no';
    add(box,'h2',prefix+' · 黑 '+lab(a)+' 胜');
    if(selected!==null&&!ok) add(box,'p','若黑先下 '+lab(selected)+'，白走 '+lab(d.counter[selected])+' 就有一套赢法。');
    const intro=d.threat<0?
      '黑先走 '+lab(a)+'，暂时没有成五点。但白无论防哪里，黑都能在第二手做出挡不完的威胁。':
      '黑 '+lab(a)+' 后，白若不挡 '+lab(d.threat)+'，黑就能直接收。白挡这一处，黑再做两个不同的成五点。';
    add(box,'p',intro);
    const label=add(box,'label','试一手白棋','tryLabel');
    const pick=add(label,'select');pick.setAttribute('aria-label','选择白棋应手');
    add(pick,'option','看原局').value='-1';
    const replies=Object.keys(d.responses).map(Number);
    if(d.threat>=0)replies.sort((a,b)=>(b===d.threat)-(a===d.threat));
    for(const y of replies) add(pick,'option','白 '+lab(y)+(d.threat===y?'　挡':'')).value=y;
    const result=add(box,'p','选一个白应手，棋盘会走完前两步，并标出黑的应对。','summary');
    const original=g.moves.slice(),board=f.board;
    const root=()=>{
      g.moves=original;
      f.s=[3,3,11,11];f.board=board;f.mark=-1;
      f.art={focus:[a],other:d.threat<0?[]:[d.threat]};
      if(!ok&&selected!==null)f.art.other.push(selected);
      f.note=intro;
    };
    root();
    pick.onchange=()=>{
      const y=Number(pick.value);
      set('quizType',y<0?'九路残局 · 黑先 · 双方各剩三子':'白应手后 · 黑走 · 双方各剩两子');
      if(y<0){
        root();
        result.textContent='选一个白应手，棋盘会走完前两步，并标出黑的应对。';
      }else{
        const square=Array.from(board);
        square[a]='b';square[y]='w';
        f.board=square.join('');f.mark=y;f.s=[2,2,12,12];
        g.moves=original.concat(a,y);
        const [z,l,r]=d.responses[y];
        const text=z===-1?'白走 '+lab(y)+'，黑在 '+lab(l)+' 收五，提掉白刚落的 '+lab(y)+'，再下 '+lab(r)+'。白已不能做出双威胁。':
          '白走 '+lab(y)+'，黑应 '+lab(z)+'，下一手有 '+lab(l)+' 和 '+lab(r)+' 两处可收。白不能先收，也无法挡完。';
        f.art=z===-1?{focus:[l]}:{focus:[z],other:[l,r],rays:[lab(z)+'-'+lab(l),lab(z)+'-'+lab(r)]};
        f.note=text;result.textContent=text;
      }
      boardInfo();
    };
    if(d.net) add(box,'p','220 版裸网络首选 '+lab(d.net.policy)+'，给胜点 '+(100*d.net.prior).toFixed(2)+'%。搜索 512 次，首选 '+lab(d.net.top)+'。','summary');
  }
  function showDrill(){
    const d=exercise(),selected=attempted.get(j),answered=attempted.has(j);
    const three=Boolean(d.responses);
    const n=9,squares=Array(81).fill('.');
    d.moves.forEach((a,i)=>squares[a]=i%2?'w':'b');
    g={n,rb:14,rw:14,moves:d.moves};
    f={board:squares.join(''),p:1,ph:0,done:0,s:three?[3,3,11,11]:[2,2,12,12],gone:[],line:[],mark:-1};
    display=0;

    const pos=three?j+1-320:j+1;
    const level=three?'三子':'两子';
    set('quizType','九路残局 · 黑先 · 双方各剩'+level);
    set('question',three?'三子残局，黑的唯一胜手是哪里？':'黑下哪里能赢？');
    set('conditions',three?'双方都不能立即收五。只用三颗手子，黑要在白抢先收五之前制造机会。每题只有一个胜点。':
       '双方都没有可立即收五的点，白也没有被堵的四子组。黑必须在第二次落子时收五。每题只有一个胜点，或没有胜点。');
    set('drillNote',(three?'64 题由合法棋序构造，每题均验证过全部 58 种白应手。':'320 题由合法棋序构造，按棋形各取 64 题。')+'答案来自规则证明，网络选择只供对照。刷新后练习记录清空。');
    $('review').href=three?'#lesson/third':'#lesson/fork';
    $('review').innerHTML='复习'+level+'残局 '+icon('right');
    $('none').hidden=three;
    $('setPicker').value=three?'3':'2';
    $('jumpNumber').max=three?'64':'320';
    set('maxNumber',three?'/ 64':'/ 320');
    set('topic',level+'残局');set('count','第 '+pos+' 题');
    $('jumpNumber').value=pos;
    $('answerPoint').replaceChildren();
    squares.forEach((x,i)=>{if(x==='.')add($('answerPoint'),'option',lab(i)).value=i});
    if(selected>=0 && selected!==null)$('answerPoint').value=selected;
    for(const key of ['answerPoint','pick','none','reveal'])$(key).disabled=answered;
    $('wood').classList.toggle('ask',!answered);
    const box=$('feedback');box.replaceChildren();
    let trials=0,correct=0;
    let revealed=0;
    attempted.forEach((u,i)=>{
      if(Boolean(drills[i].responses)!==three)return;
      if(u===null)revealed++;
      else{trials++;if(drills[i].answer===u)correct++}
    });
    set('progress','答对 '+correct+' / '+trials+' 题 · 已看答案 '+revealed+' 题');
    if(answered&&three)explainThird(d,box,selected);
    else if(answered){
      const a=d.answer,ok=selected===a;
      box.dataset.success=ok||selected===null?'yes':'no';
      const answer=a<0?'黑无胜手':'黑 '+lab(a)+' 胜';
      const prefix=selected===null?'答案':ok?'答对了':'再看一眼';
      add(box,'h2',prefix+' · '+answer);
      if(selected!==null && !ok && selected>=0){
        const h=d.graph[selected]||[];
        add(box,'p','你选了 '+lab(selected)+'。'+(h.length?'只留下 '+lab(h[0])+' 这一个成五点，白去堵住就够了。':'这一步没有造出成五点。白随便落一颗，你也无法在下回合收五。'));
      }
      let text;
      if(a<0) {
        text='任意一手最多造出一个成五点。白只要堵住它，双方依次用尽手子，黑先无子可下。';
      }else{
        const h=d.graph[a];
        text='黑下 '+lab(a)+'，可以从 '+h.map(lab).join(' 或 ')+' 收五。白只能挡一处。黑收五后提掉白刚落的那颗子，白就回到没有四子组的状态。再交手，白只能用掉最后一子。';
        f.art={focus:[a],rays:h.map(i=>lab(a)+'-'+lab(i)),other:h};
      }
      if(selected!==null && !ok && selected>=0) {
        f.art=f.art||{other:[]};f.art.other.push(selected);
      }
      f.note=text;add(box,'p',text);
      const net=d.net[0];
      add(box,'p',a<0?'220 版裸网络首选 '+lab(net.policy)+'。本题没有可救的落点。':
        '220 版裸网络首选 '+lab(net.policy)+'，给胜点的概率为 '+(net.prior*100).toFixed(2)+'%。215、220 版各搜索 512 次，都找到了 '+lab(a)+'。','summary');
    }
    boardInfo();
  }
  $('board').onclick=e=>{
    if(!geometry||section==='read')return;
    const {m,pitch,W}=geometry,b=$('board').getBoundingClientRect();
    const col=Math.round(((e.clientX-b.left)/b.width*W-m)/pitch);
    const row=Math.round(((e.clientY-b.top)/b.height*W-m)/pitch);
    if(row>=0&&row<g.n&&col>=0&&col<g.n){
      const a=col+g.n*row;
      if(section==='lesson')preview(a);else submit(a);
    }
  };
  $('none').onclick=()=>submit(-1);
  $('pick').onclick=()=>submit(Number($('answerPoint').value));
  $('reveal').onclick=()=>submit(null);
  $('setPicker').onchange=()=>{location.hash='#drill/'+($('setPicker').value==='3'?321:1)};
  $('jump').onclick=()=>{location.hash='#drill/'+(($('setPicker').value==='3'?320:0)+number($('jumpNumber').value,1,Number($('jumpNumber').max)))};
  $('jumpNumber').onkeydown=e=>{if(e.key==='Enter')$('jump').click()};
  function adjacent(delta) {
    if(section==='lesson'){
      location.hash='#lesson/'+lessons[(k+delta+lessons.length)%lessons.length].id;
    }else if(section==='drill'){
      location.hash='#drill/'+(1+(j+delta+drills.length)%drills.length);
    }
  }
  $('previous').onclick=()=>adjacent(-1);
  $('following').onclick=$('newDrill').onclick=()=>adjacent(1);
  function currentRecord(){
    const moves=section==='drill'?g.moves:full?g.moves.slice(0,step):
      g.moves.slice(0,route().start).concat(route().moves.slice(0,step));
    return {n:g.n,rb:g.rb,rw:g.rw,moves};
  }
  $('export').onclick=()=>{
    const {n,rb,rw,moves}=currentRecord();
    const record=JSON.stringify({n,rb,rw,moves});
    const url=URL.createObjectURL(new Blob([record],{type:'application/json'}));
    const a=document.createElement('a');a.href=url;
    a.download='capture-'+(section==='drill'?exercise().key:lesson().id+'-'+(full?'full':r))+'-'+moves.length+'.json';
    document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),10000);
  };
  function navigate(){
    document.querySelectorAll('dialog[open]').forEach(box=>box.close());
    const [mode,slug,variant,value,offset]=location.hash.slice(1).split('/');
    section=mode==='lesson'||mode==='drill'?mode:'read';
    if(section==='lesson')k=Math.max(0,lessons.findIndex(l=>l.id===slug));
    selectChapter(section==='lesson'?lesson().stage:section==='drill'?'ending':'read');
    $('probe').hidden=true;
    probeArt=null;
    $('playground').hidden=section==='read';
    $('paper').hidden=section!=='read';
    $('lesson').hidden=section!=='lesson'; $('quiz').hidden=section!=='drill';
    $('transport').hidden=$('openIndex').hidden=section!=='lesson';
    $('drillIndex').hidden=section!=='drill';
    $('fullReplay').hidden=true;
    $('wood').classList.remove('ask');
    if(section==='read'){
      const a=index.findIndex(x=>x.hash===location.hash);
      if(history.state?.articleY!=null)window.scrollTo(0,history.state.articleY);
      else if(a<0)window.scrollTo(0,0);else parts[a].scrollIntoView();
      document.title='棋理研究 · 连五收子';markArticle();
    }else{
      window.scrollTo(0,0);
      if(section==='drill'){
        j=number(slug,1,drills.length)-1;
        showDrill();document.title=$('topic').textContent+' '+$('jumpNumber').value+' · 连五收子';
      }else{
        showLesson(value==='all',variant,value==='all'?offset:!slug?7:value);
        document.title=lesson().title+' · 连五收子';
      }
    }
  }
  document.addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.shiftKey||section==='read'||document.querySelector('dialog[open]')||e.target.closest('input,select,textarea'))return;
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();
      const d=e.key==='ArrowLeft'?-1:1;
      if(section==='lesson')go(step+d);else adjacent(d);
    }
  });
  $('article').addEventListener('click',e=>{
    const link=e.target.closest('a[href^="#lesson/"]');
    if(!link||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return;
    e.preventDefault();
    const source=location.hash||'#read';
    history.replaceState({articleY:scrollY},'',source);
    history.pushState({source},'',link.hash);
    navigate();
  });
  for(const t of document.querySelectorAll('#sections a'))t.onclick=()=>{
    if(t.hash===location.hash){
      history.replaceState(null,'',t.hash);
      navigate();
    }
  };
  if('scrollRestoration' in history)history.scrollRestoration='manual';
  window.addEventListener('hashchange',navigate);
  navigate();
})();
