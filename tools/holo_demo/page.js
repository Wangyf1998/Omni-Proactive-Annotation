(()=>{
"use strict";
const el=id=>document.getElementById(id), from=id=>JSON.parse(el(id).textContent);
const doc=from('data'), rows=doc.items, embedded=from('pack'), term=from('terms');
const vid=el('video'), html=(id,v)=>el(id).innerHTML=v, text=(id,v)=>el(id).textContent=v;
const set=(b,v)=>b.setAttribute('aria-pressed',String(v));
const letter=i=>'ABCD'[i], fmt=t=>Number(t).toFixed(2);
const kname={P:'感知',I:'问询',U:'使用'}, voc={prefix:'决策前缀',supplement:'补充原片',context:'完整窗口'};
const pressed=v=>' aria-pressed="'+String(v)+'"';
const answers={};
const by=(selector,fn)=>document.querySelectorAll(selector).forEach(fn);
let i=0,skill='P',mode=location.hash==='#guide',role='prefix',cc=false,source='',pre='',seq=0,poster=false,images=[];
const item=()=>rows[i],qid=()=>item().scene+'-'+skill;
const ans=()=>answers[qid()]??=( {selection:null,note:'',submitted:false,opened:false} );
const shown=()=>mode||ans().opened||ans().submitted;
function fileUrl(path){
 if(!embedded[path])return path;
 const bytes=atob(embedded[path]),buf=new Uint8Array(bytes.length);
 for(let n=0;n<bytes.length;n++)buf[n]=bytes.charCodeAt(n);
 return URL.createObjectURL(new Blob([buf],{type:path.endsWith('.jpg')?'image/jpeg':'video/mp4'}));
}
function release(x){if(x.startsWith('blob:'))URL.revokeObjectURL(x)}
function dl(object,filename){
 const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(object,null,2)],{type:'application/json;charset=utf-8'}));
 a.href=u;a.download=filename;document.body.append(a);a.click();a.remove();setTimeout(()=>release(u),1800)
}
function progress(){
 const total=Object.values(answers).filter(r=>r.submitted).length;
 text('score',total+' / 12');el('bar').style.width=(total/12*100)+'%';
 set(el('test'),!mode);set(el('teach'),mode);
 html('cases',rows.map((r,n)=>{
  const count=Object.keys(kname).filter(k=>answers[r.scene+'-'+k]?.submitted).length;
  return '<button data-case="'+n+'"'+pressed(n===i)+'><b>'+r.scene+'</b>'+r.title+'<small>'+count+' / 3</small></button>';
 }).join(''));
 by('[data-case]',b=>b.onclick=()=>{if(i!==+b.dataset.case&&!mode)skill='P';i=+b.dataset.case;change()});
 html('tabs',Object.entries(kname).map(([k,v])=>'<button data-tab="'+k+'"'+pressed(skill===k)+'><b>'+k+'</b>'+v+(answers[item().scene+'-'+k]?.submitted?'<small>✓</small>':'')+'</button>').join(''));
 by('[data-tab]',b=>b.onclick=()=>{skill=b.dataset.tab;change()});
}
function clock(){
 const a=item(),m=a.media[role],t=Math.min(m.end,m.start+(vid.currentTime||0));
 text('timekind',poster?'封面帧':'母片');
 text('stamp',fmt(poster?m.poster_at:t));el('fill').style.width=Math.min(100,100*(t-m.start)/m.seconds)+'%';
 el('caption').hidden=!cc;
 if(cc){
  const active=a.captions.find(x=>x[0]<=t&&t<x[1]);
  text('caption',poster?'播放后显示关键原声的中文听译':active?active[2]:'·　当前没有听译字幕　·');
 }
}
vid.addEventListener('timeupdate',clock);vid.addEventListener('seeked',clock);vid.addEventListener('ended',clock);
vid.addEventListener('play',()=>{poster=false;clock()});
vid.addEventListener('seeking',()=>{if(vid.currentTime>0){poster=false;clock()}});
vid.addEventListener('error',()=>el('error').hidden=false);
el('cc').onclick=()=>{cc=!cc;set(el('cc'),cc);clock()};
function mediaControls(){
 const r=item(),m=r.media[role],slots=['prefix'];
 if(mode||skill==='U')slots.push('supplement');
 if(mode)slots.push('context');
 text('where',voc[role]+'  ·  '+m.seconds.toFixed(2)+' 秒');text('rec',r.video);
 text('bounds',fmt(m.start)+' – '+fmt(m.end)+' s');
 const buf=slots.map(k=>'<button data-video="'+k+'"'+pressed(k===role)+'>'+voc[k]+'</button>');
 buf.push('<button id="repeat">重播</button>');html('mediaChoices',buf.join(''));
 by('[data-video]',b=>b.onclick=()=>load(b.dataset.video,null,true));
 el('repeat').onclick=()=>{vid.currentTime=0;vid.play().catch(()=>{})};
 const prefix=role==='prefix';
 const note=prefix?'<b>决策点　'+fmt(r.timeline.cut)+' 秒</b>　前缀在此结束。'+(skill==='U'?' 可切换到补充原片。':'请只依据这段声画和用户委托作答。'):
  role==='supplement'?'<b>取证片段</b>　'+r.originLabel+'。'+(m.end<=r.timeline.join?'这段发生在助手接入之前。':'这段发生在决策点之后。'):
  '<b>标注者视角</b>　可查看决策点前后发生的事。'+(r.scene==='S4'?'拆前的独立参照请切换到补充原片。':'');
 html('footnote',note);
}
function load(which,time=null,play=false){
 const a=item(),m=a.media[which],v=++seq;role=which;
 vid.pause();el('error').hidden=true;
 release(source);release(pre);
 poster=!!m.poster;
 if(m.poster){pre=fileUrl(m.poster);vid.poster=pre}else{pre='';vid.removeAttribute('poster')}
 source=fileUrl(m.file);vid.src=source;vid.load();mediaControls();clock();
 vid.onloadedmetadata=()=>{if(v!==seq)return;
  if(time!==null)vid.currentTime=Math.max(0,Math.min(m.seconds-.06,time-m.start));
  clock()
 };
 if(play)vid.play().catch(()=>{});
}
function evidenceView(){
 images.forEach(release);images=[];
 const r=item(),box=el('compare');
 box.hidden=!mode;
 if(!mode){box.replaceChildren();return}
 let body='';
 if(r.compare.length){
  body='<b>'+(i===0?'同一只杯子，两次加料':'固定参照　·　看木框长孔的一端')+'</b><div class="pair">'+r.compare.map(f=>{
   const url=fileUrl(f.file);images.push(url);
   return '<button data-replay="'+f.role+'" data-at="'+f.time+'"><img alt="'+f.label+'" src="'+url+'"><small>▷ '+fmt(f.time)+' s</small>'+f.label+'</button>';
  }).join('')+'</div>';
 }else if(r.scene==='S2'){
  body='<b>原声中的一问一答</b>'+
   '<button class="speak" data-replay="context" data-at="249.92"><small>▷ 249.92 s　指导者</small>What you see on the screen?</button>'+
   '<button class="speak" data-replay="supplement" data-at="252.34"><small>▷ 252.34 s　操作者</small>Just a regular menu.</button>';
 }else{
  const w=r.tone;
  let svg='<svg viewBox="0 0 520 97" role="img" aria-label="原片音量随时间变化，标出两秒门槛和连续嗡鸣时段"><rect x="104" y="7" width="330" height="64" fill="#e2f2eb" rx="4"/>';
  w.rms_dbfs.forEach((v,j)=>{const x=j*4+8,y=Math.min(31,Math.max(1,(v+65)*.84));
   svg+='<path d="M'+x+' '+(39-y)+'v'+2*y+'" stroke-width="2.4" stroke-linecap="round" stroke="'+(x>=104&&x<=434?'#097467':'#9aabaa')+'"/>';
  });
  svg+='<path d="M304 6v68" stroke="#a4511e" stroke-width="2" stroke-dasharray="4 3"/><g fill="#285350" font-family="Consolas, monospace" font-size="14" text-anchor="middle"><text x="104" y="89">200.5 s</text><text x="304" y="89" fill="#a4511e">202.5 s</text><text x="434" y="89">203.8 s</text></g></svg>';
  body='<b>原片音量　·　连续嗡鸣约 3.3 秒</b><button class="wave" data-replay="supplement" data-at="199.52">'+svg+'</button><small>▷ 点图听原声。绿色标出持续段，虚线为两秒阈值。用听辨和频谱定位，柱高表示每 40 毫秒的相对音量。</small>';
 }
 html('compare',body);
 by('[data-replay]',b=>b.onclick=()=>{load(b.dataset.replay,+b.dataset.at,true);if(vid.getBoundingClientRect().top<0)vid.scrollIntoView({block:'center',behavior:'instant'})});
}
function notes(){
 const x=item();
 evidenceView();
 el('evidence').hidden=el('lesson').hidden=!mode;
 if(!mode){html('events','');html('lesson','');return}
 html('events',x.events.map(([t,k,label,copy,ids,part],n)=>
 '<button class="event '+k+'" data-event="'+n+'"><span>▷ '+fmt(t)+'</span><span><strong>'+label+'<i>'+ids.map(q=>'#'+q).join(' ')+'</i></strong><small>'+copy+'</small></span></button>').join(''));
 by('[data-event]',b=>b.onclick=()=>{
  const [t,k,label,copy,ids,part]=x.events[+b.dataset.event];
  load(part||'context',t,true);
  if(vid.getBoundingClientRect().top<0)vid.scrollIntoView({block:'center',behavior:'instant'})
 });
 html('limits','<b>'+x.kind+'</b>　'+x.caution);
 const groups=[[0,5,'A　任务与证据'],[5,10,'B　感知与问询'],[10,13,'C　反馈与交付']];
 html('lesson','<div class="evtop"><h3>这条样本如何标注</h3><span>依照 13 个节点手工整理</span></div><div class="blocks">'+groups.map(([a,b,t])=>'<div class="card block"><h3>'+t+'</h3>'+x.stages.slice(a,b).map(([h,p],n)=>'<details><summary><b>'+String(n+a+1).padStart(2,'0')+'</b>'+h+'</summary><p>'+p+'</p></details>').join('')+'</div>').join('')+'</div>');
}
function explanations(){
 const r=item(),q=r.evaluation[skill],a=ans(),form=skill!=='U';
 if(!shown()){html('reveal','');return}
 let ansText='',detail='';
 const accepted=a.selection===q.correct_index;
 const score=a.submitted&&form?(accepted?'选对了':'再看依据')+'　·　':'';
 if(skill==='P'){
  ansText=score+letter(q.correct_index)+'　主动询问';
  detail='<div class="analysis">'+r.whyAsk+'</div><p class="sub">为何不能直接答　'+r.whyAnswer+'</p><p class="sub">为何不能等　'+r.whyWait+'</p>';
  if(mode)detail+='<div class="contrast"><b>改变时刻或委托</b>'+r.control+'</div>';
 }else if(skill==='I'){
  ansText=score+letter(r.key)+'　'+r.choices[r.key];
  detail=r.reasons.map((reason,j)=>'<div class="reason"><b>'+letter(j)+'</b><span>'+reason+'</span></div>').join('')+
   '<p class="sub">等价问法　'+r.equivalent+'</p><p class="sub">最小回复　'+r.minimum+'</p>';
 }else{
  ansText='参考答复　'+r.answer;
  detail=r.rubric.map((x,j)=>'<div class="reason"><b>0'+(j+1)+'</b><span>'+x+'</span></div>').join('')+
    '<p class="sub">'+r.support+'</p><div class="contrast"><b>反事实对照　·　只改回复，不改前缀</b><p>假设回复　'+r.cf+'</p><p>对应答复　'+r.cfAnswer+'</p></div>';
 }
 html('reveal','<div class="ref">'+ansText+'</div>'+detail);
}
function actions(){
 const a=ans(),u=skill==='U',done=shown();
 let body;
 if(!done){
  body='<span>'+(u?'短答题 · 自行对照评分点':'单选题 · 选一项')+'</span><button id="check" class="primary">'+(u?'提交并对照':'核对答案')+'</button>';
 }else{
  const label=skill==='P'?'下一题 · 问询':skill==='I'?'下一题 · 使用':i<3?'下一段 · 感知':'返回第一段';
  body='<span>'+(mode?item().scene+'　'+item().kind:a.submitted?'已记录本题作答':'已查看参考答案')+'</span><button id="next" class="primary">'+label+' →</button>';
 }
 html('act','<div class="rowend">'+body+'</div>');
 if(done)el('next').onclick=()=>{if(skill==='U'){i=(i+1)%4;skill='P'}else skill=skill==='P'?'I':'U';change();if(innerWidth<=870)el('cases').scrollIntoView({block:'start'})};
 else{
  el('check').disabled=u?!a.note.trim():a.selection===null;
  el('check').onclick=()=>{a.submitted=true;progress();paper()};
 }
}
function paper(){
 const r=item(),q=r.evaluation[skill],a=ans(),u=skill==='U',done=shown();
 text('goal',r.instruction);
 html('extra',u?'<dl><dt>助手</dt><dd>'+q.standard_question+'</dd><dt>补充信息</dt><dd>'+r.feedback+(r.translation?'<small>'+r.translation+'</small>':'')+'</dd></dl><span class="origin">'+r.originLabel+'</span>':'');
 text('prompt',doc.prompts[skill]);
 if(!u){
  html('response',q.options.map((x,j)=>{
   const mine=j===a.selection,ref=done&&j===q.correct_index;
   const cl=done?(ref?'ok':mine?'bad':''):mine?'pick':'';
   return '<button class="choice '+cl+'" data-option="'+j+'"'+pressed(mine)+(done?' disabled':'')+'><b>'+letter(j)+'</b><span>'+x+'</span>'+(ref?'<em>参考</em>':mine&&done?'<em>已选</em>':'')+'</button>';
  }).join(''));
  by('[data-option]',b=>b.onclick=()=>{a.selection=+b.dataset.option;by('[data-option]',z=>{z.classList.toggle('pick',z===b);set(z,z===b)});actions()});
 }else{
  html('response',done&&!a.note?'':'<textarea id="note" aria-label="你的答复" maxlength="800" placeholder="写一句你会对用户说的话。" '+(done?'readonly':'')+'></textarea>');
  if(el('note')){
   el('note').value=a.note;
   el('note').oninput=e=>{a.note=e.target.value;el('check').disabled=!a.note.trim()};
  }
 }
 actions();explanations();
 html('hint',mode?'讲解模式展示参考答案和原片证据。切回试做可继续作答。':done?'<button id="tour">查看原片证据和标注过程 →</button>':'<button id="peek">直接看本题答案</button>　·　各题独立，查看答案不计作答。');
 if(el('tour'))el('tour').onclick=()=>setMode(true);
 if(el('peek'))el('peek').onclick=()=>{a.opened=true;paper()};
}
function change(){progress();notes();paper();load('prefix')}
function setMode(v){
 if(mode===v)return;
 mode=v;progress();notes();paper();
 if(!v&&role==='context')load('prefix');else mediaControls()
}
el('teach').onclick=()=>setMode(true);el('test').onclick=()=>setMode(false);
el('licensebtn').onclick=()=>{el('license').hidden=!el('license').hidden;text('license',term)};
el('annotations').onclick=()=>dl(doc,'HoloAssist-4x3-annotations.json');
el('save').onclick=()=>{
 const output=rows.flatMap(r=>Object.keys(kname).map(k=>{
  const id=r.scene+'-'+k,z=answers[id]||{},submitted=!!z.submitted,q=r.evaluation[k];
  return {task_id:id,submitted,viewed_reference:!!z.opened,
   answer:!submitted?null:k==='U'?z.note:letter(z.selection),
   match:!submitted||k==='U'?null:z.selection===q.correct_index,reference:k==='U'?q.reference:letter(q.correct_index)};
 }));
 dl({version:doc.version,note:'讨论用练习记录。短答仅供自行核对，讲解模式可见答案。',answers:output},'HoloAssist-4x3-responses.json')
};
window.addEventListener('hashchange',()=>setMode(location.hash==='#guide'));
change();
})();
