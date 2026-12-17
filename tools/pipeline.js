(()=>{
"use strict";
const root=document.getElementById("pipeline-viewer");
const get=s=>root.querySelector(s),list=s=>[...root.querySelectorAll(s)];
const catalog=JSON.parse(get('#pf-json').content.textContent);
const trace=JSON.parse(get('#pf-case-json').content.textContent);
const docs=new Map(catalog.map(p=>[p.id,p]));
let last='09',showFull=false,showCase=false,caseInput=false,current=0;
const set=(id,value)=>get('#pf-'+id).textContent=value;
function prompt(id){
 const p=docs.get(id);if(!p)return;
 last=id;
 list('[data-doc]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.doc===id)));
 get('#pf-choice').value=id;
 set('step',p.id+'   /   '+p.step);set('name',p.title);set('model',p.model);
 set('in',p.inputs+(p.media?' ＋ '+p.media:''));set('out',p.output);set('rule',p.check);
 const allowFull=id!=='00',allowCase=Object.hasOwn(trace.outputs,id);
 if(!allowCase)showCase=false;
 get('#pf-full').hidden=!allowFull;
 get('#pf-trace').hidden=!allowCase;
 get('#pf-request').hidden=!allowCase;
 get('#pf-casenav').hidden=!showCase;
 get('#pf-body').setAttribute('aria-pressed',String(!showCase&&(!showFull||!allowFull)));
 get('#pf-full').setAttribute('aria-pressed',String(!showCase&&showFull&&allowFull));
 get('#pf-trace').setAttribute('aria-pressed',String(showCase&&!caseInput));
 get('#pf-request').setAttribute('aria-pressed',String(showCase&&caseInput));
 set('code',showCase?JSON.stringify(caseInput?trace.inputs[id]:trace.outputs[id],null,2):showFull&&allowFull?p.full:p.body);
 get('#pf-code').scrollTop=0;
 set('copy','复制');set('source',p.source);
 set('fields',(p.fields.length?'输入字段　'+p.fields.join(' · '):'')+(allowFull&&showFull?'　〈 〉为运行时替换的值。':''));
 if(showCase){
  get('#pf-casenav b').textContent='S2　称咖啡豆 · '+(caseInput?'模拟输入':'模拟输出');
  set('use',caseInput?(p.media?'本节点另需'+p.media+'，示例仅列文字字段。':id==='12'?'两组输入分别发送，各自仅含一条反馈。':'下方仅列本次调用接收的字段。'):trace.handoff[id]);
  get('#pf-prev').disabled=id==='01';
  set('next',id==='13'?'回到全图 →':'下一步 →');
  set('fields','本例用于讨论方法。模型输出为模拟值，程序字段按现有规则计算。');
  if(id==='01')set('source','w0  ·  0–10.5 s  ·  e0 去皮 / e1 倒豆 / e2 停倒 / e3 请求展示 / e4 移开标签');
 }
 const btn=get('[data-doc="'+id+'"]'),nav=get('.pf-list');
 if(nav.clientHeight>0){
 const top=btn.getBoundingClientRect().top-nav.getBoundingClientRect().top;
 if(top<0||top+btn.offsetHeight>nav.clientHeight)nav.scrollTop+=top-nav.clientHeight/2;
 }
}
function pane(n){
 current=n;
 get('[data-export="svg"]').textContent=n===3?'导出案例 SVG':'导出 SVG';
 list('[data-screen]').forEach(s=>s.hidden=Number(s.dataset.screen)!==n);
 list('[data-pane]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.pane)===n)));
 if(n===2)prompt(last);
 if(root.getBoundingClientRect().top<(root.classList.contains('embed')?86:0)){
 root.scrollIntoView({block:'start',behavior:'instant'});
 }
}
list('[data-pane]').forEach(b=>b.onclick=()=>{if(b.dataset.pane==='2')showCase=false;pane(Number(b.dataset.pane))});
function open(id,example=false){
 last=id;showCase=example;caseInput=false;pane(2);
 get(example?'#pf-trace':'#pf-body').focus({preventScroll:true});
}
list('[data-prompt]').forEach(g=>{
 g.onclick=()=>open(g.dataset.prompt);
 g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();open(g.dataset.prompt)}};
});
list('[data-doc]').forEach(b=>b.onclick=()=>prompt(b.dataset.doc));
list('[data-m]').forEach(b=>b.onclick=()=>open(b.dataset.m));
list('[data-case]').forEach(g=>{
 g.onclick=()=>open(g.dataset.case,true);
 if(g.tagName==='g')g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();open(g.dataset.case,true)}};
});
get('#pf-choice').onchange=e=>prompt(e.target.value);
get('#pf-example').onclick=()=>pane(3);
get('#pf-walk').onclick=()=>open('01',true);
get('#pf-request').onclick=()=>{showCase=true;caseInput=true;prompt(last)};
get('#pf-trace').onclick=()=>{showCase=true;caseInput=false;prompt(last)};
get('#pf-return').onclick=()=>pane(3);
get('#pf-prev').onclick=()=>open(String(Number(last)-1).padStart(2,'0'),true);
get('#pf-next').onclick=()=>last==='13'?pane(3):open(String(Number(last)+1).padStart(2,'0'),true);
get('#pf-body').onclick=()=>{showCase=false;showFull=false;prompt(last)};
get('#pf-full').onclick=()=>{showCase=false;showFull=true;prompt(last)};
get('#pf-print').onclick=()=>window.print();
get('#pf-copy').onclick=async()=>{
 const el=get('#pf-code'),v=el.textContent;
 try{await navigator.clipboard.writeText(v);set('copy','已复制')}
 catch(e){
 const range=document.createRange();range.selectNodeContents(el);
 const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);
 let ok=false;try{ok=document.execCommand('copy')}catch(e){}
 set('copy',ok?'已复制':'请手动复制');if(ok)sel.removeAllRanges();
 }
};
function download(s,type,filename){
 const a=document.createElement('a'),url=URL.createObjectURL(new Blob([s],{type:type+';charset=utf-8'}));
 a.href=url;a.download=filename;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)
}
get('[data-export="svg"]').onclick=()=>{
 const diagram=get(current===3?'.pf-story svg':'[data-screen="0"] svg').cloneNode(true);
 diagram.querySelectorAll('[data-prompt],[data-case]').forEach(g=>{g.removeAttribute('role');g.removeAttribute('tabindex');g.classList.remove('pf-hit')});
 download(new XMLSerializer().serializeToString(diagram),'image/svg+xml',current===3?'Omni-Proactive-Case.svg':'Omni-Proactive-Pipeline.svg');
};
get('[data-export="case"]').onclick=()=>download(JSON.stringify(trace,null,2)+'\n','application/json','Omni-Proactive-Case.json');
get('[data-export="md"]').onclick=()=>{
 const fence=String.fromCharCode(96).repeat(3);
 const out=['# Omni-Proactive · 标注 Prompt\n\n〈 〉表示运行时需提供的值。媒体文件随相应请求单独传入。'];
 for(const p of catalog)out.push('## '+p.id+'　'+p.title+'　/　'+p.step+'\n\n'+p.model+'　·　'+p.source+'\n\n'+p.check+'\n\n'+p.inputs+(p.media?' ＋ '+p.media:'')+' → '+p.output+'\n\n'+fence+'text\n'+p.full+'\n'+fence);
 download('\uFEFF'+out.join('\n\n'),'text/markdown','Omni-Proactive-Prompts.md');
};
if(matchMedia('(min-width:761px) and (max-width: 1050px)').matches)get('.pf-bottom span').textContent='左右滑动查看全图，点击编号查看 Prompt。';
prompt(last);
function followLink(){
 if(location.hash==='#case'){
  pane(3);
  if(root.classList.contains('embed'))root.scrollIntoView({block:'start',behavior:'instant'});
 }
}
followLink();
window.addEventListener('hashchange',followLink);
})();
