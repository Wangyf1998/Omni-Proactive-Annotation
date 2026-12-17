"""Portable, offline review of annotation batches. python -m omni.review_v2 RUN_DIR"""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path


def _media(root, relative, cache):
    path = Path(relative)
    if path.is_absolute() or path.drive or ".." in path.parts or path.suffix.lower() != ".mp4":
        raise ValueError(f"Invalid clip name {relative!r}")
    clip = (root / path).resolve(strict=True)
    if not clip.is_relative_to(root) or not clip.is_file():
        raise ValueError("Clip outside batch")
    raw = clip.read_bytes()
    if len(raw) < 12 or raw[4:8] != b"ftyp":
        raise ValueError(f"Not an MP4 file {relative!r}")
    key = hashlib.sha256(raw).hexdigest()
    if key not in cache:
        cache[key] = base64.b64encode(raw).decode("ascii")
    return key


def render(root):
    root = Path(root).expanduser().resolve()
    data = json.loads((root / "annotations.json").read_text(encoding="utf-8-sig"))
    clips = {}
    info = {k: data.get(k) for k in ("run_id", "calls", "models", "items", "summary")}
    for x in info["items"]:
        times = [x[k] for k in ("start", "join", "cut", "use_end", "end")]
        a, j, c, u, b = times
        if not (all(map(math.isfinite, times)) and 0 <= a <= j < c <= u <= b + .2):
            raise ValueError(f"Invalid timestamps for {x['id']}")
        for k in ("media", "prefix_mp4", "usage_mp4"):
            x[k] = _media(root, x[k], clips)
        if x["media"] == x["prefix_mp4"] and (j > a or c < b):
            raise ValueError(f"Full clip used as decision input for {x['id']}")
        if x["media"] == x["usage_mp4"] and (j > a or u < b - .2):
            raise ValueError(f"Full clip used as restricted feedback input for {x['id']}")
    payload = json.dumps(info, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    files = "".join(
        f'<script type="application/octet-stream" id="mp4-{k}">{v}</script>' for k, v in clips.items()
    )
    page = PAGE.replace("%%FILES%%", files).replace("%%DATA%%", payload)
    dest = root / "preview.html"
    dest.write_text(page, encoding="utf-8")
    return dest


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src blob:; base-uri 'none'; form-action 'none'">
<title>主动追问 · 声画标注复核</title>
<style>
*{box-sizing:border-box}
:root{--ink:#182e3c;--teal:#006f67;--soft:#e3f3ef;--sub:#556977;--line:#d7e1e5;--warm:#8c4912;--light:#fff1db}
body{background:#f1f5f7;color:var(--ink);font:15px/1.63 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;margin:0}
main{max-width:1450px;margin:auto;padding:24px clamp(12px,3vw,46px) 42px}
h1,h2,h3,p,ul{margin:0}h1{font-size:clamp(23px,2.3vw,31px);letter-spacing:.03em}
h2{font-size:18px;line-height:1.55}h3{font-size:15px}ul{padding-left:20px}
section,article,aside,header,div,button,details{min-width:0;overflow-wrap:anywhere}
small,.sub,footer{font-size:13px;color:var(--sub)}
code,time,.mono{font:500 .94em/1.4 ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums}
button,select,textarea{font:inherit;color:inherit}
button,select{cursor:pointer;background:white;border:1px solid var(--line);border-radius:9px;padding:8px 13px}
button:not(:disabled):hover,select:hover{border-color:var(--teal)}
button:focus-visible,select:focus-visible,summary:focus-visible,textarea:focus-visible,video:focus-visible{outline:3px solid #338dc7;outline-offset:3px}
button:disabled{cursor:default}summary{cursor:pointer;font-weight:650}
.row{display:flex;align-items:center;gap:8px 14px;justify-content:space-between;flex-wrap:wrap}
.brand{display:flex;gap:9px;align-items:center;color:var(--teal);font-size:12px;letter-spacing:.15em;font-weight:750}
.wave{display:flex;align-items:center;gap:3px}.wave em{background:currentColor;border-radius:3px;width:4px;height:8px}
.wave em:nth-child(2){height:18px}.wave em:nth-child(3){height:12px}
.pill{display:inline-block;padding:3px 9px;border-radius:6px;color:var(--warm);font-weight:600;font-size:12px;background:var(--light)}
.pill.ok{background:var(--soft);color:var(--teal)}
.stats{display:flex;gap:24px}.stats div{display:grid}.stats b{font-size:21px;line-height:1.3;font-variant-numeric:tabular-nums}
nav{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:18px 0 14px}
nav button{text-align:left;padding:14px 16px;line-height:1.5;border-radius:13px}
nav span{color:var(--teal);margin-right:8px}nav b{font-size:16px}nav small{display:block;margin-top:4px;font-size:12px}
nav button[aria-pressed=true]{background:#173d48;border-color:#173d48;color:white}
nav [aria-pressed=true] small,nav [aria-pressed=true] span{color:#a9e8db}
.panel{border:1px solid var(--line);background:white;border-radius:14px;padding:18px}
.task{margin-bottom:14px}.task h2{font-size:19px;margin-top:2px}
.tag{color:var(--teal);font-size:13px;font-weight:700}.task select{max-width:100%;font-size:13px}
.grid{display:grid;grid-template-columns:minmax(0,1.17fr) minmax(0,1fr);gap:14px;align-items:start}
.col{display:grid;gap:12px}.group{margin-top:12px}.player{margin-top:13px;overflow:hidden;border-radius:10px;background:#0b1922}
video{display:block;width:100%;aspect-ratio:16/9;max-height:58vh;object-fit:contain}
.error{padding:10px;color:#ffe4b9}.times{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-top:9px;font-size:13px}
.rail{position:relative;border-radius:8px;background:#cdd8dc;margin:13px 0 7px;height:9px;overflow:hidden}
.rail i{position:absolute;top:0;bottom:0}.pre{background:#168b7c}.added{background:#ea9b43}
.rail .head{width:3px;transform:translateX(-1px);background:#172c40;box-shadow:0 0 0 1px white}
.steps{display:flex;gap:7px;flex-wrap:wrap}.steps button{font-size:12px;padding:4px 8px;background:#f8fafb}
.steps time{margin-left:6px}.steps button.hot{color:var(--teal);border-color:#87bbae;background:var(--soft)}
.tabs{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;padding:4px;border-radius:10px;background:#edf2f5}
.tabs button{background:transparent;border-color:transparent;color:var(--sub);padding:7px 4px}
.tabs button[aria-pressed=true]{background:white;color:var(--teal);border-color:#d5e3e4;font-weight:700;box-shadow:0 2px 4px #172c400b}
.question{margin:16px 0 10px;font-size:17px}
.choice{display:flex;align-items:flex-start;text-align:left;gap:10px;margin-top:8px;width:100%;padding:10px 12px}
.choice b{min-width:24px;font:600 13px/24px ui-monospace,Consolas,monospace;text-align:center;background:#edf2f5;border-radius:6px}
.choice[aria-pressed=true]{border-color:var(--teal)}.choice[aria-pressed=true] b,.choice.right b{background:var(--teal);color:white}
.choice.right{background:var(--soft);border-color:#7abbad}.choice.wrong{background:var(--light);border-color:#e0ad71}
.choice small{white-space:nowrap;color:var(--teal);margin-left:auto;font-size:12px;line-height:24px}
.btn{font-weight:600;color:var(--teal);background:white;border-color:#9ebdb7;width:100%;margin-top:13px}
.primary{color:white;background:var(--teal);border-color:var(--teal)}.primary:hover{background:#004f48}
.note{background:#f1f5f7;border-radius:9px;margin-top:10px;padding:11px 13px;font-size:14px;white-space:pre-wrap}
.note strong{display:block;font-size:13px;margin-bottom:3px;color:var(--teal)}
.note.answer{background:#eaf7f3}.note.warn{background:#fff5e6}.note.warn strong{color:var(--warm)}
.note p+p,.note li+li{margin-top:5px}
textarea{display:block;resize:vertical;min-height:98px;border:1px solid var(--line);width:100%;padding:10px;border-radius:10px}
.review{margin-top:14px}.review summary{color:var(--teal)}.review[open]>summary{margin-bottom:16px}
.events{display:grid;gap:7px;max-height:470px;overflow:auto;padding:4px}
.event{display:flex;text-align:left;gap:12px;font-size:14px;padding:10px}.event span{min-width:86px;white-space:nowrap}
.event small{display:block;color:var(--teal);font-size:12px}.event.live{border-color:#65ae9d;background:var(--soft)}
.event:disabled{opacity:.72}.auditmeta{font-size:13px;margin-top:15px;padding-top:12px;border-top:1px solid var(--line)}
.auditmeta code{display:inline-block;margin:3px 6px 0 0;background:#f2f6f7;padding:3px 7px;border-radius:4px}
footer{padding-top:20px}.models{font-size:13px;color:var(--sub);padding-top:10px}
@media(min-width:1000px){.col{position:sticky;top:14px}}
@media(max-width:940px){nav{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.grid{grid-template-columns:1fr}.panel{padding:14px}nav button{padding:11px}nav b{font-size:14px}.stats{gap:15px}.stats b{font-size:18px}.task h2{font-size:17px}}
@media(max-width:540px){body{font-size:14px}.stats{width:100%;justify-content:space-between}nav small{font-size:11px}nav span{display:block}nav button{padding:9px}.tabs button{font-size:14px}.choice{padding:9px}.events{max-height:none}.event{gap:5px}}
</style>
</head>
<body>
<main>
<header class="row">
<div><div class="brand"><span class="wave" aria-hidden="true"><em></em><em></em><em></em><em></em></span>OMNI-PROACTIVE</div>
<div class="row"><h1>主动追问试标</h1><span class="pill">未经人工复核</span></div></div>
<div class="stats" id="stats"></div>
</header>
<section id="batchInfo" class="panel group" hidden></section>
<nav id="scenes" aria-label="四种信息缺口"></nav>
<section id="main"></section>
<footer>
<div class="row"><span>试标答案和模型独立判断分开展示。播放器与证据按钮用母片时间，模型笔记中的时间以窗口起点为零。</span><code id="run"></code></div>
<details class="models"><summary>标注模型与材料来源</summary><div id="models"></div>
<p>用户委托由模型生成。原片保留现场声画。重构回复只在使用题中提供。自测结果仅保存在当前页面内。</p></details>
</footer>
</main>
%%FILES%%
<script type="application/json" id="payload">%%DATA%%</script>
<script>
'use strict';
const $=id=>document.getElementById(id),data=JSON.parse($('payload').textContent);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const arr=x=>Array.isArray(x)?x:[], items=arr(data.items), sec=n=>Number(n).toFixed(2)+' s';
const scenes={S1:'操作历史缺失',S2:'观测范围受限',S3:'物理状态不可直接感知',S4:'信息不一致'};
const labels={p:'感知',i:'问询',u:'使用'}, statuses={review:'自动质检通过',disputed:'有争议 · 未通过自动质检',controlled:'受控构造'};
const origins={authored:'依据原片重构的回复',grounded:'依据原片重构的最小回复',recorded_requested:'原片应请求补充',recorded_spontaneous:'原片自发补充'};
const kinds={audio:'声音',video:'画面',both:'声画'}, letters='ABCD';
const actions={ASK:'立刻追问，获取关键事实',WAIT:'继续等待，观察已有过程',ANSWER:'现有证据足够，直接回答'};
const clips=new Map();
function playable(key){
  if(!clips.has(key)){
    const bytes=atob($('mp4-'+key).textContent),raw=new Uint8Array(bytes.length);
    for(let j=0;j<bytes.length;j++)raw[j]=bytes.charCodeAt(j);
    clips.set(key,URL.createObjectURL(new Blob([raw],{type:'video/mp4'})));
  }
  return clips.get(key);
}
function byScene(s){return items.filter(x=>x.scene===s)}
function count(x){return ['p','i','u'].filter(k=>x[k]?.answer||k==='i'&&arr(x.i?.options).length===4&&Number.isInteger(x.i.correct)).length}
let scene=Object.keys(scenes).find(k=>byScene(k).length)||'S1',index=0,mode='p',reveal=true;
const current=()=>byScene(scene)[index];
const pill=(word,ok=false)=>'<span class="pill'+(ok?' ok':'')+'">'+esc(word)+'</span>';
function box(title,body,style=''){
  return body?'<div class="note '+style+'"><strong>'+esc(title)+'</strong>'+body+'</div>':'';
}
const note=(title,text,style)=>box(title,esc(text),style);
const list=values=>arr(values).length?'<ul>'+values.map(t=>'<li>'+esc(t)+'</li>').join('')+'</ul>':'';
const lines=values=>values.map((s,n)=>'<p><b>'+letters[n]+'</b>　'+esc(s)+'</p>').join('');
function header(){
  const n=new Set(items.filter(x=>count(x)===3).map(x=>x.scene)).size;
  $('stats').innerHTML=[[n+' / 4','场景含三项标注'],[items.reduce((s,x)=>s+count(x),0),'试标题'],[data.calls??'—','API 请求']].map(([a,b])=>'<div><b>'+esc(a)+'</b><small>'+b+'</small></div>').join('');
  $('run').textContent=data.run_id||'';
  const h=data.summary;
  if(h){
    const pass=items.filter(x=>x.status==='review').length;
    $('batchInfo').hidden=false;
    $('batchInfo').innerHTML='<b>自动流程测试　'+pass+' / 4 类通过自动质检</b>'+
      '<p class="sub">索引 '+h.index_size+' 个窗口，模型初筛返回覆盖 '+h.screen_returned+' 个窗口，取片 '+h.video_candidates+' 条，完成三项标注 '+h.fully_annotated+' 条。每类展示程序排序首位的完整记录。争议样本仅供诊断，三项标注齐全不等于通过。</p>'+
      '<p class="sub">本次自动流程 '+h.api_attempts+' 次请求，先前已隔离的试验占用 '+h.previous_reserved+' 次。总计 '+h.overall_reserved+' / '+h.limit+' 次。三项任务均使用真实前缀，使用题另给依据原片重构的文字反馈。</p>';
  }
  const m=data.models||{};
  $('models').innerHTML='<p>语言模型　<code>'+esc(m.text)+'</code>　声画模型　<code>'+esc(m.omni)+'</code></p>';
}
function nav(){
  $('scenes').innerHTML=Object.entries(scenes).map(([k,name])=>{
    const a=byScene(k);
    return '<button aria-pressed="'+(scene===k)+'" data-scene="'+k+'"><span class="mono">'+k+'</span><b>'+name+'</b><small>'+
      (a.length?a.length+' 条视频 · '+a.reduce((n,x)=>n+count(x),0)+' 道题':'暂无试标')+'</small></button>';
  }).join('');
  document.querySelectorAll('[data-scene]').forEach(b=>b.onclick=()=>{scene=b.dataset.scene;index=0;mode='p';draw()});
}
function clock(id,x){
  const full=id==='full',post=!full&&mode==='u';
  const a=full?x.start:x.join,b=full?x.end:post?x.use_end:x.cut;
  const src=full?x.media:post?x.usage_mp4:x.prefix_mp4;
  const pct=t=>Math.max(0,Math.min(100,(t-a)/(b-a)*100));
  const seg=(cls,l,r)=>'<i class="'+cls+'" style="left:'+pct(l)+'%;width:'+(pct(r)-pct(l))+'%"></i>';
  const marks=[['窗口开始',full&&a<x.join?a:null],['助手接入',x.join],['决策截点',x.cut],['补充可用',post||full?x.available:null],['窗口结束',full?x.end:null]];
  return '<div class="player"><video controls preload="metadata" playsinline aria-label="'+(full?'完整原片':post?'补充后的输入':'决策前缀')+'" id="'+id+'" src="'+esc(playable(src))+'" data-base="'+a+'" data-end="'+b+'"></video><p id="'+id+'Err" class="error" hidden>此浏览器未能解码视频，请用支持 MP4 的浏览器打开。</p></div>'+
    '<div class="times"><span>原片　<time id="'+id+'Time">'+sec(a)+'</time></span><small>当前片段　<time>'+sec(b-a)+'</time></small></div>'+
    '<div class="rail">'+seg('pre',x.join,x.cut)+seg('added',x.cut,x.available??x.cut)+'<i class="head" id="'+id+'Head"></i></div>'+
    '<div class="steps" id="'+id+'Marks">'+marks.filter(([_,t])=>Number.isFinite(t)&&t>=a&&t<=b+.01).map(([name,t])=>'<button data-time="'+t+'" class="'+(t===x.cut?'hot':'')+'">'+name+'<time>'+sec(t)+'</time></button>').join('')+'</div>';
}
function connect(id){
  const v=$(id),a=Number(v.dataset.base),b=Number(v.dataset.end);
  const ev=id==='full'?[...document.querySelectorAll('.event:not(:disabled)')]:[];
  function tick(){
    const t=Math.min(b,a+v.currentTime);
    $(id+'Time').textContent=sec(t);
    $(id+'Head').style.left=(100*(t-a)/(b-a))+'%';
    ev.forEach((btn,n)=>btn.classList.toggle('live',+btn.dataset.time<=t+.005&&(!ev[n+1]||+ev[n+1].dataset.time>t+.005)));
  }
  v.ontimeupdate=tick;v.onseeked=tick;
  v.onerror=()=>$(id+'Err').hidden=false;
  v.onplay=()=>document.querySelectorAll('video').forEach(p=>{if(p!==v)p.pause()});
  [...$(id+'Marks').querySelectorAll('button'),...ev].forEach(btn=>btn.onclick=()=>{
    v.pause();v.currentTime=Math.max(0,Number(btn.dataset.time)-a);tick();
  });
  tick();
}
function input(x){
  const post=mode==='u',txt=post&&['authored','grounded'].includes(x.origin);
  $('left').innerHTML='<div class="panel"><div class="row"><h2>'+(post&&!txt?'前缀与补充声画':'助手可见的前缀')+'</h2><small>'+esc(x.dataset)+' · '+esc(x.video)+'</small></div>'+
    clock('input',x)+'<p class="sub group">'+(post?(txt?'原片播放到决策截点。新证据来自重构的文字回复。':'绿色为决策前缀，橙色为后续提供的现场声画。'):'感知和问询共用同一段独立剪出的前缀。播放在决策截点结束。')+'</p></div>'+
    '<button class="btn" id="openFull">展开完整原片与证据时间轴</button>';
  connect('input');
  $('openFull').onclick=()=>{$('audit').open=true;$('audit').scrollIntoView({block:'start'})};
}
function answers(x){
  if(mode==='p'){
    const p=x.p||{},q=x.blind||{};
    const states=arr(x.states).map(s=>'<p>'+esc(s.state)+' → '+esc(s.output)+'</p>').join('');
    return note('试标参考 · '+(p.answer||'未定'),p.reason,'answer')+
      note('前缀独立判断 · '+(q.answer||'未返回'),q.reason,q.answer!==p.answer?'warn':'')+
      box('与前缀相容的状态及相应交付',states)+note('前缀观察记录',x.history);
  }
  if(mode==='i'){
    const i=x.i||{},q=x.independent||{},v=arr(q.valid);
    const diff=v.length!==1||v[0]!==i.correct||q.action!==x.p?.answer;
    return box('试标参考 · '+(letters[i.correct]||'待定'),lines(arr(i.why)),'answer')+
      note('要获得的最小事实',i.minimum||i.target)+note('等价问法',i.equivalent)+
      box('独立复核 · '+(q.action||'未返回')+' · '+(v.map(j=>letters[j]).join('、')||'未选中问句'),lines(arr(q.reasons))||'未提供逐项理由',diff?'warn':'');
  }
  const u=x.u||{};
  return note('试标参考答复',u.answer,'answer')+box('评分点',list(u.rubric))+note('补充信息改变了什么',u.delta)+
    note('独立声画模型的答复',x.independent_use?.answer,x.independent_use?.sufficient===false?'warn':'')+
    note('反事实检验 · 以下为假设，非实录',x.alternative?.feedback?x.alternative.feedback+' → '+x.alternative.answer:'');
}
function quiz(x){
  const tabs=Object.entries(labels).map(([k,t])=>'<button data-mode="'+k+'" aria-pressed="'+(mode===k)+'">'+k.toUpperCase()+'　'+t+'</button>').join('');
  const ask=mode==='i',choice=mode!=='u';
  const acts=x.p?.answer==='REVIEW'?{...actions,REVIEW:'当前证据存在歧义，转交复核'}:actions;
  const opts=ask?arr(x.i?.options):Object.values(acts);
  const correct=ask?x.i?.correct:Object.keys(acts).indexOf(x.p?.answer);
  const prompt=ask?'如果允许追问一次，哪句话能取得所缺的关键证据？':'到 '+sec(x.cut)+' 为止，现有证据是否够用？此刻应该怎样做？';
  $('right').innerHTML='<div class="tabs" role="group" aria-label="标注能力">'+tabs+'</div>'+
    (choice?'<h2 class="question">'+prompt+'</h2>'+opts.map((o,n)=>'<button class="choice" aria-pressed="false"><b>'+letters[n]+'</b><span>'+esc(o)+'</span></button>').join(''):
     note('助手追问',x.i?.options?.[x.i?.correct])+note('新增信息 · '+(origins[x.origin]||x.origin||'来源待核'),x.feedback)+
     '<h2 class="question">得到补充后，如何回答用户最初的委托？</h2><textarea placeholder="可以先在这里试答" aria-label="使用题试答"></textarea>')+
    '<button id="show" class="btn"></button><div id="solution" aria-live="polite"></div>';
  const optsEl=[...document.querySelectorAll('.choice')];
  function toggle(){
    $('show').textContent=reveal?'隐藏标注，切换到自测':'查看参考答案与判据';
    $('show').classList.toggle('primary',!reveal);
    $('show').setAttribute('aria-expanded',String(reveal));
    $('solution').innerHTML=reveal?answers(x):'';
    optsEl.forEach((b,n)=>{
      b.disabled=reveal;
      b.classList.toggle('right',reveal&&n===correct);
      b.classList.toggle('wrong',reveal&&n!==correct&&b.getAttribute('aria-pressed')==='true');
      b.querySelector('small')?.remove();
      if(reveal&&n===correct)b.insertAdjacentHTML('beforeend','<small>参考项</small>');
    });
  }
  $('show').onclick=()=>{reveal=!reveal;toggle()};
  optsEl.forEach(el=>el.onclick=()=>optsEl.forEach(b=>b.setAttribute('aria-pressed',String(b===el))));
  document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{
    if(mode===b.dataset.mode)return;
    const reload=mode==='u'||b.dataset.mode==='u';
    mode=b.dataset.mode;
    if(reload){$('input').pause();input(x)}
    quiz(x);
  });
  toggle();
}
function audit(x){
  const ev=arr(x.evidence).slice().sort((a,b)=>a.time-b.time).map(e=>{
    const disabled=!Number.isFinite(e.time)||e.time<x.start||e.time>x.end;
    return '<button class="event" '+(disabled?'disabled':'data-time="'+e.time+'"')+'><span><time>'+sec(e.time)+'</time><small>'+esc(kinds[e.kind]||e.kind)+'</small></span>'+esc(e.fact)+'</button>';
  }).join('');
  const q=x.audit||{};
  $('more').innerHTML='<div class="grid"><div><h2>完整核验窗口</h2>'+clock('full',x)+
    note('接入后能看到和听到的内容',x.history)+note('隐藏历史或额外核验依据',x.hidden)+
    note('关键事实',x.truth)+note('反馈来源 · '+(origins[x.origin]||x.origin||'待核'),x.feedback)+
    note('补充依据 · 窗口内计时',x.feedback_support)+
    note('去掉补充以后',q.without_feedback)+'</div>'+
    '<div><h2>点击事件定位原片</h2><div class="events group">'+(ev||'无逐时证据')+'</div>'+
    note('自动质检 · '+(q.pass===true?'通过，仍待人工确认':q.pass===false?'未通过':'待定'),q.reason,q.pass?'':'warn')+
    box('人工复核重点',list(q.risks)||esc(q.risks),'warn')+'</div></div>'+
    '<div class="auditmeta">样本编号　<code>'+esc(x.id)+'</code><br>调用记录　'+arr(x.calls).map(c=>'<code>'+esc(c)+'</code>').join('')+'</div>';
  connect('full');
}
function draw(){
  document.querySelectorAll('video').forEach(v=>{v.pause();v.ontimeupdate=v.onseeked=v.onerror=null});
  nav();
  const x=current(),a=byScene(scene);
  if(!x){$('main').innerHTML='<div class="panel">当前批次缺少该场景的标注。</div>';return}
  const select=a.length>1?'<select id="pick" aria-label="同类样本">'+a.map((rec,j)=>'<option value="'+j+'" '+(j===index?'selected':'')+'>样本 '+(j+1)+' / '+a.length+' · '+esc(rec.dataset)+'</option>').join('')+'</select>':'';
  $('main').innerHTML='<article class="panel task"><div class="row"><span class="tag">用户委托 · 模型生成</span><div class="row">'+select+pill(statuses[x.status]||x.status||'待复核',x.status==='review')+'</div></div>'+
    '<h2>'+esc(x.task)+'</h2>'+note('额外提供的操作记录 · 受控条件',x.context,'warn')+'</article>'+
    '<div class="grid"><div id="left" class="col"></div><section id="right" class="panel"></section></div>'+
    '<details id="audit" class="panel review"><summary>完整原片、逐时证据与自动质检 · 含决策时不可见的信息</summary><div id="more"></div></details>';
  if($('pick'))$('pick').onchange=e=>{index=Number(e.target.value);mode='p';draw()};
  $('audit').ontoggle=()=>{
    if($('audit').open){$('input').pause();if(!$('full'))audit(x)}
    else $('full')?.pause();
  };
  input(x);quiz(x);
}
header();draw();
</script>
</body>
</html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成可离线播放的声画试标复核页面")
    parser.add_argument("run", type=Path)
    print(render(parser.parse_args().run))
