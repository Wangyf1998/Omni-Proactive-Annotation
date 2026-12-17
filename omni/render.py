"""Build a local, offline annotation review page. Usage: python render.py RUN_DIR"""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import quote

if __package__:
    from .check import STAGES, _inspect
else:
    from check import STAGES, _inspect


STAGE_NAMES = {
    "screen": "候选初筛",
    "task": "委托生成",
    "verify": "声画核验",
    "prefix": "前缀盲判",
    "inquiry": "问询复核",
    "use": "补全作答",
    "judge": "终审",
}


def _str(value):
    return value.strip() if isinstance(value, str) else ""


def _strings(value):
    return [_str(x) for x in value] if isinstance(value, list) else []


def _dict(value):
    return value if isinstance(value, dict) else {}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _asset(root, value):
    """Accept nonempty run-local media files, never arbitrary API-provided URLs."""
    raw = _str(value).replace("\\", "/")
    rel = Path(raw)
    if not raw.startswith("media/") or rel.suffix.lower() != ".mp4" or ".." in rel.parts:
        return ""
    try:
        path = (root / rel).resolve()
        path.relative_to(root / "media")
        if path.is_file() and path.stat().st_size:
            return quote(rel.as_posix(), safe="/")
    except (OSError, ValueError, RuntimeError):
        pass
    return ""


def _item(root, raw):
    """Expose only display fields. A rejected/incomplete item is never a positive example."""
    s = {
        k: _str(raw.get(k))
        for k in (
            "id",
            "scene",
            "dataset",
            "video",
            "task",
            "truth",
            "history",
            "hidden",
            "feedback",
            "origin",
            "status",
        )
    }
    s["calls"] = [x for x in _strings(raw.get("calls")) if x]
    if s["status"] != "review":
        return None, "记录尚未进入试标复核"
    if not s["id"] or not s["calls"]:
        return None, "缺少样本编号或 API 调用记录"
    if not all(s[k] for k in ("dataset", "video", "task")):
        return None, "缺少原片信息或用户委托"
    times = [raw.get(k) for k in ("start", "join", "cut", "end")]
    if not all(_number(t) for t in times):
        return None, "无法定位原片时间"
    start, join, cut, end = times
    if not 0 <= start <= join < cut < end:
        return None, "接入、决策或补全时刻无效"
    s.update(start=start, join=join, cut=cut, end=end, use_end=raw.get("use_end", end))
    full, prefix, use = (_asset(root, raw.get(k)) for k in ("media", "prefix_mp4", "usage_mp4"))
    if not full:
        return None, "缺少可核查的完整片段"
    # Never send hidden history or future frames to the decision player.
    if (start < join or cut < end) and prefix == full:
        prefix = ""
    if (start < join and use == full) or (cut < end and use == prefix):
        use = ""
    if not prefix:
        return None, "缺少独立前缀，已阻止播放含答案的原片"
    s.update(media=full, prefix_mp4=prefix, usage_mp4=use)
    evs = raw.get("evidence")
    s["evidence"] = sorted(
        [
            dict(time=e["time"], kind=_str(e.get("kind")), fact=_str(e["fact"]))
            for e in (evs if isinstance(evs, list) else [])
            if isinstance(e, dict) and _number(e.get("time")) and _str(e.get("fact"))
        ],
        key=lambda e: e["time"],
    )
    p, i, u = (_dict(raw.get(k)) for k in ("p", "i", "u"))
    s["p"] = dict(answer=_str(p.get("answer")), reason=_str(p.get("reason")))
    if s["p"]["answer"] not in ("ASK", "WAIT", "ANSWER") or not s["p"]["reason"]:
        return None, "感知结论或判据不完整"
    s["i"], s["u"] = None, None
    options, why, correct = _strings(i.get("options")), _strings(i.get("why")), i.get("correct")
    if (
        s["p"]["answer"] == "ASK"
        and type(correct) is int
        and 0 <= correct < 4
        and len(options) == len(set(options)) == 4
        and all(options)
    ):
        if len(why) == 4 and all(why) and _str(i.get("target")):
            s["i"] = dict(options=options, correct=correct, why=why, target=_str(i.get("target")))
        rubric = [x for x in _strings(u.get("rubric")) if x]
        if use and s["feedback"] and s["origin"] and _str(u.get("answer")) and rubric:
            s["u"] = dict(standard=options[correct], answer=_str(u.get("answer")), rubric=rubric)
    return s, None


def _prepare(root, data):
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("demo.json 必须包含 items 数组")
    models = _dict(data.get("models"))
    result = dict(
        run_id=_str(data.get("run_id")),
        stages=[dict(code=k, name=STAGE_NAMES[k], model=_str(models.get(k))) for k in STAGES],
    )
    result.update(
        calls=_count(data.get("calls")),
        screened=_count(data.get("screened")),
        items=[],
        missing={k: [] for k in ("S1", "S2", "S3", "S4")},
    )
    seen = set()
    errors, traced = _inspect(root)
    result["complete"] = not errors
    for n, row in enumerate(data["items"], 1):
        scene = _str(_dict(row).get("scene"))
        if scene not in result["missing"]:
            continue
        if n not in traced:
            result["missing"][scene].append(
                "调用链、原片或试标题未通过一致性检查。请查看审计结果。"
            )
            continue
        item, reason = _item(root, row)
        if reason:
            result["missing"][scene].append(reason)
        elif item["id"] not in seen:
            result["items"].append(item)
            seen.add(item["id"])
    return result


def render(run):
    root = Path(run).expanduser().resolve()
    data = json.loads((root / "demo.json").read_text(encoding="utf-8-sig"))
    payload = json.dumps(_prepare(root, data), ensure_ascii=False, allow_nan=False)
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    dest = root / "index.html"
    dest.write_text(PAGE.replace("%%PAYLOAD%%", payload), encoding="utf-8")
    return dest


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'self' file:; base-uri 'none'; form-action 'none'">
<title>主动追问 · API 试标复核</title>
<style>
*{box-sizing:border-box}
:root{--ink:#182f31;--muted:#54696a;--line:#d9e2df;--jade:#07695f;--tint:#e4f4ed;--warm:#945120;--paper:#fff}
body{margin:0;background:#f2f5f3;color:var(--ink);font:15px/1.62 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:1360px;margin:auto;padding:24px clamp(14px,3.3vw,54px) 40px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(23px,2.8vw,32px);line-height:1.35;letter-spacing:.02em}
h2{font-size:18px;line-height:1.55}h3{font-size:15px}small,.muted{color:var(--muted);font-size:13px}
button,select,textarea{font:inherit;color:inherit}
button,select{cursor:pointer;border:1px solid var(--line);background:var(--paper);border-radius:10px;padding:9px 14px}
button:disabled{cursor:default;opacity:.52}button:hover:not(:disabled),select:hover{border-color:var(--jade)}
button:focus-visible,select:focus-visible,textarea:focus-visible,video:focus-visible{outline:3px solid #33a5aa;outline-offset:3px}
.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.topline{font-size:12px;letter-spacing:.14em;font-weight:750;color:var(--jade);display:flex;gap:10px;align-items:center;margin-bottom:6px}
.mark{display:inline-flex;align-items:center;gap:3px;height:20px}
.mark i{width:4px;border-radius:4px;background:var(--jade);height:9px}.mark i:nth-child(2){height:20px}.mark i:nth-child(3){height:14px}
.badge{font-size:12px;border-radius:5px;background:#fff2dc;color:#855018;padding:4px 9px;font-weight:600}
.headnote{font-size:13px;color:var(--muted);text-align:right;max-width:60%;overflow-wrap:anywhere}
code,.num,time{font-family:ui-monospace,Consolas,monospace;letter-spacing:.01em;font-variant-numeric:tabular-nums;font-size:.91em}
nav{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:22px 0 16px}
nav button{padding:14px;text-align:left;border-radius:12px;line-height:1.5}
nav b{display:block;font-size:16px}nav button span{display:block;margin-top:4px;font-size:12px;color:var(--muted)}
nav button[aria-pressed=true]{background:#123f3d;border-color:#123f3d;color:white}
nav button[aria-pressed=true] span{color:#b4e2d6}nav code{margin-right:8px;font-size:13px}
.panel{background:var(--paper);border:1px solid var(--line);border-radius:15px;min-width:0;overflow-wrap:anywhere}
.card{padding:20px}.grid{display:grid;grid-template-columns:minmax(0,1.16fr) minmax(0,1fr);gap:16px;align-items:start}
.task{padding:14px 20px;margin-bottom:16px}.task p{font-size:17px;font-weight:600}
.label{font-weight:700;font-size:13px;color:var(--jade);margin-bottom:4px}
.toolbar{margin-bottom:12px}.toolbar select{max-width:100%;font-size:13px;padding:5px 10px}
.player{background:#102124;border-radius:10px;overflow:hidden;margin-top:12px}
video{display:block;width:100%;aspect-ratio:16/9;background:#102124;max-height:58vh;object-fit:contain}
.mediaerror{padding:8px 12px;color:#fff3cc}
.rail{position:relative;height:8px;margin:18px 0 8px;border-radius:8px;background:#e2e8e6;overflow:hidden}
.rail i{height:100%;position:absolute;top:0}.rail .pre{background:#479587}.rail .new{background:#df9f56}.rail .playhead{background:#0d2428;width:3px;transform:translateX(-1px)}
.legend{display:flex;gap:8px 12px;flex-wrap:wrap;align-items:center;justify-content:space-between}
.legend button{font-size:12px;padding:4px 0;color:var(--muted);border:0;background:transparent}
.legend button:hover{color:var(--jade);text-decoration:underline}
.tabs{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;background:#f0f4f2;padding:5px;border-radius:11px}
.tabs button{font-size:15px;color:var(--muted);background:transparent;border-color:transparent;padding:7px 4px}
.tabs button[aria-pressed=true]{background:white;border-color:#dce6e3;color:var(--jade);font-weight:700;box-shadow:0 1px 4px #1b34220d}
.tabs small{display:block;font-size:11px}.question{margin:18px 0 12px}
.stack{display:grid;gap:9px}.choice{display:flex;align-items:flex-start;gap:12px;text-align:left;width:100%;padding:10px 12px}
.choice b{font:600 13px/25px ui-monospace,Consolas,monospace;text-align:center;color:#486260;background:#edf1ef;border-radius:6px;min-width:25px}
.choice[aria-pressed=true]{border-color:var(--jade);background:#f1fbf7}
.choice[aria-pressed=true] b,.choice.correct b{background:var(--jade);color:white}
.choice.correct{background:#e8f8ef;border-color:#328e72}.choice.wrong{border-color:#cb8c5a;background:#fff4e8}
.choice:disabled{opacity:1}.choice .check{margin-left:auto;font-size:12px;color:var(--jade);white-space:nowrap}
.primary{background:var(--jade);color:white;border-color:var(--jade);font-weight:600;width:100%;margin-top:16px;padding:11px}
.primary:hover{background:#095950}.outline{color:var(--jade);border-color:#86b5a8;background:white;margin-top:12px;width:100%}
.box{border-radius:10px;padding:14px;background:#f1f6f4;margin-top:12px}.box p{white-space:pre-wrap}.box h3+*{margin-top:5px}
.answer{border:1px solid #b6dcd0;margin-top:16px;border-radius:10px;padding:15px;background:#f1fbf7}
.answer h3{color:var(--jade)}.answer p,.answer li{margin-top:6px}.answer ul{margin:0;padding-left:20px}
textarea{resize:vertical;min-height:88px;width:100%;border:1px solid var(--line);padding:12px;border-radius:9px;background:white;display:block}
.audit{margin-top:16px}.audit .grid{margin-top:14px}.audit .player{margin:0}
.evidence{padding:10px 0;display:flex;align-items:flex-start;gap:10px;border-bottom:1px solid var(--line);font-size:14px}
.evidence button{white-space:nowrap;text-align:left;padding:5px 9px;font-size:12px;color:var(--jade);min-width:96px}
.evidence button small{display:block;font-size:11px}.evidence p{flex:1}
.trace{margin-top:16px;padding-top:12px;border-top:1px solid var(--line);overflow-wrap:anywhere;font-size:13px}
.trace code{display:inline-block;background:#f0f4f2;border-radius:5px;padding:3px 8px;margin:5px 5px 0 0}
.models{margin-top:14px;padding:10px 16px;font-size:13px}.models summary{cursor:pointer;color:var(--jade);font-weight:700}
.models ul{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px;list-style:none;margin:12px 0;padding:0}
.models li{background:#eef5f1;padding:8px 10px;border-radius:6px}.models li code{display:block;margin-top:4px}
.trace p{display:grid;grid-template-columns:90px 1fr 1fr;gap:10px;align-items:center}
.empty{padding:48px 24px;text-align:center}.empty p{margin-top:8px;color:var(--muted)}
footer{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-top:20px;font-size:12px;color:var(--muted);overflow-wrap:anywhere}
[hidden]{display:none!important}
@media(max-width:900px){.grid{grid-template-columns:1fr}.card{padding:15px}nav{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin:14px 0}nav button{padding:10px}.headnote{max-width:100%;text-align:left}nav b{font-size:14px}nav code{margin-right:5px}.task{padding:13px 15px}.task p{font-size:16px}video{max-height:48vh}.tabs button{font-size:14px}}
</style>
</head>
<body>
<main>
  <header class="row">
    <div>
      <div class="topline"><span class="mark" aria-hidden="true"><i></i><i></i><i></i><i></i></span>OMNI-PROACTIVE</div>
      <div class="row"><h1>主动追问试标</h1><span class="badge">待独立盲审</span></div>
    </div>
    <div class="headnote" id="run"></div>
  </header>
  <details class="panel models"><summary>七个阶段的标注模型与审核范围</summary>
    <ul id="models"></ul>
    <p class="muted">此页仅展示调用链与文件能相互核对的试标记录。服务端调用真实性与标注正确性仍需独立复核。</p>
  </details>
  <nav aria-label="四种信息缺口" id="scenes"></nav>
  <section id="work"></section>
  <footer><span>每道题独立呈现。选择与短答仅供自测，切换后重置。</span><span id="batch"></span></footer>
</main>
<script type="application/json" id="payload">%%PAYLOAD%%</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('payload').textContent);
const scenes={S1:'操作历史缺失',S2:'观测范围受限',S3:'物理状态不可直接感知',S4:'信息不一致'};
const labels={p:'感知',i:'问询',u:'使用'}, origins={recorded_requested:'原片中应请求补充',recorded_spontaneous:'原片自发补充，按追问重组',authored:'根据原片编写的反馈',counterfactual:'受控反事实'};
const modes={audio:'声音',video:'画面',both:'声画'}, letters='ABCD';
const actions=['ASK','WAIT','ANSWER'],choices=['现在追问，获取关键证据','继续观察，等待证据出现','已有足够依据，现在回答'];
const $=id=>document.getElementById(id);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number=v=>v??'未记录';
const sec=v=>Number(v).toFixed(2)+' s';
const byScene=k=>data.items.filter(x=>x.scene===k);
const tasks=x=>Object.keys(labels).filter(k=>x[k]).length;
let scene=data.items[0]?.scene||'S1',index=0,mode='p',selected=-1,open=false;
function row(){return byScene(scene)[index]}
function detail(title,text){return text?'<div class="box"><div class="label">'+esc(title)+'</div><p>'+esc(text)+'</p></div>':''}
function tile(x){return '<span class="num">'+esc(x)+'</span>'}
function change(s,n,k){scene=s;index=n;mode=k;selected=-1;open=false;draw()}
function nav(){
  $('scenes').innerHTML=Object.entries(scenes).map(([k,v])=>{
    const a=byScene(k),count=a.reduce((n,x)=>n+tasks(x),0);
    return '<button aria-pressed="'+(k===scene)+'" data-scene="'+k+'"><b><code>'+k+'</code>'+v+'</b><span>'+
      (a.length?a.length+' 个事件 · '+count+' 道试标题':'缺项')+'</span></button>';
  }).join('');
  $('scenes').querySelectorAll('button').forEach(b=>b.onclick=()=>change(b.dataset.scene,0,'p'));
}
function player(id,x,k){
  const audit=k==='audit', use=k==='u';
  const base=audit?x.start:x.join, end=audit?x.end:use?x.use_end:x.cut;
  const src=audit?x.media:use?x.usage_mp4:x.prefix_mp4;
  const pct=t=>(100*(t-base)/(end-base)).toFixed(4)+'%';
  const marks=[...(audit&&x.start<x.join?[['核验起点',x.start]]:[]),['助手接入',x.join],['决策截点',x.cut],...(end>x.cut?[['补充结束',end]]:[])];
  return '<div class="player"><video id="'+id+'" src="'+esc(src)+'" aria-label="'+(audit?'完整核验片段':use?'使用题输入':'连续前缀')+'" controls playsinline preload="metadata"></video>'+
    '<div class="mediaerror" hidden id="'+id+'err">浏览器无法解码此片段，请检查视频文件。</div></div>'+
    '<div class="rail" aria-hidden="true"><i class="pre" style="left:'+pct(x.join)+';width:'+pct(base+x.cut-x.join)+'"></i>'+
    '<i class="new" style="left:'+pct(x.cut)+';right:0"></i><i class="playhead" id="'+id+'head"></i></div>'+
    '<div class="legend" id="'+id+'marks">'+marks.map(([name,t])=>'<button data-jump="'+t+'">'+name+' '+tile(sec(t))+'</button>').join('')+'</div>'+
    '<div class="row"><small>原片时钟</small><time id="'+id+'time">'+sec(base)+'</time></div>';
}
function connect(id,base,end){
  const v=$(id);
  function tick(){
    const now=Math.min(end,base+v.currentTime);
    $(id+'time').textContent=sec(now);
    $(id+'head').style.left=(100*(now-base)/(end-base))+'%';
  }
  v.ontimeupdate=tick;v.onseeked=tick;
  v.onerror=()=>{$(id+'err').hidden=false};
  v.onplay=()=>document.querySelectorAll('video').forEach(other=>{if(other!==v)other.pause()});
  $(id+'marks').querySelectorAll('button').forEach(b=>b.onclick=()=>{v.pause();v.currentTime=Number(b.dataset.jump)-base});
}
function draw(){
  document.querySelectorAll('video').forEach(v=>{v.pause();v.onerror=null;v.ontimeupdate=null;v.onseeked=null});
  nav();
  const x=row(),list=byScene(scene);
  if(!x){
    const why=[...new Set(data.missing[scene])].join('。');
    $('work').innerHTML='<div class="panel empty"><h2>'+scenes[scene]+' · 缺项</h2><p>'+esc(why||'本轮尚无可展示的 API 试标记录。')+'</p></div>';
    return;
  }
  const selector=list.length<2?'':'<select aria-label="同类事件" id="select">'+list.map((v,n)=>'<option value="'+n+'"'+(index===n?' selected':'')+'>事件 '+(n+1)+' / '+list.length+'</option>').join('')+'</select>';
  const tabs=Object.entries(labels).map(([k,v])=>'<button aria-pressed="'+(mode===k)+'" data-mode="'+k+'" '+(x[k]?'':'disabled')+'>'+k.toUpperCase()+' · '+v+(x[k]?'':'<small>缺项</small>')+'</button>').join('');
  const pre=mode!=='u';
  $('work').innerHTML='<div class="row panel task"><div style="flex:1;min-width:180px"><div class="label">用户委托</div><p>'+esc(x.task)+'</p></div>'+selector+'</div>'+
   '<div class="grid"><article class="panel card"><div class="row"><h2>'+(pre?'助手可见的连续前缀':'前缀与补充片段')+'</h2><small>'+esc(x.dataset)+' · '+esc(x.video)+'</small></div>'+
   player('input',x,mode)+'<p class="muted" style="margin-top:10px">'+(pre?'仅播放至决策截点。感知与问询使用相同的原片前缀。':'绿色表示接入后的前缀，橙色表示决策后的原片。')+'</p></article>'+
   '<section class="panel card"><div class="tabs" role="group" aria-label="评测能力">'+tabs+'</div><div id="test"></div>'+
   '<button id="reveal" class="primary" aria-expanded="false">查看答案和判据</button><div id="solution" aria-live="polite"></div></section></div><div id="review"></div>';
  if($('select'))$('select').onchange=e=>change(scene,Number(e.target.value),'p');
  document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>change(scene,index,b.dataset.mode));
  connect('input',x.join,pre?x.cut:x.use_end);
  if(pre){
    const prompt=mode==='p'?'现在是否已有足够证据完成委托？此刻最合适的行动是什么？':'为完成委托，下列哪一句最能获得需要的证据？';
    const opts=mode==='p'?choices:x.i.options;
    $('test').innerHTML='<h2 class="question">'+prompt+'</h2><div class="stack">'+opts.map((v,n)=>'<button class="choice" aria-pressed="false"><b>'+letters[n]+'</b><span>'+esc(v)+'</span></button>').join('')+'</div>';
    const buttons=document.querySelectorAll('.choice');
    buttons.forEach((el,n)=>el.onclick=()=>{selected=n;buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(j===selected)))});
  }else{
    $('test').innerHTML=detail('标准追问',x.u.standard)+detail('补充信息 · '+(origins[x.origin]||x.origin),x.feedback)+
      '<h2 class="question">根据补充信息与后续声画，你现在会怎样完成原委托？</h2><textarea aria-label="使用题短答" placeholder="写下你的回答，展开后对照评分点。"></textarea>';
  }
  $('reveal').onclick=showAnswer;
}
function showAnswer(){
  const x=row();
  if(open){change(scene,index,mode);return}
  open=true;$('reveal').textContent='收起答案并重置';$('reveal').setAttribute('aria-expanded','true');
  let out='';
  if(mode==='u'){
    out='<h3>参考交付</h3><p>'+esc(x.u.answer)+'</p><h3 style="margin-top:12px">评分点</h3><ul>'+x.u.rubric.map(v=>'<li>'+esc(v)+'</li>').join('')+'</ul>';
  }else{
    const p=mode==='p',right=p?actions.indexOf(x.p.answer):x.i.correct;
    document.querySelectorAll('.choice').forEach((b,n)=>{
      b.disabled=true;
      if(n===right){b.classList.add('correct');b.insertAdjacentHTML('beforeend','<span class="check">参考项</span>')}
      else if(n===selected)b.classList.add('wrong');
    });
    out='<h3>参考答案 '+letters[right]+(p?' · '+esc(x.p.answer):'')+(selected<0?'':'　你的选择 '+letters[selected])+'</h3>';
    out+=p?'<p>'+esc(x.p.reason)+'</p>':'<p>取证目标　'+esc(x.i.target)+'</p>'+x.i.why.map((v,n)=>'<p><b>'+letters[n]+'</b>　'+esc(v)+'</p>').join('');
  }
  $('solution').innerHTML='<div class="answer">'+out+'</div><button class="outline" id="check" aria-expanded="false">核查完整原片、证据与调用记录</button>';
  $('check').onclick=inspect;
}
function inspect(){
  const x=row(),target=$('review');
  if($('audit')){
    $('audit').pause();target.hidden=!target.hidden;$('check').setAttribute('aria-expanded',String(!target.hidden));
    if(!target.hidden)target.scrollIntoView({block:'nearest'});return;
  }
  const events=x.evidence.map(e=>'<div class="evidence"><button data-time="'+e.time+'" '+(e.time<x.start||e.time>=x.end?'disabled':'')+'><small>'+esc(modes[e.kind]||e.kind)+'</small>'+tile(sec(e.time))+'</button><p>'+esc(e.fact)+'</p></div>').join('');
  target.innerHTML='<article class="panel card audit"><div class="row"><h2>原片核查</h2><small>仅供复核 · 含模型决策时不可见的信息</small></div><div class="grid"><div>'+
    player('audit',x,'audit')+detail('可见历史',x.history)+detail('隐藏信息',x.hidden)+
    '</div><div>'+detail('关键事实',x.truth)+detail('反馈来源 · '+(origins[x.origin]||x.origin),x.feedback)+
    '<h3 style="margin-top:18px">按原片时间核对声画</h3>'+(events||'<p class="muted">没有分时证据记录</p>')+'</div></div>'+
    '<div class="trace"><b>样本 </b>'+tile(x.id)+'　<b>调用记录</b>'+
    x.calls.map((c,i)=>'<p><b>'+esc(data.stages[i].name)+'</b><code>'+esc(data.stages[i].model)+'</code><code>'+esc(c)+'</code></p>').join('')+'</div></article>';
  connect('audit',x.start,x.end);
  target.querySelectorAll('[data-time]').forEach(b=>b.onclick=()=>{$('audit').pause();$('audit').currentTime=Number(b.dataset.time)-x.start});
  $('check').setAttribute('aria-expanded','true');target.scrollIntoView({block:'nearest'});
}
const covered=new Set(data.items.filter(x=>tasks(x)===3).map(x=>x.scene)).size;
$('run').innerHTML='<b>'+covered+' / 4 类含三项题目</b>　初筛 '+number(data.screened)+' 条　请求记录 '+number(data.calls)+' 条<br>'+
  (data.complete?'试标文件一致性检查通过':'试标覆盖或调用记录待补齐');
$('models').innerHTML=data.stages.map(t=>'<li>'+esc(t.name)+' · '+esc(t.code)+'<code>'+esc(t.model||'未配置')+'</code></li>').join('');
$('batch').textContent='批次 '+(data.run_id||'未记录');
draw();
</script>
</body>
</html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a local API pilot review page from demo.json."
    )
    parser.add_argument("run", type=Path, help="directory containing demo.json and media/")
    print(render(parser.parse_args().run))
