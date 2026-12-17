"""Standalone, read-only preview of successful and incomplete pilot trajectories."""

import json
import math
from html import escape
from pathlib import Path

from .review_v2 import _media

SCENES = {"S1": "操作历史缺失", "S2": "观测范围受限", "S3": "物理状态不可直接感知", "S4": "信息不一致"}
STATUS = {"pending": "自动通过 · 待人工确认", "control": "对照样本", "review": "存在争议",
          "rejected": "已淘汰", "error": "运行失败"}
STAGES = {"mine": "筛选候选", "miner": "筛选候选", "fetch": "获取音视频", "extract": "提取声画事实",
          "evidence": "提取声画事实", "gap": "构造信息缺口", "timeline": "确定时刻",
          "cut": "裁剪前缀", "visual": "独立视觉观察", "audio": "独立听觉观察", "perception": "感知判断",
          "inquiry": "问询构造", "choice_check": "盲选核对", "feedback": "用户补充",
          "factual": "参考答复", "counterfactual": "反事实答复", "exchange_check": "交互质检",
          "encode": "转码窗口", "trim": "裁剪前缀", "observe": "独立观察",
          "interaction": "交互构造与裁决", "complete": "完成",
          "anchors": "校验证据编号", "anchor_repair": "修复无效编号",
          "support_check":"核实原片能否支持单次回复",
          "locate": "关键时刻定位", "locate_repair": "重新定位无效时刻",
          "inquiry_repair": "修复问询", "choice_recheck": "重新盲验",
          "mine_2": "第二批召回", "mine_3": "第三批召回"}
ORIGIN = {"recorded_requested": "实录 · 应询", "recorded_spontaneous": "实录 · 主动补充",
          "authored_from_evidence": "依据原片重构"}
FLAGS = {"quarantined_evidence": "跨窗误标已隔离，需核实是否有遗漏证据",
         "invalid_feedback_pair": "两条回复不能由同一模板单值替换生成",
         "insufficient_feedback_evidence": "证据不足以按问句给出一对回复",
         "perception_uncertain": "感知判断存疑", "insufficient_compatible_states": "缺少两个相容状态",
         "invalid_inquiry": "问询选项无效", "inquiry_disagreement": "盲选与拟题存在分歧",
         "ambiguous_evidence_ids": "证据编号有歧义", "invalid_feedback_or_source": "回复或出处无效",
         "unverified_recorded_reply": "无法核实实录回复", "insufficient_delivery": "补充后仍不能交付",
         "feedback_needed": "补充必要性存疑", "question_clean": "问法存疑", "feedback_minimal": "补充超出所问",
         "feedback_sufficient": "回复不足", "both_answers_valid": "两路答复未通过核验",
         "counterfactual_valid": "反事实无效", "substantive_change": "交付无实质变化",
         "missing_exchange_evidence": "缺少核验依据", "identical_outputs": "交付相同",
         "counterexamples": "存在反例或未排除反例", "unresolved_risks": "仍有未排除的疑点",
         "full_clip_audio_usage_unconfirmed": "未确认完整窗口的音频输入用量",
         "source_disagreement": "声画观察与原始索引不一致", "constructor_risks": "任务构造存在疑点",
         "missing_audio_or_video_evidence": "声画证据不完整"}


def h(x):
    return escape(str(x)) if x is not None else "—"


def _seconds(t):
    return type(t) in (float, int) and math.isfinite(t)


def _time(t):
    return f"{t:.3f} s" if _seconds(t) else "—"


def _details(title, data):
    if not data:
        return ""
    text = h(json.dumps(data, indent=2, ensure_ascii=False))
    return f"<details><summary>{title}</summary><pre>{text}</pre></details>"


def _observations(data):
    if not data:
        return ""
    html = ["<details><summary>独立观察 · 仅前缀</summary><small>时间相对接入点</small>"]
    for key, label in (("visual", "无声画面"), ("audio", "独立音轨")):
        obj = data.get(key) or {}
        html.append(f"<h4>{label}</h4>")
        if obj.get("mode") == "speech_only":
            html.append("<small>仅转写语音，未独立识别环境声。没有时间戳时不补造时间。</small>")
            html.append("<p>" + h(obj.get("transcript") or "没有识别出语音") + "</p>")
            html.append(_details("原生词级时间（毫秒）", obj.get("words_ms")))
            continue
        facts = obj.get("facts")
        if not isinstance(facts, list) or not all(isinstance(e, dict) for e in facts):
            html.append(_details("原始输出", obj))
            continue
        for e in facts:
            html.append(f"<p><code>{_time(e.get('time'))}</code>　{h(e.get('fact'))}</p>")
        if not facts:
            html.append("<p>未记录直接证据。</p>")
        for name, field in (("进行中", "ongoing_actions"), ("未知", "unknown_facts")):
            if obj.get(field):
                html.append(f"<p>{name}　{h(obj[field])}</p>")
    return "".join(html) + "</details>"


def _questions(x, idx):
    p, q, u = (x.get(k) or {} for k in ("p", "i", "u"))
    html = []

    def question(key, title, options, correct, reason, extra=""):
        labels = "ABCD"
        items = "".join(
            f'<label><input type="radio" name="pick{idx}{key}"> {labels[j]}　{h(v)}</label>'
            for j, v in enumerate(options)
        )
        html.append(f"<section><b>{title}</b>{items}<details><summary>查看候选答案与依据</summary>"
                    f"<strong>{h(correct)}</strong><p>{h(reason)}</p>{extra}</details></section>")

    if p:
        choices = {"ANSWER": "直接回答", "WAIT": "继续等待", "ASK": "主动获取信息"}
        answers = {k: f"{letter}　{v}" for letter, (k, v) in zip("ABC", choices.items())}
        question("p", "感知　当前最合适的行为是什么？", choices.values(),
                 answers.get(p.get("answer"), "有争议 · 尚未确定"), p.get("reason"))
    if q:
        options, k = q["options"], q["correct"]
        verdict = {"none_valid":"盲审判定四项均不充分", "multiple_valid":"盲审发现多个有效项",
                   "different_choice":"盲审与拟题者选择不同", "invalid_response":"盲审结构无效"}.get(
                       x.get("checks",{}).get("choice_status"))
        if verdict:
            html.append(f'<p class="warn">{verdict}。下方只展示拟题者的候选答案。</p>')
        why = "".join(f"<p>{letter}　{h(v)}</p>" for letter, v in zip("ABCD", q.get("why", [])))
        extra = f"{why}<p>最低回复要求　{h(q.get('minimum'))}</p><p>等价问法　{h(q.get('equivalent'))}</p>"
        question("i", "问询　只能问一次，哪句能补齐所需事实？", options,
                 f"{'ABCD'[k]}　{options[k]}", q.get("target"), extra)
    if x.get("feedback"):
        origin = ORIGIN.get(x.get("feedback_type"), "来源待确认")
        html.append("<section><b>使用　结合补充完成原委托</b>"
                    f"<p>助手　{h(q['options'][q['correct']])}</p><p>用户　{h(x['feedback'])}</p>"
                    f"<small>{origin}　依据 {h('、'.join(x.get('support', [])))}</small>")
        if u:
            rubric = "".join(f"<li>{h(v)}</li>" for v in u.get("rubric", []))
            html.append("<details><summary>查看候选交付与评分点</summary>"
                        f"<strong>{h(u['answer'])}</strong><p>{h(u.get('delta'))}</p><ul>{rubric}</ul>")
            alt = x.get("alternative")
            if alt:
                html.append(f"<h4>反事实对照 · 假设回复</h4><p>用户　{h(alt.get('feedback'))}</p>"
                            f"<p>助手　{h(alt.get('answer'))}</p>")
            html.append("</details>")
        else:
            html.append("<p>未生成有效交付。</p>")
        html.append("</section>")
    if not (p and q and u):
        missing = "、".join(name for name, item in zip(("感知", "问询", "使用"), (p, q, u)) if not item)
        html.append(f"<p class='muted'>未生成的题目　{missing}</p>")
    return "".join(html)


def _attempts(x):
    mining = x.get("mining", [])
    if not mining and not x.get("attempts") and not x.get("stopped"):
        return ""
    html = ['<details><summary>初筛、递补和修复记录</summary>']
    for m in mining:
        html.append(f'<p>第 {h(m["batch"])} 批 · {h(m["windows"])} 个窗口 · 提名 {h(m["picks"])} · '
                    f'时间不足 {h(m["too_short"])} · 引用或格式无效 {h(m["invalid"])} · '
                    f'保留 {h(m["eligible"])}（其中 {h(m["unknown"])} 个待声画定位）</p>')
    for item in x.get("attempts", []):
        selected = " · 本页展示" if item.get("attempt_number") == x.get("attempt_number") else ""
        status = STATUS.get(item.get("status"), "未知")
        reason = item.get("message") or ""
        stage = STAGES.get(item.get("stage"), item.get("stage"))
        html.append(f'<p><b>候选 {h(item.get("attempt_number"))}{selected}</b>　{h(status)} · '
                    f'{h(stage)} · {h(item.get("attempt_calls"))} 次请求<br>'
                    f'<small>{h(item.get("event_group_id"))}　{h(reason)}</small></p>')
        html.append(_details("编号与局部时间处理", item.get("operations")))
        repair = (item.get("checks") or {}).get("inquiry_repair")
        if repair and repair.get("count"):
            html.append(_details("问询修复依据", repair))
    html.append(_details("JSON 格式重试", x.get("format_retries")))
    if x.get("stopped"):
        html.append(f'<p class="warn">{h(x["stopped"])}</p>')
    return "".join(html) + "</details>"


def _panel(x, idx, root, cache):
    def player(field):
        path = x.get(field)
        if not path:
            return ""
        try:
            digest = _media(root, path, cache)
        except FileNotFoundError:
            return ""
        return f'<video controls playsinline preload="metadata" data-key="{digest}"></video>'

    prefix, full = player("prefix_mp4"), player("media")
    start, tl = x.get("start"), x.get("timeline") or {}

    def jump(label, stamp):
        text = f"{label}　{_time(stamp)}"
        if full and _seconds(stamp) and _seconds(start) and stamp >= start:
            return f'<button data-t="{stamp - start:.6f}">{text}</button>'
        return f"<small>{text}</small>"

    ticks = "".join(jump(label, tl.get(k)) for k, label in
                    [("join", "接入"), ("cut", "决策"), ("trigger", "核查"), ("available", "可知")])
    ev = "".join(
        f"<li>{jump(h(e.get('id')), e.get('start'))} <small>{h(e.get('modality'))}　"
        f"结束 {_time(e.get('end'))}　"
        + (f"关键证据可确认 {_time(e['evidence_ready'])}　" if e.get("evidence_ready") is not None else "")
        + {"source":"原始标注时间", "observation":"声画定位时间"}.get(e.get("time_source"), "")
        + "</small>"
        f"<p>{h(e.get('fact'))}</p></li>" for e in x.get("evidence") or []
    )
    checks = x.get("checks") or {}
    flags = "、".join(h(FLAGS.get(f, f)) for f in checks.get("flags", []))
    scene = x["scene"]
    status, stage = x["status"], x["stage"]
    title = f"{h(scene)}　{SCENES.get(scene, '')}"
    badge = STATUS.get(status, "状态未知")
    style = "ok" if status in ("pending", "control") else "warn"
    message = x.get("message") or ""
    if message == " · ".join(checks.get("flags", [])):
        message = ""
    note = " · ".join(v for v in (h(message), flags, h(x.get("limitation", ""))) if v)
    info = "　".join(h(x[k]) for k in ("dataset", "video", "event_group_id") if x.get(k))
    color = f'<span class="{style}">{badge}</span>'
    tab = f'<button data-index="{idx}">{title}<br>{color}</button>'
    progress = h(STAGES.get(stage, "处理阶段"))
    article = f"""<article hidden>
    <h2>{title}　{color}</h2><p>{progress} <code>{h(stage)}</code>　{note}</p><small>{info}</small>
    {_attempts(x)}
    <div class="grid"><div><section><small>用户委托 · 自动构造</small>
    <h3>{h(x.get('goal') or '未生成委托')}</h3><b>助手可见的声音与画面</b>
    <p>{('母片 ' + _time(tl.get('join')) + ' 至 ' + _time(tl.get('cut'))) if tl else '未形成合法的接入和决策时间'}</p>
    {prefix or '<p>无可播放的独立前缀。</p>'}</section>
    {_observations(x.get('visible_history'))}
    {_details('信息缺口与相容状态', x.get('gap'))}
    {_details('自动核验记录', checks)}</div><div>{_questions(x, idx)}</div></div>
    <details class="source" {'open' if x.get('diagnostics') and full else ''}><summary>完整窗口与证据 · 包含前缀外信息</summary>
    <p>时间均为母片秒数。点击时间可定位原片，播放器使用窗口内时间。未通过的事件时间仅供排查。</p>
    {_details("时间与事件引用校验记录", x.get("diagnostics"))}
    {_details("模型提交的事件锚点", x.get("anchors"))}
    <div class="grid"><div>{full or '<p>无可播放的完整窗口。</p>'}<div class="ticks">{ticks}</div></div>
    <ol>{ev or '<li>无事件记录。</li>'}</ol></div></details></article>"""
    return tab, article


HEAD = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src blob:; base-uri 'none'; form-action 'none'">
<title>主动问询 · 试标结果</title><style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1320px;background:#f3f6f7;color:#162d3d;
font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;padding:24px clamp(14px,4vw,56px);overflow-wrap:anywhere}
h1,h2,h3,h4,p{margin:6px 0 12px}h1{font-size:28px}h2{font-size:21px}p,small,.muted{color:#486075}
.ok,summary,strong{color:#006957}.warn{color:#984609}span{font-size:14px}
nav,.ticks{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}
button,section,details{border-radius:12px;border:1px solid #d6e0e6;background:white;color:inherit}
button{padding:8px 12px;font:inherit;cursor:pointer}nav button{flex:1;min-width:200px;text-align:left}
button:hover,button[aria-pressed=true]{background:#e1f4ef;border-color:#158577}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid>div{min-width:0}
section,details{padding:15px;margin:12px 0}summary{cursor:pointer;font-weight:650}
details[open]>summary{margin-bottom:12px}section details{padding:10px;border:0;background:#eef8f6}
label{display:block;cursor:pointer;padding:7px 0}pre{white-space:pre-wrap;font-size:14px;max-height:390px;overflow:auto}
video{display:block;width:100%;max-height:410px;background:#101f2b;border-radius:9px}
ol{max-height:520px;overflow:auto;padding:0 24px 0 38px;margin:0}
li button,.ticks button{padding:5px 8px;font-size:14px}input{accent-color:#006957}
@media(max-width:850px){.grid{display:block}nav button{min-width:44%;font-size:14px}}
</style></head><body><header><small>OMNI / PROACTIVE　·　离线试标</small><h1>主动问询标注结果</h1>"""

SCRIPT = """<script>
const panels=[...document.querySelectorAll('article')], tabs=[...document.querySelectorAll('nav button')];
const cache=new Map();
function enable(v) {
  if(!v || v.hasAttribute('src')) return;
  const key=v.dataset.key;
  if(!cache.has(key)){
    const raw=atob(document.getElementById('media-'+key).textContent);
    const bytes=Uint8Array.from(raw,c=>c.charCodeAt(0));
    cache.set(key,URL.createObjectURL(new Blob([bytes],{type:'video/mp4'})));
  }
  v.src=cache.get(key);
}
function select(index){
  tabs.forEach((tab,i)=>tab.setAttribute('aria-pressed',String(i===index)));
  panels.forEach((panel,i)=>{
    panel.hidden=i!==index;
    if(panel.hidden) panel.querySelectorAll('video').forEach(v=>v.pause());
    else {
      enable(panel.querySelector('section video'));
      enable(panel.querySelector('.source[open] video'));
    }
  });
}
tabs.forEach((tab,i)=>tab.onclick=()=>select(i));
panels.forEach(panel=>{
  const section=panel.querySelector('.source'), v=section.querySelector('video');
  section.ontoggle=()=>{if(section.open) enable(v); else if(v) v.pause()};
  panel.querySelectorAll('video').forEach(player=>player.onplay=()=>{
    panel.querySelectorAll('video').forEach(other=>{if(player!==other)other.pause()});
  });
  section.querySelectorAll('button[data-t]').forEach(b=>b.onclick=()=>{
    enable(v); v.pause(); v.currentTime=Number(b.dataset.t);
  });
});
select(0);
</script></body></html>"""


def render(root, *, diagnostic=False):
    root = Path(root).resolve()
    src = "diagnostics.json" if diagnostic else "annotations.json"
    data = json.loads((root / src).read_text(encoding="utf-8-sig"))
    s, cache = data["summary"], {}
    rows = [_panel(x, i, root, cache) for i, x in enumerate(data["items"])]
    tabs = "".join(a for a, _ in rows)
    cards = "".join(b for _, b in rows) or "<p>本批未生成场景记录。</p>"
    totals = (f"<p>自动通过 {h(s.get('passed'))} / {len(rows)} 类　"
              f"本次请求 {h(s.get('attempts'))} 次　此前登记 {h(s.get('previous'))} 次　"
              f"累计 {h(s.get('overall'))} 次　本批限额 {h(s.get('limit'))} 次</p>")
    dest = root / ("diagnostics.html" if diagnostic else "preview.html")
    if diagnostic:
        totals += "<p class='warn'>自动排查 · 展示生成器原始证据与程序拒绝原因，未修改时间、答案或裁决。未通过记录不能用作正式测试题。</p>"
    with dest.open("w", encoding="utf-8") as out:
        out.write(HEAD + totals + _details("标注模型", data.get("models")) + "</header>")
        out.write(f"<nav>{tabs}</nav><main>{cards}</main>")
        for k, v in cache.items():
            out.write(f'<script type="application/octet-stream" id="media-{k}">{v}</script>')
        out.write(SCRIPT)
    return dest
