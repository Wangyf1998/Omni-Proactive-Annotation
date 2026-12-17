"""Read-only offline preview across a pilot and its technical retries."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import trial_report as view
from .trial_audit import read
from .trial_config import CAP

ROUNDS = ("主批", "取片复测", "音频复测", "更换音频模型")


def _counts(rows):
    return dict(candidates=len(rows),
                timelines=sum(bool(x.get("timeline")) for x in rows),
                observed=sum(bool(x.get("visible_history")) for x in rows),
                questions={k:sum(bool(x.get(k)) for x in rows) for k in ("p","i","u")},
                complete=sum(all(x.get(k) for k in ("p", "i", "u")) for x in rows),
                passed=sum(x["status"] == "pending" for x in rows),
                statuses=dict(Counter(x["status"] for x in rows)),
                stages=dict(Counter(x["stage"] for x in rows)))


def _report(batches):
    main = batches[0][1]["summary"]
    previous = overall = main["previous"]
    rounds, latest, cache_stops = [], {}, set()
    for i, (root, doc, audit) in enumerate(batches):
        s = doc["summary"]
        base = batches[0][1]["models"]
        diff = {k for k in set(base)|set(doc["models"]) if base.get(k)!=doc["models"].get(k)}
        if (audit["summary"] != s or doc["human_review"]
                or diff != ({"audio"} if i==3 else set())):
            raise ValueError("审计与试标记录不一致、模型变更超出范围，或已人工复核。")
        if s["previous"] != overall or s["overall"] != overall + s["attempts"]:
            raise ValueError("请求台账不连续，请按顺序提供主批和复测目录。")
        overall = s["overall"]
        rows = [x for group in doc["items"] for x in group["attempts"]]
        provenance = read(root/"provenance.json") if (root/"provenance.json").is_file() else {}
        no_channel = sum(err.get("role")=="audio" and err.get("status")==503
                         and "no available channel" in err.get("codes", [])
                         for err in provenance.get("http_errors", []))
        rounds.append(dict(label=ROUNDS[i], run_id=root.name, calls=s["attempts"],
                           audio_model=doc["models"].get("audio"),
                           audio_unavailable=no_channel,
                           audio_calls=audit.get("roles",{}).get("audio",{}).get("attempts",0),
                           reused=sum(bool(x.get("identical")) for x in provenance.get("reused_requests",[])),
                           http=audit["http"], issues=audit["issues"], **_counts(rows)))
        for row in rows:
            key = row["event_group_id"]
            prior = latest.get(key)
            if i and (not prior or any(row[k] != prior[k] for k in ("scene", "video", "dataset", "start"))):
                raise ValueError("复测对象与主批记录不匹配。")
            if i==3 and (prior["stage"] != "audio" or prior["status"] != "error"
                         or any(row.get(k) != prior.get(k)
                                for k in ("timeline","goal","gap","evidence","anchors","end"))):
                raise ValueError("更换音频模型时，候选不属于音频中断或其上游内容已改变。")
            if (prior and prior.get("prefix_mp4") and row.get("attempt_calls") == 0
                    and row["stage"] == "extract" and row["status"] == "error"):
                cache_stops.add((i, key))
            latest[key] = row
    windows = main["screened_windows"]
    scenes = {sc: dict(windows=n, **_counts([r for r in latest.values() if r["scene"] == sc]))
              for sc, n in windows.items()}
    calls = overall - previous
    if calls > main["limit"] or overall > CAP:
        raise ValueError("合并后的请求数超过上限。")
    evidence=[e for row in latest.values() for e in row.get("evidence",[])]
    return dict(windows=sum(windows.values()), rounds=rounds, scenes=scenes,
                evidence=dict(total=len(evidence), original_time=sum(e.get("time_source")=="source" for e in evidence),
                              ready=sum("evidence_ready" in e for e in evidence)),
                latest=_counts(list(latest.values())), cache_stops=len(cache_stops),
                previous=previous, calls=calls, overall=overall, limit=main["limit"],
                remaining=min(main["limit"] - calls, CAP - overall),
                cumulative_limit=CAP, cumulative_remaining=CAP - overall, human_review=False), cache_stops


STYLE = """<style>
.scroll{overflow-x:auto;margin:14px 0;background:white;border-radius:12px}
table{border-collapse:collapse;width:100%;white-space:nowrap}
th,td{padding:7px 14px;text-align:right;border-bottom:1px solid #e7edf1}
th:first-child,td:first-child{text-align:left}
thead{background:#e1f4ef}nav button{min-width:180px;font-size:14px}
nav button small{display:block}nav button span{font-size:13px}
header button{padding:4px 12px;color:#006957}nav{max-height:265px;overflow:auto}
header .quick{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
</style>"""


def _header(r, batches, quick):
    total = r["latest"]
    calls = "　".join(f'{b["label"]} {b["calls"]} 次' for b in r["rounds"])
    head = (view.HEAD.replace("主动问询标注结果", "主动问询 · 主批与技术复测")
            .replace("试标结果", "技术复测").replace("</head>", STYLE + "</head>"))
    parts = [head,
             f'<p>主批筛选 {r["windows"]} 个窗口，共尝试 {total["candidates"]} 条不同候选。'
             f'按每条候选最后一次记录统计，<strong>{total["complete"]} 条三题齐全，'
             f'{total["passed"]} 条自动通过。</strong> 标注内容尚未人工确认。</p>',
             '<div class="scroll"><table><thead><tr><th>场景</th><th>筛选窗口</th><th>不同候选</th>'
             '<th>形成时间轴</th><th>三题齐全</th><th>自动通过</th><th>最后停留阶段</th></tr></thead><tbody>']
    for scene, counts in r["scenes"].items():
        stages = " · ".join(f"{view.h(view.STAGES.get(k,k))} × {v}" for k,v in counts["stages"].items())
        cells = "".join(f"<td>{counts[k]}</td>" for k in ("windows","candidates","timelines","complete","passed"))
        parts.append(f'<tr><td>{view.h(scene)}　{view.SCENES.get(scene,"")}</td>{cells}<td>{stages or "—"}</td></tr>')
    parts += ['</tbody></table></div>',
              f'<p>{calls}　共 {r["calls"]} / {r["limit"]} 次，本轮余 {r["remaining"]} 次。'
              f'累计 {r["overall"]} / {r["cumulative_limit"]} 次，余 {r["cumulative_remaining"]} 次。</p>',
              '<p>复测沿用主批候选，复用通过一致性检查的上游结果。下方按轮次保留全部尝试，'
              '同一场景内沿用主批编号。切换标签可查看每次的声画、题目或中断原因。</p>']
    evidence=r["evidence"]
    if evidence["total"]:
        parts.append(f'<p>保留的 {evidence["total"]} 条证据中，{evidence["original_time"]} 条沿用原标注的起止时间，'
                     f'{evidence["ready"]} 条记录了关键事实可确认的时间。程序仅核对结构和时间约束，未判断内容准确性。</p>')
    if len(batches)==4:
        last=r["rounds"][-1]
        parts.append('<p><strong>独立音频岗</strong>　'+view.h(r["rounds"][0]["audio_model"])+' → '
                     +view.h(last["audio_model"])+'，其他岗位沿用主批模型。'
                     +f'这次续跑完成双路观察 {last["observed"]} 条。下表按实际生成的题目字段计数。</p>'
                     +'<div class="scroll"><table><thead><tr><th>更换后</th><th>感知</th><th>问询</th>'
                     +'<th>使用</th><th>自动通过</th></tr></thead><tbody>')
        for group in batches[-1][1]["items"]:
            row=_counts(group["attempts"])
            cells=''.join(f'<td>{row["questions"][k]}</td>' for k in ("p","i","u"))
            parts.append(f'<tr><td>{view.h(group["scene"])}</td>{cells}<td>{row["passed"]}</td></tr>')
        parts.append('</tbody></table></div>')
    for b in r["rounds"]:
        if b["audio_unavailable"]:
            parts.append(f'<p class="warn">{b["label"]}中有 {b["audio_unavailable"]} 次独立音频请求返回 HTTP 503。'
                         '网关报告无可用通道。</p>')
    if r["cache_stops"]:
        parts.append('<p class="warn">有复测在缓存一致性检查阶段停止，未发送新请求。后续复测单独列出。</p>')
    if any(b["issues"] for b in r["rounds"]):
        parts.append('<p class="warn">程序审计发现异常，请展开对应轮次查看。</p>')
    parts += [view._details("主批标注模型", batches[0][1]["models"]),
              view._details("各轮请求和技术审计", {ROUNDS[i]: a for i, (_, _, a) in enumerate(batches)}),
              '<div class="quick">' + "".join(f'<button data-go="{n}">查看 {view.h(sc)} · 最新可播放片段</button>'
                                                for sc,n in sorted(quick.items()))+'</div></header>']
    return "".join(parts)


def bundle(primary, io, audio=None, alternate=None):
    if alternate and not audio:
        raise ValueError("更换模型的复测需要提供原音频复测记录。")
    roots = [Path(p).resolve() for p in (primary, io, audio, alternate) if p is not None]
    batches = [(p, read(p/"annotations.json"), read(p/"audit.json"))
               for p in roots]
    report, cache_stops = _report(batches)
    cache, tabs, panels, numbers, quick = {}, [], [], {}, {}
    for i, (root, doc, _) in enumerate(batches):
        for group in doc["items"]:
            for row in group["attempts"] or [group]:
                x = dict(row)
                key = x.get("event_group_id")
                name = "未入选"
                if key:
                    name = "候选 " + str(numbers.setdefault(key, x["attempt_number"]))
                    x.update({k: group[k] for k in ("attempts","mining","stopped","format_retries") if k in group})
                label = f"{ROUNDS[i]} · {name}"
                if (i, key) in cache_stops:
                    label += " · 缓存保护，0 次请求"
                tab, panel = view._panel(x, len(tabs), root, cache)
                if 'data-key=' in panel:
                    quick[row["scene"]]=len(tabs)
                tabs.append(tab.replace("<br>", f"<small>{view.h(label)}</small>", 1))
                panels.append(panel.replace("<h2>", f"<small>{view.h(label)}</small><h2>", 1))
    dest = batches[0][0]
    name = "results" if alternate else "verification"
    with (dest/(name+".html")).open("w", encoding="utf-8") as f:
        f.write(_header(report, batches, quick) + "<nav>" + "".join(tabs) + "</nav><main>" + "".join(panels) + "</main>")
        for k, v in cache.items():
            f.write(f'<script type="application/octet-stream" id="media-{k}">{v}</script>')
        initial = quick[min(quick)] if quick else 0
        jump = """document.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>{
  const i=Number(b.dataset.go); select(i);
  if(!panels[i].querySelector('section video'))panels[i].querySelector('.source').open=true;
  panels[i].scrollIntoView({block:'start'});
});"""
        f.write(view.SCRIPT.replace('select(0);',jump+f'\nselect({initial});'))
    (dest/(name+".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("io", type=Path)
    parser.add_argument("audio", nargs="?", type=Path)
    parser.add_argument("alternate", nargs="?", type=Path)
    args = parser.parse_args()
    print(json.dumps(bundle(args.primary, args.io, args.audio, args.alternate), ensure_ascii=False))
