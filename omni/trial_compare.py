"""Offline structural comparison of two pilots. Never include prompts, media or model prose."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .trial_report import SCENES, STAGES, STATUS


FIELDS = {"media": "原片", "timeline": "时间线", "prefix_mp4": "前缀",
          "visible_history": "声画观察", "p": "感知", "i": "问询", "u": "使用"}
MINE = {"windows": "窗口", "picks": "提名", "too_short": "时间不足", "invalid": "引用或格式无效",
        "eligible": "保留", "unknown": "其中边界待核"}
ROUNDS = (("previous", "上一轮"), ("current", "本轮"))


def _num(n):
    return n if type(n) is int and n >= 0 else None


def _sum(numbers):
    numbers = list(numbers)
    return None if None in numbers else sum(numbers)


def _code(label, allowed):
    return label if isinstance(label, str) and label in allowed else "unknown"


def _stage(row):
    step = row.get("stage")
    if isinstance(step, str):
        step = step.removesuffix("_format")
    return _code(step, STAGES)


def _status(row):
    return _code(row.get("status"), STATUS)


def _counts(rows):
    # Match omni.trial.launch's definitions of complete and passed.
    return dict(n=len(rows),
                complete=sum(all(k in r for k in ("p", "i", "u")) for r in rows),
                passed=sum(_status(r) == "pending" for r in rows),
                fields={k: sum(k in r for r in rows) for k in FIELDS},
                statuses=dict(Counter(map(_status, rows))),
                terminal_stages=dict(Counter(map(_stage, rows))))


def _mining(batches):
    if batches is None:
        return None
    return {key: _sum(_num(batch.get(key)) for batch in batches) for key in MINE}


def summarize(data):
    """Only whitelisted enum codes and counts may leave this function."""
    rows = data["items"]
    by_scene = {}
    for r in rows:
        scene = r["scene"]
        if scene not in SCENES or scene in by_scene:
            raise ValueError("场景编号无效或重复，无法统计每类展示记录。")
        attempts = r.get("attempts")
        by_scene[scene] = dict(
            stage=_stage(r), status=_status(r), calls=_num(r.get("scene_calls")),
            recorded=[k for k in FIELDS if k in r],
            mining=_mining(r.get("mining")),
            # A missing list means the denominator is unknown. An empty list is a real zero.
            candidates=_counts(attempts) if attempts is not None else None,
        )
    summary = data["summary"]
    result = dict(api_calls=_num(summary.get("attempts")), api_limit=_num(summary.get("limit")),
                  selected=_counts(rows), scenes=by_scene, candidates=None, mining=None)
    if rows and all(r.get("attempts") is not None for r in rows):
        result["candidates"] = _counts([a for r in rows for a in r["attempts"]])
    if rows and all(r.get("mining") is not None for r in rows):
        result["mining"] = _mining([b for r in rows for b in r["mining"]])
    return result


def _v(value):
    return "—" if value is None else str(value)


def _table(headers, body):
    th = "".join(f"<th scope='col'>{label}</th>" for label in headers)
    tr = "".join("<tr>" + "".join(f"<td>{_v(cell)}</td>" for cell in cells) + "</tr>" for cells in body)
    return f"<div class='scroll'><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>"


def _stage_breakdown(counts):
    if counts is None:
        return None
    return " · ".join(f"{STAGES.get(k, '未知')} {v}" for k, v in counts["terminal_stages"].items()) or "无尝试"


def _label(scene):
    return f"<b>{scene}</b>　{SCENES[scene]}"


def _bars(rounds):
    out = []
    for field, label in FIELDS.items():
        bars = []
        for key, name in ROUNDS:
            group = rounds[key]["selected"]
            n, count = group["n"], group["fields"][field]
            percent = 100 * count / n if n else 0
            bars.append(f"<div class='{key}'>{name}<i><em style='width:{percent:.2f}%'></em></i>"
                        f"<b>{count} / {n}</b></div>")
        out.append(f"<section><strong>{label}</strong>{''.join(bars)}</section>")
    return "<div class='bars'>" + "".join(out) + "</div>"


def _outcomes(rounds):
    rows = []
    for scene in SCENES:
        if not any(scene in group["scenes"] for group in rounds.values()):
            continue
        row = [_label(scene)]
        for key, _ in ROUNDS:
            s = rounds[key]["scenes"].get(scene)
            if not s:
                row.extend((None, None))
                continue
            status, stage = STATUS.get(s["status"], "未知"), STAGES.get(s["stage"], "未知环节")
            questions = "、".join(FIELDS[k] for k in ("p","i","u") if k in s["recorded"])
            row.extend((f"{stage}<br><small>{status}</small>", questions or "无"))
        rows.append(row)
    return _table(["场景", "上轮终点", "上轮题目", "本轮终点", "本轮题目"], rows)


def _all(rows):
    totals = []
    for key, name in ROUNDS:
        batch = rows[key]
        candidates = batch["candidates"] or {}
        mine = batch["mining"] or {}
        totals.append([name, mine.get("windows"), mine.get("picks"), mine.get("eligible"),
                       candidates.get("n"), candidates.get("complete"), candidates.get("passed")])
    out = _table(["批次", "窗口", "提名", "保留", "实际尝试", "三题齐全", "自动通过"], totals)
    for key, name in ROUNDS:
        batch = rows[key]
        if not any(v["mining"] is not None or v["candidates"] is not None for v in batch["scenes"].values()):
            continue
        mining, results = [], []
        for scene, item in sorted(batch["scenes"].items()):
            m, c = item["mining"] or {}, item["candidates"]
            mining.append([scene, *(m.get(k) for k in MINE)])
            results.append([scene, item["calls"], (c or {}).get("n"),
                            *((c or {}).get("fields", {}).get(k) for k in FIELDS if k != "media"),
                            (c or {}).get("complete"), (c or {}).get("passed"), _stage_breakdown(c)])
        out += f"<h3>{name} · 已返回的初筛批次</h3>" + _table(["场景", *MINE.values()], mining)
        out += f"<h3>{name} · 全部候选尝试</h3>" + _table(
            ["场景", "请求", "尝试", *list(FIELDS.values())[1:], "三题齐全", "自动通过", "最终环节及次数"],
            results)
    return out


HEAD = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>主动问询 · 两轮试标对比</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1240px;padding:32px clamp(12px,4vw,48px);
background:#f3f6f7;color:#153245;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
p,small,footer{color:#506476}h1,h2,h3,p{margin:0 0 10px}h1{font-size:29px}h2{font-size:21px;margin-top:34px}
h3{font-size:16px;margin-top:24px}header{border-top:4px solid #006d63;padding-top:18px}
.scroll{overflow-x:auto;background:white;border:1px solid #d9e5e9;border-radius:12px;margin:14px 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:10px 12px;text-align:left;white-space:nowrap}th{background:#e6eef2}
td{border-top:1px solid #e0e9ec}td:last-child{white-space:normal;min-width:100px}
.bars{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:9px;margin:12px 0 18px}
section{padding:13px 16px;background:#fff;border-radius:12px}
section div{display:flex;gap:10px;align-items:center;font-size:13px;margin-top:5px}
i,em{display:block;border-radius:5px;height:8px}i{flex:1;background:#edf2f5}
.previous em{background:#94a9ba}.current em{background:#008376}.current,strong{color:#00665c}
footer{border-top:1px solid #cfdae0;margin-top:24px;padding:14px 0;font-size:14px}
@media print{.scroll{overflow:visible}th,td{white-space:normal;font-size:11px;padding:4px}}
</style></head><body><header><small>OMNI / PROACTIVE　·　自动流程验证</small>
<h1>两轮试标对比</h1><p>按流程记录统计产出与停止环节。自动质检通过的样本仍待人工确认，表中不能据此判断答案正确率。</p></header>"""


def report(rounds):
    body = []
    for key, name in ROUNDS:
        group = rounds[key]
        summary = group["selected"]
        body.append([name, group["api_calls"], group["api_limit"], summary["n"], summary["complete"],
                     summary["passed"], *(summary["statuses"].get(k, 0) for k in ("control","review","rejected","error"))])
    return "".join([
        HEAD, "<h2>每个场景一条展示记录</h2>",
        _table(["批次", "请求", "上限", "场景", "三题齐全", "自动通过", "对照", "争议", "淘汰", "错误"], body),
        "<p>三题齐全表示已保存感知、问询、使用三个字段。即使质检未通过，也可能三题齐全。</p>",
        _bars(rounds), _outcomes(rounds),
        "<h2>初筛与全部候选尝试</h2><p>实际尝试包括递补及取片失败。展示记录已计入候选时只统计一次。"
        "初筛保留项还可能等待后续核实，实际尝试数可以小于保留数。</p>",
        _all(rounds),
        "<footer>各列按实际保存的字段分别计数。请求包含筛选、修复和失败请求。"
        "“—”表示未记录或不适用，0 表示记录中没有。"
        "两轮可能有不同的候选范围和请求量，差异无法单独归因于模型或框架。</footer></body></html>",
    ])


def compare(previous, current):
    root = Path(current)
    rounds = {}
    for path, (key, _) in zip((Path(previous), root), ROUNDS):
        data = json.loads((path / "annotations.json").read_bytes())
        rounds[key] = summarize(data)
    (root / "comparison.json").write_text(json.dumps(rounds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "comparison.html").write_text(report(rounds), encoding="utf-8")
    return rounds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线对比两轮标注流程的结构化计数")
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    compare(args.previous, args.current)
