"""Offline diagnostics of rejected timelines. Never reruns, scores, repairs or selects examples."""
import argparse
import json
from pathlib import Path

from .pilot import save
from .trial_clock import REACTION_SECONDS
from .trial_language import trace_inputs
from .trial_report import render


def diagnose(row, extract, proposal, duration):
    events = extract["evidence"]
    anchors = proposal["anchors"]
    table = {x["id"]: x for x in events}
    issues, bad, timeline = {}, {}, []
    for field, value in anchors.items():
        keys = value if isinstance(value, list) else [value]
        missing = [x for x in keys if x is not None and x not in table]
        if missing:
            bad[field] = missing
    for event in events:
        a, b, ready = (event[k] for k in ("start", "end", "evidence_ready"))
        flags = []
        if ready < a:
            flags.append("可确认时刻早于事件开始")
        if ready > b:
            flags.append("可确认时刻晚于事件结束")
        if a < 0 or b > duration:
            flags.append("事件越界")
        if flags:
            issues[event["id"]] = flags
        shifted = {k: round(event[k]+row["start"], 4) for k in ("start","end","evidence_ready")}
        timeline.append(dict(event, **shifted))
    diagnostics = {"原始证据数":len(events), "时间矛盾":issues, "锚点引用了不存在的证据ID":bad}
    notes = [f"提取了 {len(events)} 条证据。"]
    if issues:
        notes.append(f"{len(issues)} 条时间矛盾。")
    if bad:
        notes.append("以下字段引用了不存在的证据编号：" + "、".join(bad) + "。")
    if not issues and not bad and anchors.get("context"):
        first = max(table[k]["evidence_ready"] for k in anchors["context"])
        ends = {k: table[anchors[k]]["start"] for k in ("trigger","deadline","first_leak") if anchors.get(k)}
        if anchors.get("available"):
            ends["available"] = table[anchors["available"]]["evidence_ready"]
        last = min([duration, *ends.values()])
        slack = round(last-first, 4)
        diagnostics.update({"上下文最早就绪_母片秒":round(row["start"]+first, 4),
                            "最早上界_母片秒":round(row["start"]+last, 4),
                            "可用间隔上界_秒":slack, "预设反应时间_秒":REACTION_SECONDS})
        notes.append(f"上下文就绪后至最早限制点最多有 {slack:g} 秒，程序预留反应时间 {REACTION_SECONDS:g} 秒。")
    row.update(anchors=anchors, evidence=timeline, diagnostics=diagnostics,
               original_error=row.get("message"), message="".join(notes))


def export(root):
    read = lambda path: json.loads(path.read_bytes())
    data = read(root/"annotations.json")
    if data.get("schema") == "isolated-trial-v2":
        # Candidate-level diagnostics are already exported. Never join across attempts.
        save(root/"diagnostics.json", data)
        render(root, diagnostic=True)
        return
    records = {}
    for file in sorted((root/"requests").glob("*-request.json")):
        req = read(file)
        if req["step"] not in ("extract","gap","mine"):
            continue
        info = trace_inputs(req["prompt"])
        records[req["scene"],req["step"]] = (info, read(file.with_name(
            file.name.replace("-request.json", "-result.json")))["parsed"])
    for row in data["items"]:
        scene = row["scene"]
        if row["stage"] == "timeline" and row["status"] == "rejected":
            ip, ev = records[scene,"extract"]
            diagnose(row, ev, records[scene,"gap"][1], ip["duration"])
        if row["stage"] == "mine" and row["status"] == "rejected":
            ip, result = records[scene,"mine"]
            row["diagnostics"] = {"输入窗口数":len(ip["windows"]), "召回数":len(result["picks"])}
            row["message"] = f"初筛输入 {len(ip['windows'])} 个候选窗口。" + row["message"]
    save(root/"diagnostics.json", data)
    render(root, diagnostic=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按程序检测记录输出，保留原始结果。")
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root)
