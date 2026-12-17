"""Read-only candidate inspection. Does not invoke providers, change labels, or rank samples."""
import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from . import trial_report as view
from .settings import find_ffmpeg
from .trial_clock import REACTION_SECONDS
from .trial_language import trace_inputs


def read(path):
    return json.loads(path.read_bytes())


def ledger(root):
    calls = []
    for f in sorted((root/"requests").glob("*-request.json")):
        req = read(f)
        out = read(f.with_name(f.name.replace("request.json","result.json")))
        raw = req.get("prompt")
        inputs = trace_inputs(raw) if raw else {}
        calls.append((req, out, inputs))
    return calls


def audit(root, previous=None):
    """Validate counts and key isolation with metadata only. No judgement on model content."""
    doc = read(root/"annotations.json")
    summary = read(root/"summary.json")
    calls = ledger(root)
    issues, stats, steps, http = Counter(), Counter(), Counter(), Counter()
    def require(ok, what):
        if not ok:
            issues[what] += 1
    require(summary == doc["summary"], "summary_disagrees")
    require(len(calls) == summary["attempts"] <= summary["limit"], "attempt_count")
    require(summary["overall"] == summary["previous"] + len(calls) <= 200, "cumulative_budget")
    require(not doc["human_review"], "human_intervention")
    items = doc["items"]
    candidates = [a for x in items for a in x.get("attempts", [])]
    require(sum(x["scene_calls"] for x in items) == len(calls), "scene_calls")
    require(len(set((a["dataset"], a["video"]) for a in candidates)) == len(candidates), "source_reuse")
    by_id = {a["event_group_id"]:a for a in candidates}
    if previous:
        old = ledger(previous)
        def first_batch(items):
            return {q["scene"]:{k:[{f:e[f] for f in ("id","start","end","kind","text")} for e in ev]
                                for k,ev in ip["windows"].items()}
                    for q,_,ip in items if q["step"] == "mine"}
        current, prior = first_batch(calls), first_batch(old)
        stats["matched_first_batches"] = sum(w == prior.get(k) for k,w in current.items())
        stats["same_first_windows"] = sum(win == prior.get(k,{}).get(id_)
                          for k,w in current.items() for id_,win in w.items())
        stats["previous_candidates_reused"] = len(
            {i.get("event_group_id") for i in read(previous/"annotations.json")["items"]} & set(by_id))
    digest = {}
    ff = find_ffmpeg("auto")
    for a in candidates:
        checks=a.get("checks") or {}
        stats["perception_decided"]+=int((a.get("p") or {}).get("answer") in ("ASK","WAIT","ANSWER"))
        stats["inquiry_generated"]+=int(bool(a.get("i")))
        stats["inquiry_unique"]+=int(bool(a.get("i")) and checks.get("question_unique") is True)
        stats["two_deliveries"]+=int(bool(a.get("u") and a.get("alternative")))
        stats["pending"]+=int(a.get("status")=="pending")
        ignored={op["observation_id"] for op in a.get("operations",[])
                 if op.get("step")=="quarantine_clipped_exact"}
        if ignored:
            stats["isolated_observations"]+=len(ignored)
            require(not ignored.intersection(e["id"] for e in a.get("evidence",[])), "quarantine_leak")
            require(a["status"] not in ("pending","control"),"quarantine_autoaccepted")
        for key in ("media","prefix_mp4"):
            if not a.get(key):
                continue
            path = (root / a[key]).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                issues["media_missing"] += 1
                continue
            digest[a["event_group_id"],key] = hashlib.sha256(path.read_bytes()).hexdigest()
            proc = subprocess.run([ff,"-nostdin","-v","error","-xerror","-threads","2","-i",str(path),
                               "-map","0:v:0","-map","0:a:0","-f","null","-"],
                              timeout=120, capture_output=True)
            require(proc.returncode==0, "av_decode")
            stats["decoded_clips"] += int(proc.returncode==0)
        ev = a.get("evidence") or []
        ids = {e["id"] for e in ev}
        if ev:
            stats["candidates_with_evidence"] += 1
            stats["total_evidence"] += len(ev)
            stats["using_original_times"] += sum(e.get("time_source")=="source" for e in ev)
            stats["ready_markers"] += sum("evidence_ready" in e for e in ev)
            require(len(ids) == len(ev) and all(k.startswith("EV_") for k in ids), "canonical_ids")
        if a.get("anchors"):
            refs = {v for field in a["anchors"].values()
                    for v in (field if isinstance(field,list) else [field]) if v is not None}
            require(refs <= ids, "unresolved_anchors")
            stats["anchored_candidates"] += 1
        if a.get("timeline"):
            t=a["timeline"]
            require(a["start"]<=t["join"]<t["cut"]<a["end"], "cut_range")
            require(t.get("trigger") is None or t["trigger"]-t["cut"] >= REACTION_SECONDS-1e-6,
                    "reaction_margin")
            require(digest.get((a["event_group_id"],"media"))!=digest.get((a["event_group_id"],"prefix_mp4")),
                    "identical_prefix")
            stats["legal_timelines"]+=1
        if a.get("p") and a.get("i") and a.get("u"):
            require(len(a["i"]["options"])==4 and 0<=a["i"]["correct"]<4 and bool(a["u"].get("rubric"))
                    and bool(a.get("feedback")) and set(a.get("support",[]))<=ids, "piu_structure")
            stats["complete_candidates"]+=1
        if a.get("status")=="pending":
            require(all(k in a for k in ("p","i","u","feedback","alternative"))
                    and not a.get("checks",{}).get("flags"),"automatic_pass")
    roles = defaultdict(Counter)
    for q,r,inp in calls:
        role,step,key = q["role"],q["step"].removesuffix("_format"),q.get("event_group_id")
        http[str(r.get("status",0))]+=1
        steps[q["step"]] += 1
        roles[role]["attempts"] += 1
        roles[role]["parsed"] += int(bool(r.get("parsed")))
        require(q["model"]==doc["models"][role],"model_mismatch")
        if step=="gap":
            require(set(inp)=={"duration","scene","definition","evidence"} and
                    all(set(e)=={"id","modality","fact","start","end"} for e in inp["evidence"]),
                    "raw_index_in_gap")
        if step=="extract":
            require(q["media_sha256"]==digest.get((key,"media")),"wrong_full_clip")
        if step in ("visual","audio"):
            require(set(inp) in ({"goal"},set()) and q["media_sha256"]==digest.get((key,"prefix_mp4")),
                    "observer_input")
        keys = {"perception":{"goal","visible"},
                "choice_check":{"goal","visible","options"},"choice_recheck":{"goal","visible","options"},
                "feedback":{"question","evidence"},
                "factual":{"goal","visible","question","feedback"},
                "counterfactual":{"goal","visible","question","feedback"}}
        if doc.get("schema") == "isolated-trial-v3":
            keys["support_check"] = {"slot","method","evidence"}
            keys["feedback"] = {"question","minimum","visible","evidence"}
            keys["inquiry"] = {"goal","visible","slot","method","possibilities"}
            keys["exchange_check"] = {"goal","visible","question","factual","counterfactual"}
            row = by_id.get(key,{})
            if step=="support_check":
                require(set(e["id"] for e in inp["evidence"]) == set(row["anchors"]["truth"])
                        and all(set(e)=={"id","start","end","modality","fact"} for e in inp["evidence"]),
                        "support_check_scope")
            if step=="inquiry_repair":
                require(set(inp) in (keys["inquiry"],keys["inquiry"]|{"fixed_question"}),"inquiry_repair_context")
            if step=="inquiry" and row.get("checks",{}).get("perception"):
                hypotheses=row["checks"]["perception"].get("states",[])
                require(inp.get("possibilities")==[s["state"] for s in hypotheses],"hypotheses_changed")
            if "visible" in inp:
                require(row.get("visible_history")==inp["visible"], "observer_history_changed")
            if step in ("factual","counterfactual","feedback") and row.get("i"):
                item=row["i"]
                require(inp.get("question")==item["options"][item["correct"]], "question_changed")
                if step=="feedback":
                    require(inp.get("minimum")==item["minimum"] and
                            [e["id"] for e in inp["evidence"]]==[e["id"] for e in row["evidence"]
                                 if e["id"] in row["anchors"]["truth"]], "invalid_support_input")
                    if row.get("feedback"):
                        from .trial_dialog import render_pair
                        pair=render_pair(r.get("parsed") or {})
                        require(bool(pair) and pair[0]==row["feedback"] and
                                ("alternative" not in row or pair[1]==row["alternative"]["feedback"]),
                                "changed_reply_pair")
                if step=="factual" and row.get("feedback"):
                    require(inp.get("feedback")==row["feedback"], "factual_mismatch")
                if step=="counterfactual" and row.get("alternative"):
                    require(inp.get("feedback")==row["alternative"]["feedback"], "counterfactual_mismatch")
        if step in keys:
            require(set(inp)==keys[step], "unexpected_inputs_"+step)
    return dict(summary=summary, roles=dict(roles), stages=steps, http=http, statistics=stats,
                issues=dict(issues),scope="仅核对请求、时间、音视频解码和数据结构。未复核标注语义。")


def render_all(root, report):
    """All panels in the original trial order, including unsuccessful attempts."""
    data = read(root/"annotations.json")
    cache, tabs, panels = {}, [], []
    for group in data["items"]:
        for a in group.get("attempts") or [group]:
            x = dict(a)
            if a.get("attempt_number") is not None:
                x.update(mining=group.get("mining",[]), attempts=group.get("attempts"),
                         stopped=group.get("stopped"),format_retries=group.get("format_retries"))
            label = (" · 候选 "+str(a["attempt_number"])) if a.get("attempt_number") else " · 未入选"
            tab, panel = view._panel(x,len(tabs),root,cache)
            tabs.append(tab.replace("<br>",view.h(label)+"<br>",1))
            panels.append(panel)
    s=report["summary"]
    head = (view.HEAD.replace("主动问询标注结果","逐条查看自动试标")
            + f'<p>共检查 {sum(s["screened_windows"].values())} 个窗口，尝试 {sum(s["attempted_candidates"].values())} 条候选。'
            + f'其中 {report["statistics"].get("complete_candidates",0)} 条三题齐全，{s["passed"]} 条通过自动质检。</p>'
            + '<p>候选按程序尝试的顺序排列，保留淘汰、对照及有争议的记录。自动结果仍需人工确认。</p>'
            + view._details("各角色请求与解析计数",report["roles"]) + view._details("本次验证记录",report)
            + view._details("标注模型",data["models"]) + "</header>")
    with (root/"all-attempts.html").open("w",encoding="utf-8") as f:
        f.write(head+"<nav>"+"".join(tabs)+"</nav><main>"+"".join(panels)+"</main>")
        for k,v in cache.items():
            f.write(f'<script type="application/octet-stream" id="media-{k}">{v}</script>')
        f.write(view.SCRIPT)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--previous",type=Path)
    args=p.parse_args()
    root=args.run.resolve()
    result=audit(root,args.previous)
    render_all(root,result)
    (root/"audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))
