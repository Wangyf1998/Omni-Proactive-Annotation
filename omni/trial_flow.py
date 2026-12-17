"""Bounded, independent pilot using the existing event index, never an earlier trial's plan."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from . import pilot, stream
from .trial_language import DEFINITIONS, task_prompt
from .trial_api import TrialFailure
from .trial_clock import timeline
from .trial_evidence import (EXTRACT, EXTRACT_EN, check_support, guard_quarantine, localize,
                             normalize, public_table, resolve_anchors)
from .trial_mining import event_index, iter_picks, pool_groups
from .trial_dialog import interact

OBSERVE = {
    "visual": "只根据所给无声画面记录可辨识物体、动作、数量和属性。不要推断帧间或接入前的动作。",
    "audio": "只根据声音记录逐段原话、可区分的说话人、环境声及操作声。声音来源不明确时不要推断。",
}
OBS_FORMAT = """列出任务相关的直接证据、已经开始的信息获取行为与未知事实。不要决定助手应做什么。
时间为相对本次输入起点的秒数。不存在的证据填空数组。
返回 {"facts":[{"time":0.0,"fact":"直接观察"}],"ongoing_actions":[],"unknown_facts":[]}。"""


OBSERVE_EN = {
    "visual": "Record identifiable objects, actions, quantities and attributes from the silent "
              "frames. Do not infer events between frames or before joining. ",
    "audio": "Report only audible speech, distinct speakers, environmental and operational sounds. "
             "Do not guess their source. Separate what people claim from what sounds establish. ",
}
OBS_FORMAT_EN = """List direct evidence, ongoing information gathering and unknown facts for this
request. Do not decide what the assistant should do. Use seconds relative to this input.
Use empty lists for absent evidence. Return
{"facts":[{"time":0.0,"fact":"direct observation"}],"ongoing_actions":[],"unknown_facts":[]}."""


def compress(ff, src, dst, duration):
    rate = max(240, min(730, int(11000 / duration) - 64))
    subprocess.run([ff, "-nostdin", "-v", "error", "-xerror", "-i", str(src),
                    "-map", "0:v:0", "-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
                    "-vf", "scale='trunc(min(iw,640)/2)*2':-2", "-threads", "3", "-c:v", "libx264",
                    "-crf", "25", "-maxrate", str(rate)+"k", "-bufsize", str(rate)+"k",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k", "-ac", "1",
                    "-movflags", "+faststart", str(dst)], capture_output=True, check=True, timeout=150)


def validate_gap(proposal):
    values = proposal.get("states")
    if not (all(pilot.nonempty(proposal.get(k)) for k in ("goal", "slot", "method"))
            and isinstance(proposal.get("anchors"), dict)
            and isinstance(values, list) and len(values) >= 2
            and all(isinstance(v, dict) and v.get("value") is not None and
                    pilot.nonempty(v.get("output")) for v in values)
            and all(len({pilot.dump(v[k]) for v in values}) >= 2 for k in ("value", "output"))):
        raise TrialFailure("gap", "缺少委托、客观变量、取证方式、事件锚点或不同交付的相容状态。")



def _absolute(ev, lo):
    return [dict(e, **{k: round(lo+e[k], 6) for k in ("start","end","evidence_ready") if k in e})
            for e in ev]


def _candidate(scene, key, r, pick, index, root, ff, ledger, n):
    call = partial(ledger.request, scene)
    name = scene if n == 1 else f"{scene}-{n:02d}"
    row = dict(scene=scene, stage="fetch", status="rejected", human_status="pending",
               event_group_id=r["id"], window=key, video=r["source"]["video"],
               dataset=r["source"]["dataset"], start=r["start"], source_events=pick["events"],
               operations=[])
    ledger.active[scene] = r["id"]
    try:
        src = root / "media" / (name + "-source.mp4")
        try:
            av = stream.fetch_clip(r["source"], r["start"], r["end"], src, ffmpeg=ff, ffprobe=None)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            return dict(row, message=f"原片读取失败（{type(exc).__name__}）。")
        if av["near_silent"] or av["sha256"] != pilot.digest(src):
            return dict(row, message="音轨近乎静音或源片校验不通过。")
        duration = round(min(av["duration_s"], av["audio_duration_s"], r["end"]-r["start"]), 3)
        lo = r["start"]
        row.update(stage="encode", end=round(lo+duration, 3))
        full = root / "media" / (name + "-full.mp4")
        compress(ff, src, full, duration)
        row.update(stage="extract", media=full.relative_to(root).as_posix())
        raw = call("extractor", "extract", EXTRACT_EN if ledger.language == "en" else EXTRACT,
                   dict(duration=duration,events=index), full)
        return from_evidence(row, raw, index, duration, root, ff, ledger)
    except TrialFailure as exc:
        return dict(row, status="error", stage=exc.step, message=str(exc))
    except Exception as exc:
        return dict(row, status="error", message="该阶段出现技术错误（"+type(exc).__name__+"）。")


def from_evidence(row, raw, index, duration, root, ff, ledger, *, through_cut_only=False):
    """One implementation for a fresh extraction and a bounded, cached boundary diagnostic."""
    scene, lo = row["scene"], row["start"]
    language = getattr(ledger, "language", "zh")
    call = partial(ledger.request, scene)
    full = root / row["media"]
    pre = full.with_name(full.name.removesuffix("-full.mp4") + "-prefix.mp4")
    try:
        try:
            ev = normalize(raw, index, duration, quarantine=row["operations"])
        except ValueError as exc:
            return dict(row, message=str(exc))
        row.update(stage="gap", evidence=_absolute(ev, lo))
        gap = call("constructor", "gap", task_prompt(language),
                   dict(scene=scene, definition=DEFINITIONS[language][scene],
                        evidence=public_table(ev), duration=duration))
        if gap.get("insufficient"):
            return dict(row, message=str(gap.get("reason") or "证据不足。"))
        try:
            validate_gap(gap)
        except TrialFailure as exc:
            return dict(row, message=str(exc))
        row.update(stage="anchors", goal=gap["goal"],
                   gap={k: gap[k] for k in ("slot", "method", "states")})
        try:
            anchors = resolve_anchors(scene, ev, gap, call, row["operations"], language=language)
            row.update(anchors=anchors, stage="support_check")
            row["support_checked_ids"] = check_support(call, gap, ev, anchors, language=language)
            row["stage"]="locate"
            localize(ev, anchors, gap, call, full, ff, duration, row["operations"], language=language)
            row.update(stage="timeline", evidence=_absolute(ev, lo))
            ts = timeline(scene, ev, anchors, duration)
            guard_quarantine(ts, row["operations"])
        except ValueError as exc:
            return dict(row, evidence=_absolute(ev, lo), message=str(exc))
        row["timeline"] = {k: None if t is None else round(lo+t, 6) for k, t in ts.items()}
        row["stage"] = "trim"
        pilot.cutmedia(ff, full, ts["join"], ts["cut"], pre)
        row.update(stage="observe", prefix_mp4=pre.relative_to(root).as_posix())
        if through_cut_only:
            return dict(row, stage="trim", status="review", diagnostic_only=True,
                        message="本次只复测到前缀裁剪。跨窗误标已隔离，尚未核验观察和交互。")
        observers, output_format = ((OBSERVE_EN, OBS_FORMAT_EN) if language == "en"
                                    else (OBSERVE, OBS_FORMAT))
        with ThreadPoolExecutor(2) as ex:
            jobs = {role: ex.submit(call, role, role, prompt + output_format, {"goal": row["goal"]}, pre)
                    for role, prompt in observers.items()}
            visible = {k: f.result() for k, f in jobs.items()}
        row["visible_history"] = visible
        if visible["audio"].get("mode") == "speech_only":
            row["limitation"] = "独立音频岗仅转写人声，环境声没有独立核验。"
        row["observer_time_origin"] = row["timeline"]["join"]
        for role, obj in visible.items():
            if any(not isinstance(obj.get(k), list) for k in ("facts", "ongoing_actions", "unknown_facts")):
                raise TrialFailure(role, "独立观察缺少规定的列表。")
            for fact in obj["facts"]:
                if not (isinstance(fact, dict) and pilot.nonempty(fact.get("fact"))
                        and type(fact.get("time")) in (int, float)
                        and 0 <= fact["time"] < ts["cut"] - ts["join"]):
                    return dict(row, status="review", message=role + " 观察缺少事实或时间超出前缀。")
        row["stage"] = "interaction"
        truth = [{k: e[k] for k in ("id", "start", "end", "evidence_ready", "modality", "fact")}
                 for e in ev if e["id"] in anchors["truth"]]
        out = interact(call, gap["goal"], visible, gap["slot"], gap["method"], truth,
                       row["event_group_id"], repair=True, language=language)
        flags = []
        if not ledger.audio_confirmed.get(scene):
            flags.append("full_clip_audio_usage_unconfirmed")
        if raw.get("source_disagreements"):
            flags.append("source_disagreement")
        if gap.get("risks"):
            flags.append("constructor_risks")
        if not any(e["modality"] == "video" for e in ev) or not any(e["modality"] != "video" for e in ev):
            flags.append("missing_audio_or_video_evidence")
        if any(op.get("step") == "quarantine_clipped_exact" for op in row["operations"]):
            flags.append("quarantined_evidence")
        return finalize(row, out, flags)
    except TrialFailure as exc:
        return dict(row, status="error", stage=exc.step, message=str(exc))
    except Exception as exc:
        return dict(row, status="error", message="该阶段出现技术错误（"+type(exc).__name__+"）。")

def finalize(row, out, upstream):
    """Keep upstream objections even when later interaction checks are satisfied."""
    row.update(out)
    row["dialog_version"] = 3
    row["upstream_flags"] = list(upstream)
    flags = out["checks"]["flags"]
    flags.extend(upstream)
    if flags and row["status"] in ("pending", "control"):
        row["status"] = "review"
    if not flags:
        row["stage"] = "complete"
    else:
        row["message"] = " · ".join(flags)
    return row


def run_scene(scene, group, root, ff, ledger):
    """Attempt candidates in rank order. Keep every decision; stop at the first accepted ASK."""
    mining, history = [], []
    initial = dict(scene=scene, stage="mine", status="rejected", human_status="pending",
                   message="本组没有召回符合预筛条件的候选。")
    best = None
    stop = None
    rank = {"pending": 4, "control": 3, "review": 2, "rejected": 1, "error": 0}
    call = partial(ledger.request, scene)
    try:
        for key, pick, index in iter_picks(scene, group, call, mining, language=ledger.language):
            if not ledger.available():
                stop = "预算已用完或网关暂停。"
                break
            n = len(history)+1
            start = ledger.counts.get(scene, 0)
            item = _candidate(scene, key, group[key], pick, index, root, ff, ledger, n)
            ledger.active.pop(scene, None)
            item["attempt_number"] = n
            item["attempt_calls"] = ledger.counts.get(scene, 0) - start
            pilot.save(root / f"{scene}-{n:02d}-candidate.json", item)
            history.append(item)
            if best is None or rank[item["status"]] > rank[best["status"]]:
                best = item
            if item["status"] == "pending":
                break
            if item["status"] == "error" or not ledger.available():
                stop = item.get("message") if item["status"] == "error" else "预算已用完或网关暂停。"
                break
    except TrialFailure as exc:
        stop = str(exc)
        initial.update(status="error", stage=exc.step, message=stop)
    out = dict(best or initial)
    out.update(mining=mining, attempts=history, scene_calls=ledger.counts.get(scene, 0),
               format_retries=ledger.format_retries.get(scene, []))
    if stop:
        out["stopped"] = stop
    return out
