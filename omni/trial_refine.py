"""Server-only continuation from a completed isolated pilot. No inference by default."""
import argparse
import copy
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

from . import pilot, settings, trial
from .trial_api import Ledger, TrialFailure, endpoints
from .trial_audit import ledger as read_ledger, read
from .trial_config import CAP, parse
from .trial_dialog import interact
from .trial_flow import finalize, from_evidence
from .trial_evidence import normalize

UPSTREAM = {"source_disagreement", "constructor_risks", "full_clip_audio_usage_unconfirmed",
            "missing_audio_or_video_evidence", "quarantined_evidence"}
FROZEN = ("scene", "event_group_id", "window", "video", "dataset", "start", "end", "source_events",
          "operations", "media", "prefix_mp4", "observer_time_origin", "visible_history", "goal",
          "anchors", "gap", "timeline", "evidence", "limitation")


def private_truth(row):
    ids = row["anchors"]["truth"]
    facts = []
    for ev in row["evidence"]:
        if ev["id"] not in ids:
            continue
        fact = {k:ev[k] for k in ("id", "modality", "fact")}
        for k in ("start", "end", "evidence_ready"):
            fact[k] = round(ev[k]-row["start"], 6)
        facts.append(fact)
    if not facts or len(ids)!=len({e["id"] for e in facts}) or set(ids)!={e["id"] for e in facts}:
        raise ValueError("Invalid truth anchors")
    return facts


def refine_dialog(old, request, *, language='zh'):
    # No earlier questions, targets, feedback, votes or objections in new model contexts.
    row = {k:copy.deepcopy(old[k]) for k in FROZEN if k in old}
    row.update(human_status="pending", stage="interaction", status="error")
    upstream = [k for k in old["checks"]["flags"] if k in UPSTREAM]
    if old.get("upstream_flags") is not None and set(old["upstream_flags"])!=set(upstream):
        raise ValueError("Unrecognized upstream flags")
    row["upstream_flags"] = upstream
    def frozen(role, step, prompt, inputs):
        if step == "perception":
            if role!="critic" or inputs!={"goal":old["goal"], "visible":old["visible_history"]}:
                raise ValueError("Frozen input mismatch")
            return copy.deepcopy(old["checks"]["perception"])
        return request(role, step, prompt, inputs)
    try:
        out = interact(frozen, row["goal"], row["visible_history"],row["gap"]["slot"],row["gap"]["method"],
                       private_truth(row), row["event_group_id"],repair=True,language=language)
    except TrialFailure as exc:
        return dict(row, stage=exc.step,message=str(exc))
    if out["p"] != old["p"]:
        raise ValueError("Frozen perception changed")
    return finalize(row, out, upstream)


def copy_media(source, target, row):
    for field in ("media", "prefix_mp4"):
        if not row.get(field):
            continue
        src = (source/row[field]).resolve(strict=True)
        dst = (target/row[field]).resolve()
        if (src.parent != source.resolve()/"media" or dst.parent!=target.resolve()/"media"
                or src.suffix!=".mp4" or dst.exists()):
            raise ValueError("Invalid cached media")
        shutil.copyfile(src,dst)
        if pilot.digest(src)!=pilot.digest(dst):
            raise ValueError("Copied media changed")


def recoverable(parent,doc):
    """Yield only strict normalization failures explained by clipped exact matches."""
    records={}
    for q, result, inp in read_ledger(parent):
        if (q["step"] in {"extract","extract_format"} and result.get("status")==200
                and result.get("parsed") and q["model"]==doc["models"]["extractor"]):
            records[q["event_group_id"]]=(q,result["parsed"],inp)
    for group in doc["items"]:
        for old in group["attempts"]:
            if old["stage"]!="extract" or old["status"]!="rejected":
                continue
            if old["event_group_id"] not in records:
                continue
            q,raw,inp=records[old["event_group_id"]]
            if q["scene"]!=old["scene"] or abs(old["end"]-old["start"]-inp["duration"])>1e-5:
                raise ValueError("Cached window mismatch")
            ops=[]
            try:
                normalize(raw,inp["events"],inp["duration"],quarantine=ops)
            except ValueError:
                continue
            if ops:
                yield old, (q["media_sha256"],raw,inp)


def run_one(old, new, budget, ff, cached=None):
    sc = old["scene"]
    budget.active[sc] = old["event_group_id"]
    if cached is None:
        row = refine_dialog(old, partial(budget.request, sc), language=budget.language)
    else:
        digest,raw,inp=cached
        if pilot.digest(new/old["media"])!=digest:
            raise ValueError("Frozen full clip hash mismatch")
        row={k:old[k] for k in ("scene","event_group_id","window","video","dataset",
                                "start","end","media","source_events")}
        row.update(operations=[],human_status="pending",stage="extract",status="rejected")
        row=from_evidence(row,raw,inp["events"],inp["duration"],new,ff,budget,through_cut_only=True)
    used = budget.counts.get(sc,0)
    row.update(attempt_calls=used,attempt_number=1)
    pilot.save(new/(sc+"-01-candidate.json"),row)
    return dict(row,attempts=[row],scene_calls=used,mining=[],
                format_retries=budget.format_retries.get(sc,[]))


def launch(parent,target,remaining,limit,*,boundaries=False,support_only=False):
    doc=read(parent/"annotations.json")
    spec=parse((parent/"models.ini").read_text(encoding="utf-8"))
    if doc.get("human_review") is not False or spec.models != doc["models"]:
        raise ValueError("Unverified input")
    old=(list(recoverable(parent,doc)) if boundaries else
         [(row,None) for group in doc["items"] for row in group["attempts"]
          if "perception" in row.get("checks",{}) and "p" in row])
    scenes=tuple(row["scene"] for row,_ in old)
    if not old or len(scenes)!=len(set(scenes)) or not set(scenes)<=set(spec.scenes):
        raise ValueError("Expected one cached candidate per eligible scene")
    spec=replace(spec, scenes=scenes,max_calls=min(remaining,limit,spec.max_calls))
    cfg=settings.load_config(Path("config.local.json"))
    ff=settings.find_ffmpeg(cfg["paths"]["ffmpeg"])
    dest=endpoints(spec,cfg)
    target.mkdir()
    if support_only:
        from .trial_support import audit_support
        (target/"models.ini").write_text(spec.serialize(),encoding="utf-8")
        pilot.save(target/"provenance.json", dict(parent=parent.name, scope="support_check_only"))
        budget=Ledger(target,spec,remaining,partial(trial.invoke,spec,cfg,dest,ff))
        return audit_support([row for row,_ in old],target,budget,CAP-remaining,spec.workers)
    (target/"media").mkdir()
    for row,_ in old:
        copy_media(parent,target,row)
    (target/"models.ini").write_text(spec.serialize(),encoding="utf-8")
    origin=(dict(scope="clipped_boundary_only", frozen=["media","extract","events"])
            if boundaries else dict(scope="frozen_perception",
                frozen=list(FROZEN)+["p","checks.perception"],preserve_upstream_flags=True))
    pilot.save(target/"provenance.json",dict(parent=parent.name,**origin))
    budget=Ledger(target,spec,remaining,partial(trial.invoke,spec,cfg,dest,ff))
    with ThreadPoolExecutor(spec.workers) as pool:
        jobs=[pool.submit(run_one,row,target,budget,ff,cached) for row,cached in old]
        rows=[job.result() for job in jobs]
    return trial.finish(target,spec,rows,CAP-remaining,budget)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent")
    p.add_argument("--run")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--boundaries",action="store_true",
                   help="Replay clipped-exact failures only, stopping at the physical prefix.")
    mode.add_argument("--support-only",action="store_true",
                   help="Only measure the early support test on frozen variables and new tasks.")
    p.add_argument("--max-calls",type=int,default=16)
    args=p.parse_args()
    if not sys.platform.startswith("linux"):
        raise ValueError("Only run on the annotation server")
    import fcntl
    os.umask(0o077)
    root=Path("runs")
    for name in (args.parent,args.run):
        if name is not None and not re.fullmatch(r"trial-[a-zA-Z0-9_-]{1,70}",name):
            raise ValueError("Invalid trial name")
    with (root/"trial.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        remaining=CAP-trial.prior_attempts(root)
        if not args.run:
            print("Remaining",remaining)
            return 0
        if min(remaining,args.max_calls)<=0 or (root/args.run).exists():
            raise ValueError("Budget exhausted or target already exists")
        return launch(root/args.parent,root/args.run,remaining,args.max_calls,
                      boundaries=args.boundaries,support_only=args.support_only)


if __name__=="__main__":
    sys.exit(main())
