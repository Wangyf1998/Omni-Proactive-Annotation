"""Measure only whether a fact can be reported. Never issue benchmark labels."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from . import pilot
from .trial_language import DEFINITIONS, task_prompt
from .trial_api import TrialFailure
from .trial_evidence import check_support, public_table, resolve_anchors
from .trial_flow import validate_gap


def probe(row, request, fresh=False, *, language="zh"):
    ev=public_table(row["evidence"])
    for e in ev:
        for k in ("start","end"):
            e[k]=round(e[k]-row["start"],6)
    scene=row["scene"]
    phase="task"
    try:
        if fresh:
            proposal = request(
                "constructor", "gap", task_prompt(language),
                dict(scene=scene, definition=DEFINITIONS[language][scene],
                     duration=round(row["end"] - row["start"], 3), evidence=ev),
            )
            if proposal.get("insufficient"):
                return "no_task"
            try:
                validate_gap(proposal)
            except TrialFailure:
                return "invalid_task"
            phase="anchors"
            anchors=resolve_anchors(scene,ev,proposal,request,[],language=language)
        else:
            proposal,anchors=row["gap"],row["anchors"]
        phase="support"
        check_support(request,proposal,ev,anchors,language=language)
        return "supported"
    except ValueError:
        return phase+"_unverified"
    except TrialFailure:
        return "call_failed"


def audit_support(rows, target, budget, previous, workers):
    def measure(row,fresh):
        scene=row["scene"]
        budget.active[scene]=row["event_group_id"]
        request=partial(budget.request,scene)
        result=probe(row,request,fresh,language=budget.language)
        return scene,result
    result={}
    with ThreadPoolExecutor(workers) as pool:
        for mode in ("frozen_slot","new_task"):
            jobs=[pool.submit(measure,row,mode=="new_task") for row in rows]
            statuses=dict(job.result() for job in jobs)
            result[mode]=dict(statuses=statuses,counts=dict(Counter(statuses.values())))
    summary=dict(steps=result,attempts=budget.used,previous=previous,overall=previous+budget.used,
                 limit=budget.cap,scope="support_check_only",benchmark_labels_generated=0)
    pilot.save(target/"support.json",summary)
    print(pilot.dump(summary))
    return 0
