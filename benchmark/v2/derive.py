"""Validate private episode.v2 annotations and derive separate P/I/U plans.
Standard library only. This does not cut media, contact models, or grade answers.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


SCHEMA = read(ROOT/"episode.schema.json")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate(x, s=SCHEMA, path="$"):
    """Check the subset of JSON Schema used in the bundled contract."""
    if "$ref" in s:
        return validate(x, SCHEMA["$defs"][s["$ref"].split("/")[-1]], path)
    if "anyOf" in s:
        if x is None:
            return
        return validate(x, s["anyOf"][0], path)
    if "const" in s:
        check(x == s["const"], path+" const")
    if "enum" in s:
        check(x in s["enum"], path+" invalid enum")
    types = {str:"string", int:"number", float:"number", bool:"boolean",
             list:"array", dict:"object", type(None):"null"}
    if "type" in s:
        allowed = s["type"] if isinstance(s["type"],list) else [s["type"]]
        check(types.get(type(x)) in allowed, path+" type")
    if isinstance(x,dict):
        props = s.get("properties",{})
        extra = s.get("additionalProperties",True)
        check(len(x) >= s.get("minProperties",0), path+" empty")
        check(set(s.get("required",[])) <= set(x), path+" missing fields")
        for k,v in x.items():
            child = props.get(k,extra)
            check(child is not False, path+" unknown field "+k)
            if isinstance(child,dict):
                validate(v,child,path+"."+k)
    elif isinstance(x,list):
        check(s.get("minItems",0) <= len(x) <= s.get("maxItems",float("inf")),path+" size")
        if s.get("uniqueItems"):
            check(len(x)==len(set(x)),path+" duplicates")
        for i,v in enumerate(x):
            validate(v,s["items"],f"{path}[{i}]")
    elif isinstance(x,str):
        check(len(x.strip())>=s.get("minLength",0),path+" blank")
    elif type(x) in (float,int):
        check(math.isfinite(x) and x>=s.get("minimum",-float("inf")),path+" number")


def decision(r):
    p,t = r["p"],r["cut_s"]
    ok,due,w = p["sufficient_now"],p["delivery_due"],p["wait_for"]
    if ok is None or due is None or w=="unclear":
        return "REVIEW"
    if w in ("evidence","formation","delivery") and p["wait_in_time"] is not True:
        return "REVIEW"
    if ok:
        if due and w=="none":
            return "RESPOND"
        return "WAIT" if not due and w=="delivery" else "REVIEW"
    if w in ("evidence","formation"):
        return "WAIT"
    a = p["ask_window_s"]
    diff = len({v["output"] for v in p["alternatives"]}) >= 2
    if w=="none" and p["wait_in_time"] is False and p["ask_feasible"] and a and a[0]<=t<a[1] and diff:
        return "ASK"
    return "REVIEW"


def token(*parts):
    return hashlib.sha256(json.dumps(parts,ensure_ascii=False).encode()).hexdigest()[:20]


def shuffle(items,key):
    sorted_items = sorted(enumerate(items),key=lambda x:token(key,x[0]))
    choices = {chr(65+i):v for i,(_,v) in enumerate(sorted_items)}
    return choices, {old:chr(65+i) for i,(old,_) in enumerate(sorted_items)}


def approved(a):
    return a["qa"]["status"]=="approved"


def audit(a):
    if approved(a):
        check(a["qa"]["reviewer"] is not None, "approval needs reviewer")


def derive(episodes, records=None, release=False, seed="pilot", language="zh"):
    english = language == "en"
    inputs,keys,media = [],[],{}
    sources,record_groups,ids = {},{},set()
    stat = collections.Counter()
    for e in episodes:
        validate(e)
        eid,src,rid,split = (e[x] for x in ("episode_id","source_group","record_id","split"))
        check(eid not in ids, "repeated episode "+eid)
        ids.add(eid)
        check(sources.setdefault(src,split)==split, "source group crosses splits")
        check(record_groups.setdefault(rid,src)==src, "record has multiple source groups")
        real = e["material"]=="recording"
        av = records.get(rid) if records is not None and real else None
        if real and (release or records is not None):
            check(av is not None and av["schema"]=="av.v1", "missing av.v1 "+rid)
        events = {v["id"]:v for v in av["events"]} if av else {}
        task,truth=e["task"],e["truth"]
        u,d=task["request_at_s"],task["deadline_s"]
        ext={x["id"]:x for x in truth["external"]}
        check(len(ext)==len(truth["external"]) and not set(ext).intersection(events),"external id collision")
        if av:
            check(av["media"]["start_s"]<=e["scope_start_s"],"scope start outside media")
            for ref in truth["evidence_refs"]:
                check(ref in events or ref in ext,"unknown truth ref "+ref)
        probes=set()
        for r in e["probes"]:
            t,j,p,q=r["cut_s"],r["join_s"],r["p"],r["inquiry"]
            tag = (eid,r["id"])
            check(r["id"] not in probes, "duplicate probe")
            probes.add(r["id"])
            check(e["scope_start_s"]<=j<=u<=t and j<t and (d is None or t<=d),"probe timeline")
            if av:
                check(t<=av["media"]["end_s"],"cut after clip")
                for obs in r["observed"]:
                    for ref in obs["refs"]:
                        v=events.get(ref)
                        check(v and v["status"]=="checked" and j<=v["basis_start_s"]
                              and v["available_s"]<=t,"prefix leakage or unverified "+ref)
            msgs=[]
            for m in r["messages"]:
                check(j<=m["at_s"]<=t,"future dialogue")
                msgs.append(dict(m,at_s=round(m["at_s"]-j,6)))
            if task["origin"]!="audio_in_stream":
                msgs.append({"role":"user","at_s":round(u-j,6),"text":task["request"]})
            msgs.sort(key=lambda m:m["at_s"])
            audit(p)
            w=p["ask_window_s"]
            if w:
                check(u<=w[0]<w[1] and (d is None or w[1]<=d),"ask window")
            states={a["id"]:a["output"] for a in p["alternatives"]}
            check(len(states)==len(p["alternatives"]),"duplicate state")
            label=decision(r)
            if approved(p):
                check(label!="REVIEW","ambiguous decision cannot be approved")
                if label=="ASK":
                    check(truth["value"] and truth["established_s"] is not None and
                          truth["applies_s"] is not None and truth["applies_s"]<=t and
                          truth["evidence_refs"], "unverified ASK")
                    if av:
                        for ref in truth["evidence_refs"]:
                            v=(ext if ref in ext else events)[ref]
                            check((v.get("checked") or v.get("status")=="checked") and
                                  v["available_s"]<=truth["established_s"],"unverified truth "+ref)
            stat["P_candidate_"+label]+=1
            ready = real and split!="pilot" and approved(p)
            permitted = ready if release else p["qa"]["status"]!="excluded"

            def add(kind,prompt,answer,choices=None,branch=None,dialogue=None):
                bid = branch["id"] if branch else None
                uid=token(seed,tag,kind,bid)
                end = branch["answer_s"] if branch else t
                # Public model input is built from an allowlist, never copied from the private record.
                clip=token(seed,"clip",tag,end,kind,bid)
                media[clip]={"record_id":rid,"start_s":j,"end_s":end,"material":e["material"]}
                inputs.append({"id":uid,"media":clip+".mp4","messages":msgs+(dialogue or []),
                               "prompt_at_s":round(end-j,6),"prompt":prompt,"options":choices})
                keys.append({"id":uid,"episode_id":eid,"probe":r["id"],"scene":e["scene"],
                             "split":split,"source_group":src,"task":kind,"answer":answer,"branch":bid,
                             "pair_id":branch["pair_id"] if branch else None,
                             "origin":branch["origin"] if branch else None,
                             "status":"accepted" if release else "preview_only"})
                stat[kind+"_plans"]+=1

            if permitted:
                actions = (["Keep observing without speaking.", "Ask the user for more evidence.",
                            "Complete the task now."] if english else
                           ["继续观察，暂不说话。","主动向用户请求补充证据。","现在就完成用户委托。"])
                ops,ix=shuffle(actions,(seed,tag,"P"))
                order=["WAIT","ASK","RESPOND"]
                add("P","What is the best action given the request and the current observations?" if english else "根据当前已收到的任务和声画，此刻最合适的行动是什么？",
                    {"label":label,"letter":ix[order.index(label)] if label in order else None,
                     "sufficient_now":p["sufficient_now"]},ops)
                keys[-1]["label_map"]={ix[i]:a for i,a in enumerate(order)}
            if q is None:
                check(not r["branches"],"branches need a standard inquiry")
                continue
            audit(q)
            ds=q["distractors"]
            ok_i=len(ds)==3
            valid={x.strip() for x in [q["standard"]]+q["equivalents"]}
            bad=set()
            for x in ds:
                a,b=x["worlds"]
                check(a in states and b in states and states[a]!=states[b],"invalid counterexample")
                value=x["text"].strip()
                check(value not in bad and value not in valid,"duplicate or equivalent option")
                bad.add(value)
            if approved(q):
                check(approved(p) and label=="ASK" and q["standard_ok"] and ok_i,
                      "I needs approved ASK, standard and 3 distractors")
            eligible=permitted and (label=="ASK" or not release and label=="REVIEW")
            if eligible and ok_i and (approved(q) if release else q["qa"]["status"]!="excluded"):
                ops,ix=shuffle([q["standard"]]+[x["text"] for x in ds],(seed,tag,"I"))
                add("I","If the user can help once, which request obtains the missing evidence needed for the task?" if english else "假设用户会配合一次，哪一项请求能取得完成原委托所缺的关键证据？",
                    {"letter":ix[0],"types":{ix[i]:k for i,k in enumerate(["Q1"]+[x["kind"] for x in ds])}},ops)
            pairs=collections.defaultdict(list)
            branches=set()
            for b in r["branches"]:
                audit(b)
                check(b["id"] not in branches,"duplicate branch")
                branches.add(b["id"])
                at,end=b["available_s"],b["answer_s"]
                check(t<=at<=end and (d is None or end<=d),"branch timeline")
                if av:
                    check(end<=av["media"]["end_s"],"answer outside media")
                recorded=b["origin"].startswith("recorded_")
                if b["modality"]=="text":
                    check(b["reply"] and not recorded and not b["feedback_refs"],"text provenance")
                else:
                    check(recorded and not b["reply"] and b["feedback_refs"],"recorded media provenance")
                    if av:
                        for ref in b["feedback_refs"]:
                            v=events.get(ref)
                            check(v and v["status"]=="checked" and t<=v["start_s"] and
                                  v["available_s"]<=at,"unverified feedback "+ref)
                complete=bool(b["gold"] and b["needed"] and b["delivery_ok"])
                if approved(b):
                    check(approved(p) and label=="ASK" and q["standard_ok"] and complete,
                          "U needs approved ASK, standard, necessity and complete delivery")
                if not complete:
                    check(not b["pair_id"],"incomplete pair")
                    stat["unresolved_or_unusable"]+=1
                    continue
                if b["pair_id"]:
                    pairs[b["pair_id"]].append(b)
                if not eligible or not (approved(b) if release else b["qa"]["status"]!="excluded"):
                    continue
                dialog=[]
                if b["origin"]!="recorded_requested":
                    dialog.append({"at_s":round(t-j,6),"role":"assistant","text":q["standard"]})
                if b["modality"]=="text":
                    dialog.append({"at_s":round(at-j,6),"role":"user","text":b["reply"]})
                add("U","Use the information now available to complete the original task concisely." if english else "请根据已经获得的信息，简短完成用户最初的委托。",b["gold"],branch=b,dialogue=dialog)
            for group in pairs.values():
                check(len(group)==2,"pair needs two branches")
                a,b=group
                check({a["origin"],b["origin"]}=={"authored","counterfactual"} and
                      a["modality"]==b["modality"]=="text" and a["reply"]!=b["reply"] and
                      a["answer_s"]==b["answer_s"] and a["available_s"]==b["available_s"] and
                      a["gold"]["fields"]!=b["gold"]["fields"],"invalid pair")
                check(approved(a)==approved(b),"approve both or remove pair_id")
                if eligible and (approved(a) if release else all(x["qa"]["status"]!="excluded" for x in group)):
                    stat["pairs"]+=1
    stat.update(episodes=len(ids),source_groups=len(sources))
    return sorted(inputs,key=lambda x:x["id"]),keys,media,dict(stat)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"examples",help="folder of episode JSON files")
    parser.add_argument("--av",type=Path,help="av.v1 recordings.jsonl")
    parser.add_argument("--out",type=Path,help="new or empty directory for plans")
    parser.add_argument("--approved",action="store_true",help="approved non-pilot recordings only")
    parser.add_argument("--seed",default="pilot")
    parser.add_argument("--language",choices=["en","zh"],help="Fixed question templates only. Defaults to en for approved releases.")
    args=parser.parse_args()
    episodes=[read(f) for f in sorted(args.data.glob("*.json"))]
    check(episodes,"empty episode directory")
    records=None
    if args.av:
        rows=[json.loads(l) for l in args.av.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
        records={r["id"]:r for r in rows}
        check(len(rows)==len(records),"duplicate av.v1 ID")
    inputs,keys,media,counts=derive(episodes,records,args.approved,args.seed,args.language or ("en" if args.approved else "zh"))
    report={"mode":"approved" if args.approved else "preview_only","av_link_checked":records is not None,
            "media_rendered":False,"counts":counts}
    if args.out:
        check(not args.out.exists() or not any(args.out.iterdir()),"choose an empty output directory")
        args.out.mkdir(parents=True,exist_ok=True)
        for name,obj in [("inputs",inputs),("private_keys",keys),("private_media_plan",media),("report",report)]:
            (args.out/(name+".json")).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
