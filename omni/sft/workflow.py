"""The graph is acyclic. At most one model request per agent and candidate."""

import hashlib
import json
from pathlib import Path
from threading import Lock
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import ValidationError

from .export import scripts
from .gateway import STAGES
from .language import check_candidate, check_result, english
from .schema import Candidate, validate
from .windows import instances


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def fingerprint(data):
    return hashlib.sha256(encode(data).encode("utf-8")).hexdigest()


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temp.write_text(content, encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class State(TypedDict, total=False):
    case: Candidate
    supplied: dict
    hashes: dict
    evidence: dict
    interaction: dict
    trace: dict
    rows: list
    windows: list
    status: str


def describe(exc):
    if isinstance(exc, ValidationError):
        err = exc.errors(include_input=False, include_url=False)[0]
        return ".".join(map(str, err["loc"])) + " " + err["msg"]
    if isinstance(exc, (ValueError, RuntimeError)):
        return str(exc)
    return type(exc).__name__


class Workflow:
    def __init__(self, media, out, gateway=None, prompts=None, seed=42, language="en"):
        self.media, self.out, self.gateway = media, out, gateway
        self.seed = seed
        self.language = language
        directory = prompts or Path(__file__).with_name("prompts") / language
        self.prompts = {k: (directory / (k + ".txt")).read_text("utf-8-sig") for k in STAGES}
        if language == "en":
            for prompt in self.prompts.values():
                english([prompt], "prompt")
        self.locks = [Lock() for _ in range(64)]
        graph = StateGraph(State)
        graph.add_node("verify_media", lambda s: {"hashes": media.verify(s["case"])})
        graph.add_node("extract", lambda s: self.agent("evidence", s))
        graph.add_node("compose", lambda s: self.agent("interaction", s))
        if hasattr(media, "isolate"):
            graph.add_node("isolate", media.isolate)
            graph.add_edge("isolate", "align")
        graph.add_node("align", self.align)
        graph.add_node("sample", self.sample)
        graph.add_edge(START, "verify_media")
        graph.add_edge("verify_media", "extract")
        graph.add_conditional_edges("extract", self.route, {"next": "compose", "stop": END})
        graph.add_conditional_edges(
            "compose",
            self.route,
            {"next": "isolate" if hasattr(media, "isolate") else "align", "stop": END},
        )
        graph.add_edge("align", "sample")
        graph.add_edge("sample", END)
        self.graph = graph.compile()

    @staticmethod
    def route(state):
        return "stop" if state.get("status") == "insufficient" else "next"

    @staticmethod
    def align(state):
        case, result = state["case"], state["interaction"]
        status = "review" if case.review or result["status"] == "review" else "ok"
        return {"rows": scripts(case, result, state["evidence"]), "status": status}

    def sample(self, state):
        return {
            "windows": instances(state["rows"], state["interaction"], state["evidence"], self.seed)
        }

    def agent(self, stage, state):
        case, evidence = state["case"], state.get("evidence")
        try:
            if stage in state["supplied"]:
                data = validate(stage, state["supplied"][stage], case, evidence)
                if self.language == "en":
                    check_result(stage, data)
                info = {"origin": "replay" if self.gateway is None else "provided"}
            else:
                if self.gateway is None:
                    raise ValueError("replay missing an agent result")
                data, info = self.cached_request(stage, case, state["hashes"], evidence)
        except (ValueError, RuntimeError, OSError) as exc:
            raise RuntimeError(f"{stage} / {describe(exc)}") from None
        update = {stage: data, "trace": {**state.get("trace", {}), stage: info}}
        if data.get("status") == "insufficient":
            update["status"] = "insufficient"
        return update

    def cached_request(self, stage, case, hashes, evidence):
        if stage == "evidence":
            payload = case.evidence_input()
            media = case.observations
        else:
            payload = case.interaction_input(evidence)
            media = []
        prompt = self.prompts[stage]
        route = self.gateway.routes[stage]
        sha = {c.file: hashes[name] for name, c in case.files.items() if name in hashes}
        key = fingerprint(
            [
                "sft-v2",
                self.language,
                stage,
                route.identity(),
                prompt,
                payload,
                [sha[c.file] for c in media],
            ]
        )
        path = self.out / "cache" / stage / (key + ".json")
        info = {"model": route.model, "key": key, "prompt_sha256": fingerprint(prompt)}
        with self.locks[int(key[:4], 16) % len(self.locks)]:
            if path.exists():
                value = json.loads(path.read_text("utf-8"))
                result = validate(stage, value, case, evidence)
                if self.language == "en":
                    check_result(stage, result)
                return result, {**info, "origin": "cache"}
            raw = self.gateway.generate(
                stage, prompt, encode(payload), [self.media.path(c) for c in media]
            )
            result = validate(stage, raw, case, evidence)
            if self.language == "en":
                check_result(stage, result)
            write_atomic(path, encode(result))
            return result, {**info, "origin": "generated"}

    def run(self, item):
        # Suppress ambient tracing even in shells configured for an unrelated LangSmith project.
        with tracing_context(enabled=False):
            case, supplied = item
            try:
                if self.language == "en":
                    check_candidate(case)
                state = self.graph.invoke({"case": case, "supplied": supplied})
            except Exception as exc:
                return {"id": case.id, "status": "error", "reason": describe(exc)}, [], []
            audit = {
                k: state[k]
                for k in ("hashes", "evidence", "interaction", "trace", "status")
                if k in state
            }
            record = {
                "id": case.id,
                "language": self.language,
                "candidate": state["case"].model_dump(),
                **audit,
            }
            for sample in state.get("rows", []) + state.get("windows", []):
                sample["language"] = self.language
            if state.get("rows"):
                record["timing"] = {row["id"]: row["timing"] for row in state["rows"]}
            return record, state.get("rows", []), state.get("windows", [])
