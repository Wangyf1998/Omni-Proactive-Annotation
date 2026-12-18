"""Separate source observations, the constructed claim and the two blind calls."""

import json
import unicodedata
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from ..sft.schema import Record, Seconds, Text


class Clue(Record):
    modality: Literal["speech", "vision", "sound", "audio_visual"]
    observation: Text
    value: Text
    start_s: Seconds
    ready_s: Seconds


class Ground(Record):
    target: Text
    unit: Text
    reference_state: Text
    context: Text
    clue: Clue
    fallibility: Text
    verification: Clue
    independence: Text
    same_state: bool
    no_intervening_fix: bool


class Construct(Record):
    claim: Text
    value: Text
    request: Text
    deliverable: Text
    trigger: Text
    reason: Text


class World(Record):
    value: Text
    source: Literal["speech", "vision", "sound", "audio_visual", "user_text"]
    at_s: Seconds | None
    observed: Text
    explanation: Text
    output: Text


class Wrong(Record):
    text: Text
    kind: Literal["Q2", "Q3", "Q4", "Q5"]
    same_reply: Text
    why: Text


class Observe(Record):
    first: World
    second: World
    incompatible: bool
    same_reference: bool
    sufficient_now: bool
    timely_check_underway: bool
    wait_basis: Text
    rationale: Text
    question: Text
    equivalent: Text
    minimum: Text
    pass_test: Text
    distractors: Annotated[list[Wrong], Field(min_length=3, max_length=3)]


class Resolve(Record):
    value: Text
    observation: Text
    independent: bool
    one_request_sufficient: bool
    reference: Text
    require: Annotated[list[Text], Field(min_length=1)]
    reject: Annotated[list[Text], Field(min_length=1)]


class Skip(Record):
    reason: Text


class Review(ValueError):
    """Keep an explanation in private review, never convert uncertainty into a label."""


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip(" .。")


def require(condition, reason):
    if not condition:
        raise Review(reason)


def validate_source(g, prefix_s, check_s):
    require(g.same_state and g.no_intervening_fix, "different state or intervening repair")
    require(0 <= g.clue.start_s < g.clue.ready_s <= prefix_s, "clue outside prefix")
    v = g.verification
    require(0 <= v.start_s < v.ready_s <= check_s, "verification outside check")
    require(key(g.clue.observation) != key(v.observation), "repeated evidence")


def validate_claim(g, c):
    a, b, truth = map(key, (g.clue.value, c.value, g.verification.value))
    require(a and b and a != b, "duplicate claims")
    require(truth in (a, b), "recorded verification supports neither proposed state")
    require(key(c.claim) not in key(c.request), "claim repeated inside request")


def validate_blind(g, c, o):
    require(o.same_reference and o.incompatible, "unrelated observations or weak suspicion")
    require(not o.sufficient_now, "already answerable, consider a RESPOND control")
    require(not o.timely_check_underway, "verification in progress, consider a WAIT control")
    values = {key(o.first.value), key(o.second.value)}
    require(
        values == {key(g.clue.value), key(c.value)}, "blind observer cannot recover both claims"
    )
    require(key(o.first.output) != key(o.second.output), "same delivery under both states")
    items = [o.question, o.equivalent, *(x.text for x in o.distractors)]
    require(len(set(map(key, items))) == len(items), "repeated inquiry or distractor")


def check_locations(g, c, observer, channel, voice_start, cut):
    """Blind witness locations must match both sources, in either reporting order."""
    witnesses = {key(w.value): w for w in (observer.first, observer.second)}
    a, b = witnesses[key(g.clue.value)], witnesses[key(c.value)]
    require(
        a.source == g.clue.modality
        and a.at_s is not None
        and g.clue.start_s <= a.at_s <= g.clue.ready_s,
        "unlocated original claim",
    )
    if channel == "query":
        require(b.source == "user_text" and b.at_s is None, "claim missing from the question")
    else:
        require(
            b.source == "speech" and b.at_s is not None and voice_start <= b.at_s < cut,
            "claim not heard during the synthetic turn",
        )


def validate_result(g, r):
    require(r.independent and r.one_request_sufficient, "feedback does not settle the task")
    require(key(r.value) == key(g.verification.value), "independent answer disagrees with source")


ROLES = {"ground": Ground, "construct": Construct, "observe": Observe, "resolve": Resolve}


def job(language, stage, payload, clips, generate):
    """Only the allowlisted payload and named clips reach each fresh context."""
    book = Path(__file__).parent / "prompts" / f"{language}.json"
    prompts = json.loads(book.read_text("utf-8"))
    spec = ROLES[stage]
    prompt = "\n".join(
        (prompts["usage"], prompts[stage], json.dumps(spec.model_json_schema(), ensure_ascii=False))
    )
    answer = generate(stage, prompt, payload, clips)
    if isinstance(answer, dict) and set(answer) == {"reason"}:
        raise Review(stage + " / " + Skip.model_validate(answer).reason)
    return spec.model_validate(answer)
