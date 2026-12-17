"""The two agents can refer to facts, but can never select files or edit cut times."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Clip(Record):
    file: Text
    range_s: list[Seconds] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def ordered(self):
        if self.range_s[0] >= self.range_s[1]:
            raise ValueError("empty clip")
        return self

    def covers(self, times):
        lo, hi = self.range_s
        return lo <= times[0] < hi and times[-1] <= hi


class Candidate(Record):
    id: Text
    dataset: Text
    video_id: Text
    scene: Literal["S1", "S2", "S3", "S4"]
    mode: Literal["continuous", "report", "test", "replay", "recheck"]
    files: dict[Literal["context", "prefix", "supplement", "full"], Clip]
    events: list[dict] = Field(default_factory=list)
    focus: str = ""
    task_constraint: str = ""
    review: bool = False
    query_s: Seconds | None = None

    @property
    def observations(self):
        ctx, extra = self.files["context"], self.files["supplement"]
        return [ctx] if ctx.covers(extra.range_s) else [extra, ctx]

    @model_validator(mode="after")
    def check(self):
        if not {"context", "prefix", "supplement"} <= self.files.keys():
            raise ValueError("missing clip")
        ctx, prefix, extra = (self.files[k] for k in ("context", "prefix", "supplement"))
        if not ctx.covers(prefix.range_s):
            raise ValueError("prefix outside context")
        if self.query_s is not None and not prefix.range_s[0] < self.query_s <= prefix.range_s[1]:
            raise ValueError("query_s must be a request completion time in the prefix")
        early = self.mode in ("continuous", "replay")
        first, last = (extra, prefix) if early else (prefix, extra)
        if first.range_s[1] > last.range_s[0]:
            raise ValueError("prefix and supplement overlap or are in the wrong order")
        full = self.files.get("full")
        if self.mode == "continuous":
            if not (
                full
                and ctx.covers(full.range_s)
                and full.covers(extra.range_s)
                and full.covers(prefix.range_s)
                and full.range_s[1] == prefix.range_s[1]
            ):
                raise ValueError("full must restore the history and end at the prefix cut")
        elif full:
            raise ValueError("full only applies to continuous mode")
        index = [e.get("id") for e in self.events]
        if any(type(k) not in (int, str) for k in index) or len(set(index)) != len(index):
            raise ValueError("missing or duplicate event id")
        return self

    def evidence_input(self):
        fields = ("id", "start_s", "end_s", "verb", "obj", "speaker", "words", "source_comment")
        return {
            "video_id": self.video_id,
            "clips": [
                {"clip": i, "source_start_s": c.range_s[0], "source_end_s": c.range_s[1]}
                for i, c in enumerate(self.observations, 1)
            ],
            "boundaries_s": sorted({x for c in self.files.values() for x in c.range_s}),
            "events": [{k: e[k] for k in fields if k in e} for e in self.events],
            "focus": self.focus,
        }

    def interaction_input(self, evidence):
        return {
            "scene": self.scene,
            "mode": self.mode,
            "task_constraint": self.task_constraint,
            "query_s": self.query_s,
            "material_s": {k: v.range_s for k, v in self.files.items() if k != "context"},
            **evidence,
        }


class Fact(Record):
    id: Text
    time_s: list[Seconds] = Field(min_length=1, max_length=2)
    modality: Text
    observation: Text
    source_ids: list[int | str]
    ready_s: Seconds | None = None


def ready(fact):
    return fact["time_s"][-1] if fact.get("ready_s") is None else fact["ready_s"]


class Evidence(Record):
    facts: list[Fact] = Field(min_length=1)
    limits: list[Text]

    def check(self, case):
        if len({f.id for f in self.facts}) != len(self.facts):
            raise ValueError("duplicate fact id")
        events = {e["id"] for e in case.events}
        for f in self.facts:
            if not set(f.source_ids) <= events:
                raise ValueError("unknown source event")
            if len(f.time_s) == 2 and f.time_s[0] >= f.time_s[1]:
                raise ValueError("invalid evidence interval")
            if f.ready_s is not None and not f.time_s[0] <= f.ready_s <= f.time_s[-1]:
                raise ValueError("ready_s outside fact interval")
            if not any(c.covers(f.time_s) for c in case.observations):
                raise ValueError("evidence outside the supplied media")


class Feedback(Record):
    format: Literal["text", "video"]
    payload: Text
    provenance: Text
    support_ids: list[Text] = Field(min_length=1)


class Interaction(Record):
    status: Literal["ok", "review"]
    goal: Text
    slot: Text
    direct_answer: Text
    support_ids: list[Text]
    visible_ids: list[Text]
    query_anchor_ids: list[Text] = Field(min_length=1)
    held_out_ids: list[Text] = Field(min_length=1)
    offline_ids: list[Text]
    possibilities: list[Text] = Field(min_length=2, max_length=2)
    ask: Text
    feedback: Feedback
    final_answer: Text

    def check(self, case, evidence):
        facts = {f["id"]: f["time_s"] for f in evidence["facts"]}
        ids = self.visible_ids + self.held_out_ids + self.offline_ids
        if len(ids) != len(facts) or set(ids) != facts.keys():
            raise ValueError("evidence partition must be exhaustive and disjoint")
        if not set(self.query_anchor_ids) <= set(self.visible_ids):
            raise ValueError("the request may only be anchored to prefix evidence")
        times = {f["id"]: ready(f) for f in evidence["facts"]}
        query = (
            case.query_s
            if case.query_s is not None
            else max(times[k] for k in self.query_anchor_ids)
        )
        if any(times[k] > query for k in self.visible_ids):
            raise ValueError("first-turn evidence is not available at the request")
        for group, name in ((self.visible_ids, "prefix"), (self.held_out_ids, "supplement")):
            if any(not case.files[name].covers(facts[k]) for k in group):
                raise ValueError("evidence outside " + name)
        if self.possibilities[0] == self.possibilities[1]:
            raise ValueError("identical alternatives")
        fb, needed = self.feedback, set(self.held_out_ids)
        control = set(self.visible_ids) | needed
        sources = needed.copy()
        if case.mode == "continuous":
            full = case.files["full"]
            control = {k for k, t in facts.items() if full.covers(t)}
            sources |= {
                k
                for k in self.offline_ids
                if k in control and facts[k][-1] <= case.files["prefix"].range_s[0]
            }
            if fb.format != "text" or fb.provenance != "authored_from_evidence":
                raise ValueError("expected a grounded text response")
        else:
            allowed = {
                "report": {"recorded_requested", "recorded_spontaneous"},
                "test": {"recorded_test_repurposed"},
                "recheck": {"recorded_recheck"},
                "replay": {"recorded_history_replayed"},
            }
            if (fb.format, fb.payload) != ("video", "supplement") or fb.provenance not in allowed[
                case.mode
            ]:
                raise ValueError("only the recorded supplement may be used as feedback")
        if not needed <= set(self.support_ids) <= control:
            raise ValueError("direct answer lacks required evidence")
        if not needed <= set(fb.support_ids) <= sources:
            raise ValueError("feedback lacks required evidence")


class Insufficient(Record):
    status: Literal["insufficient"]
    reason: Text


def validate(stage, data, case, evidence=None):
    if data.get("status") == "insufficient":
        return Insufficient.model_validate(data).model_dump()
    if stage == "evidence":
        obj = Evidence.model_validate(data)
        obj.check(case)
    else:
        obj = Interaction.model_validate(data)
        obj.check(case, evidence)
    return obj.model_dump()
