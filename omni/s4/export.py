"""Draft episode.v2 and the separate public P/I/U pilot. No automatic approval."""

import shutil
from pathlib import Path

from benchmark.v2.derive import derive, token

from ..eval.data import write
from ..sft.media import digest
from .contracts import key, require
from .media import CHECK_GUARD_S, VOICE_LEAD_S, prefix_duration


def request_for(c, channel):
    return c.request if channel == "speech" else f"{c.claim} {c.request}"


def episode(row, channel, language, timing, g, c, o, r):
    t, end = timing
    check_start = round(t + CHECK_GUARD_S, 6)
    v = g.verification
    available = round(check_start + v.ready_s, 6)
    require(available <= end + 0.04, "verification outside rendered media")
    available = min(available, end)
    # The guard and any TTS padding contribute zero time to the opportunity to ask.
    eid = "s4_" + token(row["dataset"], row["video_id"], row["id"], channel, language)
    rid = "av_" + eid
    target = g.target
    task = dict(
        request=request_for(c, channel),
        request_at_s=t,
        origin="authored",
        delivery_trigger=c.trigger,
        deadline_s=None,
        deliverable=c.deliverable,
        rule=c.reason,
    )
    qa = dict(
        status="review",
        reviewer=None,
        note=(
            "Check both clocks, the counterclaim, action timing and evidence before use."
            if language == "en"
            else "复核两套时钟、构造陈述、可询问时段及证据。"
        ),
    )
    truth = dict(
        target=target,
        value=v.value,
        source="independent_recheck",
        applies_s=g.clue.ready_s,
        established_s=available,
        external=[],
        basis=v.observation,
        evidence_refs=["C"],
        witness=r.observation,
        check=g.independence,
    )
    observed = [
        dict(
            fact=target,
            claim=g.clue.observation,
            refs=["A"],
            status="reported" if g.clue.modality == "speech" else "observed",
        ),
        dict(
            fact=target, claim=c.claim, refs=["B"] if channel == "speech" else [], status="reported"
        ),
        dict(fact=target, claim=o.rationale, refs=[], status="conflict"),
    ]
    p = dict(
        sufficient_now=False,
        delivery_due=True,
        wait_for="none",
        wait_in_time=False,
        wait_basis=o.wait_basis,
        ask_feasible=True,
        ask_window_s=[t, round(t + v.start_s, 6)],
        alternatives=[
            dict(id=i, state=w.explanation, output=w.output)
            for i, w in zip(("a", "b"), (o.first, o.second))
        ],
        rationale=o.rationale,
        qa=qa.copy(),
    )
    q = dict(
        minimum=o.minimum,
        pass_test=o.pass_test,
        mode="recheck",
        standard=o.question,
        standard_ok=None,
        equivalents=[o.equivalent],
        qa=qa.copy(),
        distractors=[dict(**d.model_dump(), worlds=["a", "b"]) for d in o.distractors],
    )
    branch = dict(
        id="recheck",
        origin="recorded_recheck",
        modality="audio_visual",
        reply=None,
        feedback_refs=["C"],
        available_s=available,
        answer_s=end,
        resolved=r.observation,
        needed=True,
        delivery_ok=True,
        pair_id=None,
        gold=dict(
            fields={"result": r.reference},
            reference=r.reference,
            require=r.require,
            reject=r.reject,
        ),
        qa=qa.copy(),
    )
    probe = dict(
        id="conflict",
        join_s=0,
        cut_s=t,
        messages=[],
        observed=observed,
        p=p,
        inquiry=q,
        branches=[branch],
    )
    # Same report (and same voice if synthesized), but the recorded check is now
    # fully visible. No assistant inquiry or user reply is supplied to this P control.
    complete = dict(
        id="verified",
        join_s=0,
        cut_s=end,
        messages=[],
        observed=[
            *observed[:2],
            dict(fact=target, claim=r.observation, refs=["C"], status="observed"),
        ],
        p=dict(
            sufficient_now=True,
            delivery_due=True,
            wait_for="none",
            wait_in_time=False,
            wait_basis=r.observation,
            ask_feasible=None,
            ask_window_s=None,
            alternatives=[],
            rationale=r.observation,
            qa=qa.copy(),
        ),
        inquiry=None,
        branches=[],
    )
    item = dict(
        schema="episode.v2",
        episode_id=eid,
        record_id=rid,
        scene="S4",
        source_group=f"{row['dataset']}/{row['video_id']}",
        material="recording",
        scope_start_s=0,
        task=task,
        truth=truth,
        probes=[probe, complete],
        split="pilot",
    )

    def event(label, origin, start, ready, observation):
        return dict(
            id=label,
            start_s=start,
            basis_start_s=start,
            available_s=ready,
            end_s=ready,
            origin=origin,
            observation=observation,
            status="review",
        )

    events = [event("A", "source", g.clue.start_s, g.clue.ready_s, g.clue.observation)]
    if channel == "speech":
        events.append(
            event(
                "B", "synthesized_claim", round(prefix_duration(row) + VOICE_LEAD_S, 6), t, c.claim
            )
        )
    events.append(event("C", "source", round(check_start + v.start_s, 6), available, v.observation))
    av = dict(
        schema="av.v1",
        id=rid,
        media=dict(start_s=0, end_s=end),
        events=events,
        source={
            k: row[k] for k in ("dataset", "video_id", "start_s", "cut_s", "end_s", "offset_s")
        },
        construction=dict(
            channel=channel,
            report=c.claim,
            check_starts_s=check_start,
            prefix_ends_s=prefix_duration(row),
            clock="composed",
            corroborated="authored" if key(c.value) == key(v.value) else "original",
        ),
    )
    # Ensure this individual draft passes the same structural checks as the batch.
    derive([item], language=language)
    return item, av


def publish(out: Path, drafts, language):
    """Build a local pilot, using the physically isolated prefix for both P and I."""
    if not drafts:
        return {}
    folder = out / "pilot"
    media = folder / "media"
    media.mkdir(parents=True)
    catalog = {}
    for item, _, job in drafts:
        catalog[item["record_id"]] = dict(
            file=(job / "session.mp4").relative_to(out).as_posix(), offset_s=0
        )
        write(out / "episodes" / (item["episode_id"] + ".json"), item)
    write(out / "sources.json", catalog)
    inputs, keys, plan, counts = derive([d[0] for d in drafts], language=language)
    checksums = {}
    prefix_ids = {k["id"] for k in keys if k["task"] != "U" and k["probe"] == "conflict"}
    for row in inputs:
        file = row["media"]
        rid = plan[Path(file).stem]["record_id"]
        source = out / catalog[rid]["file"]
        if row["id"] in prefix_ids:
            source = source.with_name("visible.mp4")
        shutil.copyfile(source, media / file)
        checksums[file] = digest(media / file)
    for name, value in (
        ("inputs", inputs),
        ("private_keys", keys),
        ("private_media_plan", plan),
        ("media/checksums", checksums),
    ):
        write(folder / (name + ".json"), value)
    return counts
