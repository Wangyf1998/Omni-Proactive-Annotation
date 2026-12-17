"""Generate a single interaction using isolated requests and local language templates."""

import json
import random
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from .trial_language import PROMPTS


@lru_cache(maxsize=2)
def prompts(language):
    """Load both the primary and repair prompts before sending the first request."""
    if language not in ("en", "zh"):
        raise ValueError("Expected an en or zh trial language")
    path = PROMPTS / language / "dialog.json"
    sections = json.loads(path.read_text(encoding="utf-8-sig"))
    keys = {
        "rule", "perception", "inquiry", "choices", "feedback", "answer", "exchange",
        "repair_bad", "repair_many", "unknown",
    }
    if not isinstance(sections, dict) or set(sections) != keys or any(
        not lines or not _strings(lines) for lines in sections.values()
    ):
        raise ValueError(f"Invalid dialog prompt file: {path}")
    return {key: "\n".join(lines) for key, lines in sections.items()}


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _strings(x):
    return isinstance(x, list) and all(map(_text, x))


def _forms(choices):
    return {
        "".join(unicodedata.normalize("NFKC", c).casefold().split()).rstrip(".!?。")
        for c in choices
    }


def _distinct(choices):
    # This only catches trivial duplicates. Semantic validity is checked separately.
    return len(_forms(choices)) == len(choices)


def _inquiry_item(draft, slot, rng):
    if (
        draft.get("insufficient")
        or not all(_strings(draft.get(k)) and len(draft[k]) == 4 for k in ("options", "why"))
        or not _distinct(draft["options"])
        or not all(_text(draft.get(k)) for k in ("equivalent", "minimum"))
    ):
        return None
    order = list(range(4))
    rng.shuffle(order)
    return dict(
        options=[draft["options"][j] for j in order], why=[draft["why"][j] for j in order],
        correct=order.index(0), target=slot, minimum=draft["minimum"], equivalent=draft["equivalent"],
    )


def _validated_votes(blind):
    valid = blind.get("valid_questions")
    if (
        blind.get("insufficient") or not isinstance(valid, list)
        or not all(type(v) is int and 0 <= v < 4 for v in valid)
        or len(set(valid)) != len(valid)
        or not _strings(blind.get("reasons")) or len(blind["reasons"]) != 4
    ):
        return None
    return valid


def _votes(blind):
    return _validated_votes(blind) or []


def choice_status(blind, correct):
    votes = _validated_votes(blind)
    if votes is None:
        return "invalid_response"
    if not votes:
        return "none_valid"
    if len(votes) > 1:
        return "multiple_valid"
    return "unique" if votes[0] == correct else "different_choice"


def _delivery(obj):
    return (
        all(_text(obj.get(k)) for k in ("answer", "delta"))
        and all(_strings(obj.get(k)) and obj[k] for k in ("facts", "rubric"))
    )


def render_pair(reply):
    """Only substitute a single literal slot. Never run model text through format()."""
    template = reply.get("template")
    values = [reply.get(k) for k in ("value", "alternate_value")]
    if (not _text(template) or template.count("[VALUE]") != 1
            or not _strings(values) or not _distinct(values)
            or any("[VALUE]" in val or len(val.splitlines()) != 1 for val in values)
            or len(template.splitlines()) != 1):
        return None
    return tuple(template.replace("[VALUE]", val.strip()).strip() for val in values)


def interact(call, goal, visible, slot, method, private_evidence, seed, *, repair=False, language="zh"):
    """Seven requests at most, or nine with a single opt-in inquiry repair."""
    rules = prompts(language)
    checks = {"flags": []}
    if repair:
        checks["inquiry_repair"] = {"count": 0}
    result = {"checks": checks}

    def finish(status, *flags):
        checks["flags"].extend(flags)
        result["status"] = status
        return result

    def ask(role, step, rule, inputs):
        obj = call(role, step, rules["rule"] + "\n" + rule, inputs)
        return obj if isinstance(obj, dict) else {}

    public = {"goal": goal, "visible": visible}
    a = ask("critic", "perception", rules["perception"], public)
    checks["perception"] = a
    reason = a.get("reason")
    p = result["p"] = {"answer": "REVIEW", "reason": reason if _text(reason) else rules["unknown"]}
    gates = ("direct_answer_possible", "alternative_solution", "wait_possible", "user_can_supply")
    if (
        a.get("insufficient") or not _text(reason)
        or any(type(a.get(k)) is not bool for k in gates)
        or a.get("unresolved_risks") != []
    ):
        return finish("review", "perception_uncertain")
    if a["direct_answer_possible"] or a["alternative_solution"] or a["wait_possible"]:
        p["answer"] = "ANSWER" if a["direct_answer_possible"] or a["alternative_solution"] else "WAIT"
        result["controls"] = {p["answer"].lower(): p.copy()}
        return finish("control")
    states = a.get("states")
    if (
        not a["user_can_supply"]
        or not isinstance(states, list) or len(states) < 2
        or not all(isinstance(s, dict) and _text(s.get("state")) and _text(s.get("output"))
                   for s in states)
        or not all(_distinct([s[k] for s in states]) for k in ("state", "output"))
    ):
        return finish("review", "insufficient_compatible_states")
    p["answer"] = "ASK"

    rng = random.Random(seed)
    # Only the blind observer's hypotheses; never the hidden states or their deliveries.
    author = dict(public, slot=slot, method=method, possibilities=[s["state"] for s in states])
    draft = ask("constructor", "inquiry", rules["inquiry"], author)
    item = _inquiry_item(draft, slot, rng)
    blind = None
    reason = None
    if item is None:
        if draft.get("insufficient") or not repair:
            return finish("rejected", "invalid_inquiry")
        reason = "invalid_inquiry"
    else:
        blind = ask("critic", "choice_check", rules["choices"], dict(public, options=item["options"]))
        votes = _votes(blind)
        if repair and len(votes) > 1 and item["correct"] in votes:
            reason = "multiple_valid_questions"

    if reason:
        # Keep the correct question fixed. Never show the reviewer's votes to the author.
        log = checks["inquiry_repair"] = dict(
            count=1, reason=reason, original_draft=draft, original_inquiry=item,
            original_choice_check=blind,
        )
        reminder = rules["repair_bad"] if item is None else rules["repair_many"]
        revision_inputs = author
        if blind is not None:
            revision_inputs = dict(author, fixed_question=draft["options"][0])
        revised = ask("constructor", "inquiry_repair", rules["inquiry"] + "\n" + reminder, revision_inputs)
        item = _inquiry_item(revised, slot, rng)
        if item is None:
            log["outcome"] = "invalid_inquiry"
            return finish("rejected", "invalid_inquiry")
        if blind is not None and revised["options"][0] != draft["options"][0]:
            log["outcome"] = "changed_question"
            return finish("review", "inquiry_disagreement")
        if blind is not None and _forms(draft["options"]) == _forms(item["options"]):
            # Reordering the same four questions must not trigger a new vote.
            log["outcome"] = "unchanged_options"
            checks["question_unique"] = False
            return finish("review", "inquiry_disagreement")
        blind = ask("critic", "choice_recheck", rules["choices"], dict(public, options=item["options"]))
        log["outcome"] = "unique" if _votes(blind) == [item["correct"]] else "disagreement"

    result["i"] = item
    checks["choice_check"] = blind
    checks["choice_status"] = choice_status(blind, item["correct"])
    checks["question_unique"] = _votes(blind) == [item["correct"]]
    if not checks["question_unique"]:
        return finish("review", "inquiry_disagreement")
    question = item["options"][item["correct"]]

    evidence = {e["id"]: e for e in private_evidence}
    if not evidence or len(evidence) != len(private_evidence):
        return finish("rejected", "ambiguous_evidence_ids")
    reply = ask("constructor", "feedback", rules["feedback"],
                {"question": question, "minimum": item["minimum"],
                 "visible": visible, "evidence": private_evidence})
    pair = render_pair(reply)
    if reply.get("insufficient"):
        return finish("rejected", "insufficient_feedback_evidence")
    if not pair:
        return finish("rejected", "invalid_feedback_pair")
    factual, counter = pair
    origin, support = reply.get("feedback_type"), reply.get("support")
    if (
        reply.get("insufficient")
        or not _text(factual) or not _text(counter) or not _distinct([factual, counter])
        or origin not in ("authored_from_evidence", "recorded_requested", "recorded_spontaneous")
        or not _strings(support) or not support or not set(support) <= evidence.keys()
    ):
        return finish("rejected", "invalid_feedback_or_source")
    if origin.startswith("recorded_") and not any(
        evidence[k].get("modality") == "speech" and factual in str(evidence[k].get("fact", ""))
        for k in support
    ):
        return finish("review", "unverified_recorded_reply")
    result.update(feedback=factual, feedback_type=origin, support=support,
                  feedback_template=reply["template"])

    def deliver(step, feedback):
        return ask("constructor", step, rules["answer"], dict(public, question=question, feedback=feedback))

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(deliver, step, feedback) for step, feedback in
                (("factual", factual), ("counterfactual", counter))]
        main, alt = [job.result() for job in jobs]
    if not all(not o.get("insufficient") and _delivery(o) for o in (main, alt)):
        return finish("review", "insufficient_delivery")
    result["u"] = main
    result["alternative"] = dict(feedback=counter, answer=alt["answer"], synthetic=True)
    audit = ask("critic", "exchange_check", rules["exchange"], dict(
        public, question=question, factual=dict(feedback=factual, delivery=main),
        counterfactual=dict(feedback=counter, delivery=alt),
    ))
    checks["exchange_check"] = audit
    tests = ("feedback_needed", "question_clean", "feedback_minimal", "feedback_sufficient",
             "both_answers_valid", "counterfactual_valid", "substantive_change")
    failed = [k for k in tests if audit.get(k) is not True]
    if audit.get("insufficient") or not _text(audit.get("reason")):
        failed.append("missing_exchange_evidence")
    if not _distinct([main["answer"], alt["answer"]]):
        failed.append("identical_outputs")
    failed.extend(k for k in ("counterexamples", "unresolved_risks") if audit.get(k) != [])
    return finish("review" if failed else "pending", *failed)
