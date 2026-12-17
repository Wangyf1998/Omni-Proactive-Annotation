"""An illustrative S2 trace. All events and model returns are invented for teaching.

No network, video or trial records. Run the real deterministic checks on fixtures.
"""
from pathlib import Path
from unittest.mock import patch

from omni import trial_clock as clock, trial_dialog as dialog, trial_evidence as evidence
from omni import trial_flow as flow, trial_mining as mining
from omni.stages import GAPS


def make_case():
    seed = "illustration-s2-23"
    instruction = "每袋装 100 克，我停下来的时候告诉我还差多少。"
    slot = "停倒时秤上这碗咖啡豆的净重（克）"
    question = "秤上现在显示的净重是多少克？"
    note = "S2 称咖啡豆。虚构教学案例，事件、时间与模型回复均为示意，未调用 API 或读取视频。程序字段由现有规则离线计算。"
    source = dict(start=0, end=10.5, events=[
        (0.0, 1.0, "action", "将空碗放在秤上去皮"),
        (1.2, 4.4, "action", "往碗里倒咖啡豆"),
        (4.4, 5.0, "action", "停止倾倒，将袋口转向上方"),
        (7.0, 8.2, "speech", "把秤的显示屏露出来。"),
        (8.4, 8.9, "action", "移开遮挡秤显示屏的标签"),
    ])
    index = mining.event_index(source)
    pick = dict(window="w0", events=[v["id"] for v in index], object="秤上的咖啡豆",
                dependency="停倒后有人请求展示秤面，提示先前可能无法读取重量。",
                slot=slot, context=["e0", "e1", "e2"], trigger="e3", deadline=None, first_leak=None)
    assert mining._timing(pick, index) == "ok"
    observations = [
        ("e0", "exact", None, None, "video", "空碗放上秤，去皮后显示 0 g。"),
        ("e1", "exact", None, None, "video", "用户往碗里倒咖啡豆。"),
        (None, "extra", 1.2, 4.4, "audio", "连续的颗粒碰撞声，随后停止。"),
        (None, "extra", 2.3, 2.6, "video", "包装标签滑到秤的显示屏上，遮住数字。"),
        ("e2", "exact", None, None, "video", "用户停止倾倒，袋口转向上方，标签仍挡着数字。"),
        (None, "extra", 4.4, 9.0, "video", "从停倒到读数，碗和豆量未变，未重置秤。"),
        ("e3", "exact", None, None, "speech", "把秤的显示屏露出来。"),
        ("e4", "exact", None, None, "video", "用户移开遮挡显示屏的标签。"),
        (None, "extra", 8.9, 10.5, "video", "同一碗仍在秤上，去皮标志亮，净重稳定显示 82 g。"),
    ]
    raw = dict(evidence=[dict(source_event=ref, match=match, start=a, end=b, modality=mod, fact=fact)
                         for ref, match, a, b, mod, fact in observations],
               uncertainties=[], source_disagreements=[])
    events = evidence.normalize(raw, index, source["end"])
    table = evidence.public_table(events)
    anchors = dict(join_after=None, context=["EV_001", "EV_004", "EV_005"],
                   truth=["EV_006", "EV_009"], trigger="EV_007", available="EV_009",
                   first_leak=None, deadline=None)
    gap = dict(goal=instruction, slot=slot, method="请用户读回当前净重，单位为克。",
               states=[dict(value="82 克", output="还差 18 克。"), dict(value="100 克", output="已到目标。")],
               anchors=anchors, ready_at_end=["EV_005", "EV_006"], risks=[])
    flow.validate_gap(gap)
    support = dict(value="82 克", one_fact=True, unambiguous=True, citations=[
        dict(id="EV_006", quote="从停倒到读数，碗和豆量未变，未重置秤"),
        dict(id="EV_009", quote="去皮标志亮，净重稳定显示 82 g")], unresolved_risks=[])
    locate = dict(ready={"EV_001":0.9, "EV_004":2.6, "EV_009":9.0})
    visual = dict(facts=[dict(time=0.9, fact="秤上有空碗，去皮后显示 0 g。"),
                         dict(time=2.6, fact="倒豆时，标签遮住了秤上的数字。"),
                         dict(time=4.9, fact="袋口向上，未见继续落豆，标签还在。")],
                  ongoing_actions=[], unknown_facts=["停倒时的净重"])
    audio = dict(facts=[dict(time=1.2, fact="听到连续的颗粒碰撞声，声源未确认。"),
                        dict(time=4.4, fact="颗粒声停止。此后无人报数或提出检查。")],
                 ongoing_actions=[], unknown_facts=["重量无法从这段声音确定。"])
    visible = dict(visual=visual, audio=audio)
    perception = dict(direct_answer_possible=False, alternative_solution=False, wait_possible=False,
                      user_can_supply=True, unresolved_risks=[],
                      states=[dict(state="90 克", output="还差 10 克。"),
                              dict(state="100 克", output="已经够了。")],
                      reason="4.4 秒后颗粒声消失，4.9 秒屏幕仍被挡住。没有报数，亦未开始或约定核查。")
    draft = dict(options=[question, "刚才一共倒了几次豆子？", "这个空碗本身有多重？", "袋子里现在还剩多少克豆子？"],
                 why=["直接读回本次净重，即可与目标比较。",
                      "同样倒一次，倒入 90 或 100 克都可能，分别还差 10 或 0 克。",
                      "同一只 150 克的碗已经去皮，内装 90 或 100 克都可能，分别还差 10 或 0 克。",
                      "都剩 50 克，若原有 140 或 150 克，则倒入 90 或 100 克，分别还差 10 或 0 克。"],
                 minimum="停倒后、重量未变时，秤上显示的净重及单位（克）。",
                 equivalent="请读一下这碗豆子现在的净重，是多少克？")
    blind = dict(valid_questions=[1], reasons=[
        "A 同样倒一次，90 克和 100 克都成立。", "B 给出当前净重即可唯一确定差额。",
        "C 空碗重量相同，豆重仍可为 90 或 100 克。", "D 同样剩 50 克，起始量不同仍可倒入 90 或 100 克。"])
    reply = dict(template="净重 [VALUE] 克。", value="82", alternate_value="100",
                 feedback_type="authored_from_evidence", support=anchors["truth"])
    main = dict(answer="现在是 82 克，还差 18 克。", facts=["目标 100 克", "当前净重 82 克"],
                delta="未知差额变为 100 − 82 = 18 克。", rubric=["给出 18 克的差额", "方向为尚缺，单位为克"])
    alt = dict(answer="已经是 100 克了，不用再加。", facts=["目标 100 克", "当前净重 100 克"],
               delta="差额为 0 克，目标已达成。", rubric=["说明差额为零或已达标", "不建议继续添加"])
    audit = dict(feedback_needed=True, question_clean=True, feedback_minimal=True,
                 feedback_sufficient=True, both_answers_valid=True, counterfactual_valid=True,
                 substantive_change=True, counterexamples=[], unresolved_risks=[],
                 reason="去掉回复无法确定净重。只把读数从 82 换成 100，交付从还差 18 克变成无需再加。")
    answers = dict(support_check=support, locate=locate, perception=perception, inquiry=draft,
                   choice_check=blind, feedback=reply, factual=main, counterfactual=alt, exchange_check=audit)
    observed = {}

    def fixture(role, step, rule, inputs, *media):
        observed[step] = inputs
        return answers[step]

    ops = []
    checked = evidence.resolve_anchors("S2", events, gap, fixture, ops)
    ids = evidence.check_support(fixture, gap, events, checked)
    # Skip media I/O. Test the actual conversion from the localizer clock.
    with patch.object(evidence.pilot, "cutmedia", return_value=None):
        evidence.localize(events, checked, gap, fixture, Path("illustration.mp4"), None, source["end"], ops)
    ts = clock.timeline("S2", events, checked, source["end"])
    assert ts == dict(join=0.0, cut=5.001, trigger=7.0, available=9.0)
    assert all(0 <= v["time"] < ts["cut"] for v in visual["facts"] + audio["facts"])
    truth = [{k: e[k] for k in ("id","start","end","evidence_ready","modality","fact")}
             for e in events if e["id"] in checked["truth"]]
    interaction = dialog.interact(fixture, instruction, visible, slot, gap["method"], truth, seed, repair=True)
    result = flow.finalize(dict(scene="S2", event_group_id=seed, human_status="pending"), interaction, [])
    assert result["status"] == "pending" and result["i"]["correct"] == 1
    assert observed["choice_check"]["options"] == [draft["options"][n] for n in (1,0,2,3)]
    assert observed["factual"]["feedback"] == "净重 82 克。" and observed["counterfactual"]["feedback"] == "净重 100 克。"
    assert all("82" not in str(observed[s]) for s in ("perception", "inquiry", "choice_check", "counterfactual"))
    assert int(reply["value"]) + 18 == int(reply["alternate_value"]) == 100
    inputs = {
        "01":dict(scene="S2", definition=GAPS["S2"], windows={"w0":index}),
        "02":dict(duration=source["end"], events=index),
        "03":dict(scene="S2", definition=GAPS["S2"], evidence=table, duration=source["end"]),
        "04":observed["support_check"], "05":observed["locate"],
        "06":dict(goal=instruction), "07":dict(goal=instruction),
        "08":observed["perception"], "09":observed["inquiry"], "10":observed["choice_check"],
        "11":observed["feedback"],
        "12":{k:observed[k] for k in ("factual", "counterfactual")},
        "13":observed["exchange_check"],
    }
    return dict(description=note, scene="S2", event_group_id=seed, goal=instruction,
                clock="秒，相对候选片段起点。05 的局部片段在此例也从 0 秒起。", inputs=inputs,
                outputs={
                    "01":dict(picks=[pick]),
                    "02":dict(model=raw, program=dict(evidence=table)),
                    "03":gap,
                    "04":dict(model=support, program=dict(support_checked_ids=ids)),
                    "05":dict(model=locate, program=dict(timeline=ts, prefix="[0, 5.001)", reaction_seconds=1.999,
                            evidence_ready={e["id"]:e["evidence_ready"] for e in events if "evidence_ready" in e})),
                    "06":visual, "07":audio,
                    "08":dict(model=perception, program=dict(p=result["p"])),
                    "09":dict(model=draft, program=dict(i=result["i"])),
                    "10":dict(model=blind,
                              program=dict(choice_status=result["checks"]["choice_status"], correct=result["i"]["correct"])),
                    "11":dict(model=reply, program=dict(factual=result["feedback"], counterfactual=result["alternative"]["feedback"])),
                    "12":dict(factual=main, counterfactual=alt),
                    "13":dict(model=audit, program=dict(status=result["status"], human_status=result["human_status"],
                                                       flags=result["checks"]["flags"])),
                },
                evaluation={k:result[k] for k in ("p","i","feedback","feedback_type","support","u","alternative")},
                status_note="演示无上游风险时的程序分流。pending 指等待人工确认，示意数据不进入正式样本。")
