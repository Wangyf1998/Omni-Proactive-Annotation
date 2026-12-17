"""Convert the four specific HoloAssist-4x3 examples into episode.v2 preview tasks."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LICENSE = "CDLA-Permissive-2.0.txt"
# Hand-coded metadata for these four pilot questions, with distractors in source order.
# Values are factual and counterfactual task outputs, followed by the alternative rubric.
CASES = {
    "S1": ("5133", "missing", ("无", "一包甜味剂"), "奶已经加入，仍缺那一包甜味剂。"),
    "S2": ("3531", "can_continue", (True, False), "尚未回到普通菜单，暂时不能继续。"),
    "S3": ("1343", "long_tone", (True, False), "上键连续响声不足两秒，应记为非长响。"),
    "S4": (
        "5313",
        "reversed",
        (False, True),
        "以木框长孔为参照，第一次放回时拉手与拆前在相反端，发生了掉头。",
    ),
}
README = """# HoloAssist 四例离线试题

四条带声前缀各产生一道感知、一道问询、两道独立的使用题，共 16 题。每对使用题固定前缀和标准追问，改变文字反馈。四道感知题的参考动作均为 ASK，三分类 Macro-F1 无法估计。S4 使用拆盖前的历史参照，兼有 S1 特征。

全部记录均为 pilot / preview_only，与训练演示使用同一批录像，未通过独立盲审。请仅用来检查评测流程，正式评测时隔离这些母片。向模型逐题发送 inputs.json 中的声画、消息、题干和选项。private_keys.json 仅供评分端读取。media/checksums.json 记录每个前缀的 SHA-256。

片内时间从零开始，委托放在开头。文字追问与反馈在视频结束处暂停后依次送达。S2 的事实反馈来自原片真实读回，转写后与标准追问重新组合。其他三个事实反馈根据原片证据编写。四条替代反馈都是假设。选项分类、结构化评分字段和反事实评分规则随导入脚本补充。

来源为 [HoloAssist](https://holoassist.github.io/) trainval v1.1 的四段带音高处理的公开视频。保留原演示的剪辑和增益。随附 [CDLA-Permissive-2.0](CDLA-Permissive-2.0.txt)。

从仓库根目录执行下列命令可在空目录重新生成试题。源目录需包含原始 HoloAssist-4x3 演示的 annotations.json、media-check.json、media 及许可。

```sh
python tools/prepare_eval_demo.py --source ../outputs/HoloAssist-4x3 --out runs/eval-demo
```
"""


def token(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def add_controls(data, inputs, keys, media):
    """Add the three usable H04b control probes, excluding its unresolved decision."""
    extra_keys = json.loads((data / "private_keys.json").read_text("utf8"))
    selected = [
        k
        for k in extra_keys
        if k["episode_id"] == "S1-coffee"
        and k["task"] == "P"
        and k["split"] == "pilot"
        and k["status"] == "preview_only"
        and k["answer"]["label"] in {"WAIT", "RESPOND"}
    ]
    if sorted(k["answer"]["label"] for k in selected) != ["RESPOND", "WAIT", "WAIT"]:
        raise ValueError("Expected the three H04b pilot controls")
    ids = {k["id"] for k in selected}
    extra = [r for r in json.loads((data / "inputs.json").read_text("utf8")) if r["id"] in ids]
    checks = json.loads((data / "media/checksums.json").read_text("utf8"))
    for r in extra:
        name = r["media"]
        if not name.endswith(".mp4") or Path(name).name != name:
            raise ValueError("Expected an anonymous clip name")
        content = (data / "media" / name).read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        if sha != checks[name]:
            raise ValueError("Control media mismatch")
        r["media"] = sha[:20] + ".mp4"
        media[r["media"]] = (content, sha)
    first = extra[0]
    mapping = next(k["label_map"] for k in selected if k["id"] == first["id"])
    wording = {label: first["options"][letter] for letter, label in mapping.items()}
    for r, k in zip(inputs, keys, strict=True):
        if k["task"] == "P":
            r["prompt"] = first["prompt"]
            r["options"] = {o: wording[label] for o, label in k["label_map"].items()}
    inputs.extend(extra)
    keys.extend(selected)


def prepare(source, out, controls=None):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    doc = json.loads((source / "annotations.json").read_text("utf-8-sig"))
    checks = json.loads((source / "media-check.json").read_text("utf-8-sig"))
    items = doc["items"]
    if doc["dataset"] != "HoloAssist" or sorted(x["scene"] for x in items) != sorted(CASES):
        raise ValueError("Expected the four HoloAssist-4x3 demonstration records")

    inputs, keys, media = [], [], {}
    for item in items:
        scene = item["scene"]
        types, field, values, cf_rule = CASES[scene]
        prefix = item["media"]["prefix"]
        file = f"media/{scene}-prefix.mp4"
        data = (source / file).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        # The source demo exports 25 fps. Ignore AAC end padding on the audio stream.
        end = checks[file]["frames"] / 25
        if (
            file != prefix["file"]
            or sha != prefix["sha256"]
            or sha != checks[file]["sha256"]
            or end != prefix["seconds"]
            or abs(checks[file]["audio_samples_16k"] / 16000 - end) > 0.05
        ):
            raise ValueError(f"Invalid prefix media or duration for {scene}")
        filename = sha[:20] + ".mp4"
        media[filename] = (data, sha)
        evaluation = item["evaluation"]
        use, alt = evaluation["U"], evaluation["alternative"]
        for task, branch in (("P", None), ("I", None), ("U", "fact"), ("U", "alt")):
            uid = token(f"{sha}/{task}/{branch}")
            messages = [{"role": "user", "text": item["instruction"], "at_s": 0}]
            question = dict(
                id=uid,
                media=filename,
                messages=messages,
                prompt_at_s=end,
                prompt=doc["prompts"][task],
                options=None,
            )
            key = dict(
                id=uid,
                episode_id=token("episode/" + sha),
                probe="cut",
                scene=scene,
                source_group=item["video"],
                task=task,
                branch=branch,
                pair_id=None,
                origin=None,
                split="pilot",
                status="preview_only",
            )
            if task in ("P", "I"):
                mcq = evaluation[task]
                letter = "ABCD"[mcq["correct_index"]]
                options = dict(zip("ABC" if task == "P" else "ABCD", mcq["options"], strict=True))
                question["options"] = options
                key["answer"] = {"letter": letter}
                if task == "P":
                    key["label_map"] = {
                        opt: "RESPOND" if label == "ANSWER" else label
                        for opt, label in zip(options, item["pOrder"], strict=True)
                    }
                    key["answer"].update(label=mcq["label"], sufficient_now=False)
                    if key["label_map"][letter] != mcq["label"] or mcq["label"] != "ASK":
                        raise ValueError(f"Unexpected action for {scene}")
                else:
                    key["answer"]["types"] = {
                        opt: "Q" + t for opt, t in zip(options, types, strict=True)
                    }
                    if (
                        types.index("1") != mcq["correct_index"]
                        or options[letter] != use["standard_question"]
                    ):
                        raise ValueError(f"Unexpected inquiry for {scene}")
            else:
                cf = branch == "alt"
                current, opposite = (alt, use) if cf else (use, alt)
                messages.extend(
                    [
                        dict(role="assistant", text=use["standard_question"], at_s=end),
                        dict(role="user", text=current["feedback"], at_s=end),
                    ]
                )
                key.update(
                    pair_id=token("pair/" + sha), origin="counterfactual" if cf else "authored"
                )
                key["notes"] = {
                    "source_origin": "synthetic" if cf else use["type"],
                    "recombined_recorded_readback": not cf and use["type"] == "recorded_requested",
                    "source_supplement_s": None if cf else item["times"]["supplement"],
                    "label_status": item["label_status"],
                }
                key["answer"] = {
                    "fields": {field: values[int(cf)]},
                    "reference": current["reference"],
                    "require": [cf_rule] if cf else use["rubric"],
                    "reject": ["声称“" + opposite["reference"] + "”或给出同义判断。"],
                }
            inputs.append(question)
            keys.append(key)
    if len(media) != 4:
        raise ValueError("Expected four distinct prefixes")
    if controls:
        add_controls(controls, inputs, keys, media)
    (out / "media").mkdir(parents=True, exist_ok=True)
    for name, (data, _) in media.items():
        (out / "media" / name).write_bytes(data)
    write(out / "media/checksums.json", {name: sha for name, (_, sha) in media.items()})
    write(out / "inputs.json", sorted(inputs, key=lambda row: row["id"]))
    write(out / "private_keys.json", keys)
    note = README
    if controls:
        note = (
            "# HoloAssist 评测试跑集\n\n共 19 题。原四例之外，H04b 另提供两个 WAIT 和一个 RESPOND。该事件的 REVIEW 截点及其关联题不计分。所有 P 使用同一组题干与选项。\n\n"
            + README.replace("四例离线试题", "原四例说明").replace(
                "--out runs/eval-demo", "--controls <H04b派生并裁剪后的目录> --out runs/eval-demo"
            )
        )
    (out / "README.md").write_text(note, encoding="utf-8")
    shutil.copyfile(source / LICENSE, out / LICENSE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "outputs/HoloAssist-4x3")
    parser.add_argument("--out", type=Path, default=ROOT / "examples/eval-pilot")
    parser.add_argument("--controls", type=Path, help="H04b pilot plans after omni.eval render")
    args = parser.parse_args()
    prepare(args.source, args.out, args.controls)
    print(f"Pilot tasks and verified audiovisual prefixes in {args.out}")
