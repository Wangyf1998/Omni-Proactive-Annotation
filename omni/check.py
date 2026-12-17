"""Check an API pilot's trace and media. This is not provider attestation or gold review."""

import argparse
import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime
from pathlib import Path

if __package__:
    from .client import parse_response
    from .settings import HARD_MAX_CALLS, SCENES, STAGES, TEXT
else:
    from client import parse_response
    from settings import HARD_MAX_CALLS, SCENES, STAGES, TEXT


MEDIA = {"verify": "media", "prefix": "prefix_mp4", "inquiry": "prefix_mp4", "use": "usage_mp4"}


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _number(x):
    return type(x) in (int, float) and -1e10 < x < 1e10 and math.isfinite(x)


def _strings(x, n=None):
    return isinstance(x, list) and bool(x) and (n is None or len(x) == n) and all(map(_text, x))


def _digest(x):
    return _text(x) and bool(re.fullmatch("[0-9a-f]{64}", x)) and len(set(x)) > 1


def _path(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(root):
        raise ValueError("路径在运行目录外或不是普通文件")
    return path


def _uint(f, pos, width, end):
    if pos + width > end:
        raise ValueError("MP4 字段截断")
    f.seek(pos)
    b = f.read(width)
    if len(b) != width:
        raise ValueError("MP4 读取不足")
    return int.from_bytes(b, "big")


def _boxes(f, pos, end):
    result = {}
    while pos < end:
        length = _uint(f, pos, 4, end)
        kind = f.read(4)
        header = 8
        if length == 1:
            length, header = _uint(f, pos + 8, 8, end), 16
        elif length == 0:
            length = end - pos
        if length < header or pos + length > end:
            raise ValueError("MP4 box 长度不合法")
        result.setdefault(kind, []).append((pos + header, pos + length))
        pos += length
    return result


def _one(boxes, name):
    matches = boxes.get(name, [])
    if len(matches) != 1:
        raise ValueError("缺少或重复 MP4 box " + name.decode("ascii"))
    return matches[0]


def _media(path, expected):
    """Inspect ordinary (non-fragmented) MP4 produced by the pilot, without decoding."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
        top = _boxes(f, 0, f.tell())
        _one(top, b"ftyp")
        payloads = top.get(b"mdat", [])
        if not any(b > a for a, b in payloads):
            raise ValueError("媒体数据为空")
        moov = _boxes(f, *_one(top, b"moov"))
        found = set()
        for t in moov.get(b"trak", []):
            mdia = _boxes(f, *_one(_boxes(f, *t), b"mdia"))
            pos, end = _one(mdia, b"hdlr")
            kind = _uint(f, pos + 8, 4, end).to_bytes(4, "big")
            if kind not in (b"vide", b"soun"):
                continue
            if kind in found:
                raise ValueError("存在多条同类媒体轨，无法确定评测输入")
            found.add(kind)
            pos, end = _one(mdia, b"mdhd")
            version = _uint(f, pos, 1, end)
            if version > 1:
                raise ValueError("未知的 mdhd 版本")
            scale_at = pos + (20 if version else 12)
            rate = _uint(f, scale_at, 4, end)
            length = _uint(f, scale_at + 4, 8 if version else 4, end)
            if not rate or not length or abs(length / rate - expected) > 0.2:
                raise ValueError(f"{kind.decode()} 轨时长与窗口 {expected:.3f} 秒不符")
            minf = _boxes(f, *_one(mdia, b"minf"))
            stbl = _boxes(f, *_one(minf, b"stbl"))
            at, limit = _one(stbl, b"stsz")
            count = _uint(f, at + 8, 4, limit)
            if not count or (not _uint(f, at + 4, 4, limit) and at + 12 + count * 4 > limit):
                raise ValueError("轨道无采样或采样表截断")
            wide = b"co64" in stbl
            at, limit = _one(stbl, b"co64" if wide else b"stco")
            chunks = _uint(f, at + 4, 4, limit)
            width = 8 if wide else 4
            if not chunks or at + 8 + chunks * width > limit:
                raise ValueError("媒体块地址表为空或截断")
            for i in (0, chunks - 1):
                offset = _uint(f, at + 8 + i * width, width, limit)
                if not any(a <= offset < b for a, b in payloads):
                    raise ValueError("媒体块超出 mdat 范围")
        if found != {b"vide", b"soun"}:
            raise ValueError("缺少音轨或视频轨")
    return digest.hexdigest()


def _pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"JSON 重复字段 {k}")
        result[k] = v
    return result


def _object(s):
    data = json.loads(s, object_pairs_hook=_pairs)
    if not isinstance(data, dict):
        raise ValueError("需要 JSON 对象")
    return data


def _call_date(r):
    value = r.get("timestamp")
    if not _text(value):
        raise ValueError("缺少调用时间")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("未记录调用时区")
    return dt


def _rows_by_id(rows):
    """Use explicit opaque IDs rather than relying on a model to retain order."""
    if not isinstance(rows, list):
        raise ValueError("批次需要数组")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not _text(row.get("id")) or row["id"] in result:
            raise ValueError("批内编号缺失或重复")
        result[row["id"]] = row
    return result


def _batch_result(stage, prompt, answer, item, mapping, trace):
    """Match one event across independently numbered, possibly reordered calls."""
    if not isinstance(answer, dict) or not isinstance(mapping, dict) or not mapping:
        raise ValueError("缺少批次输出或来源映射")
    if not all(_text(k) and _text(v) for k, v in mapping.items()) or len(
        set(mapping.values())
    ) != len(mapping):
        raise ValueError("来源映射不唯一")
    keys = [k for k, v in mapping.items() if v == item["id"]]
    if len(keys) != 1:
        raise ValueError("该事件未出现在本批次中")
    local = keys[0]
    data = _object(prompt.rsplit("\n输入数据\n", 1)[-1])
    if stage == "screen":
        windows = []
        categories = {}
        for group in data["groups"]:
            if group["scene"] not in SCENES:
                raise ValueError("初筛场景无效")
            for row in group["windows"]:
                windows.append(row)
                categories[row["id"]] = group["scene"]
        inputs = _rows_by_id(windows)
        if categories.get(local) != item["scene"]:
            raise ValueError("初筛场景与入选场景不符")
        outputs = _rows_by_id(answer["picks"])
        if not outputs.keys() <= inputs.keys() or local not in outputs:
            raise ValueError("选中项未出现在初筛请求或响应中")
    elif stage in ("task", "judge"):
        inputs = _rows_by_id(data["items"])
        outputs = _rows_by_id(answer["items"])
        if inputs.keys() != outputs.keys():
            raise ValueError("批次输出与请求编号不一致")
    else:
        raise ValueError("音视频阶段必须逐条调用")
    if inputs.keys() != mapping.keys():
        raise ValueError("批次请求与来源映射不一致")
    row = inputs[local]
    if stage == "screen":
        if row["start"] != item["start"] or abs(row["end"] - item["end"]) > 0.2:
            raise ValueError("初筛窗口与原片时间不符")
        if not _text(outputs[local].get("goal")):
            raise ValueError("初筛缺少委托方向")
        trace["goal"] = outputs[local]["goal"]
        return {"picks": [outputs[local]]}
    if stage == "task" and "goal" in trace and row.get("goal") != trace["goal"]:
        raise ValueError("委托方向与初筛结果不符")
    if stage == "judge":
        private = {
            k: v
            for k, v in item.items()
            if k not in ("audit", "calls", "media", "prefix_mp4", "usage_mp4")
        }
        if row["item"] != private or row["independent_inquiry"] != trace.get("inquiry"):
            raise ValueError("终审的原始题目或独立问询记录不符")
    return {k: v for k, v in outputs[local].items() if k != "id"}


def _compare(stage, answer, item, mapping=None):
    """Check evidence from the actual responses, including the MCQ shuffle."""
    if not isinstance(answer, dict) or not answer:
        return False
    if stage == "screen":
        return any(
            isinstance(p, dict) and p.get("id") in mapping and mapping[p["id"]] == item["id"]
            for p in answer["picks"]
        )
    if stage == "task":
        return answer["task"] == item["task"]
    if stage == "verify":
        if answer.get("ok") is not True or any(
            answer[k] != item[k] for k in ("scene", "truth", "hidden", "feedback", "origin")
        ):
            return False
        start = item["start"]
        if any(round(start + float(answer[k]), 4) != item[k] for k in ("join", "cut")):
            return False
        events = [dict(e, time=round(start + float(e["time"]), 4)) for e in answer["evidence"]]
        if events != item["evidence"]:
            return False
        if item["origin"] != "authored":
            available = round(start + float(answer["available"]), 4)
            if not item["cut"] < available <= item["end"] or available != item.get("available"):
                return False
            if abs(item["use_end"] - min(item["end"], available + 0.04)) > 0.0002:
                return False
        elif item["use_end"] != item["cut"]:
            return False
        return True
    if stage == "prefix":
        if any(answer[k] != item[k] for k in ("history", "states", "p")):
            return False
        raw, final = answer["i"], item["i"]
        if len(raw["options"]) != 4 or len(raw["why"]) != 4:
            return False
        order = [raw["options"].index(v) for v in final["options"]]
        return (
            order[final["correct"]] == raw["correct"]
            and [raw["why"][j] for j in order] == final["why"]
            and all(raw[k] == final[k] for k in ("target", "minimum", "test", "equivalent"))
        )
    if stage == "inquiry":
        ids = answer["valid"]
        return (
            answer.get("action") == "ASK" and ids == [item["i"]["correct"]] and type(ids[0]) is int
        )
    if stage == "use":
        return answer.get("sufficient") is True and answer == item["u"]
    return (
        stage == "judge"
        and answer.get("pass") is True
        and answer.get("without_feedback")
        and answer == item["audit"]
    )


def _input_matches(stage, prompt, item):
    """The anonymous tasks must not receive source-only labels or hints."""
    if stage not in ("prefix", "inquiry", "use"):
        return True
    payload = _object(prompt.rsplit("\n输入数据\n", 1)[-1])
    task = item["task"]
    if stage == "prefix":
        return payload == {"task": task}
    inquiry = item["i"]
    if stage == "inquiry":
        return payload == {"task": task, "options": inquiry["options"]}
    return (
        set(payload) == {"task", "question", "asked_at", "feedback", "origin"}
        and payload["origin"] == item["origin"]
        and payload["task"] == task
        and payload["question"] == inquiry["options"][inquiry["correct"]]
        and payload["feedback"] == item["feedback"]
        and abs(payload["asked_at"] - (item["cut"] - item["join"])) <= 0.001
    )


def _inspect(run):
    """Return diagnostics and 1-based indices of individually traceable items."""
    errors = []
    valid = set()
    try:
        root = Path(run).resolve(strict=True)
        data = _object(_path(root, "demo.json").read_text(encoding="utf-8-sig"))
        lines = _path(root, "calls.jsonl").read_text(encoding="utf-8-sig").splitlines()
    except (OSError, RuntimeError, ValueError, TypeError) as e:
        return [f"运行文件读取失败，{e}"], valid
    calls = {}
    positions = {}
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            r = _object(line)
            if not _text(r.get("id")) or r["id"] in calls:
                raise ValueError("调用 ID 缺失或重复")
            calls[r["id"]] = r
            positions[r["id"]] = n
        except ValueError as e:
            errors.append(f"calls.jsonl 第 {n} 行，{e}")
    if not _text(data.get("run_id")):
        errors.append("缺少运行 ID")
    models = data.get("models")
    if not isinstance(models, dict):
        models = {}
    for stage in STAGES:
        if not _text(models.get(stage)):
            errors.append(f"{stage} 缺少模型名")
    if type(data.get("calls")) is not int or data["calls"] != len(calls) or not calls:
        errors.append("实际 API 记录为空或与 calls 总数不符")
    if len(calls) > HARD_MAX_CALLS or (
        type(data.get("calls")) is int and data["calls"] > HARD_MAX_CALLS
    ):
        errors.append(f"单次运行超过 {HARD_MAX_CALLS} 次 API 调用上限")
    items = data.get("items")
    if not isinstance(items, list):
        return errors + ["items 不是数组，无法核对 4×3 覆盖"], valid
    if (
        type(data.get("screened")) is not int
        or data["screened"] < len(items)
        or not data["screened"]
    ):
        errors.append("screened 与样本量不符")
    trace_ok = not errors
    scenes, ids, decisions, used = set(), set(), set(), set()
    if len(items) != 4:
        errors.append("本次验收要求四条不同来源事件")
    for n, x in enumerate(items, 1):
        before = len(errors)
        if not isinstance(x, dict):
            errors.append(f"第 {n} 项不是 JSON 对象")
            continue

        def bad(reason):
            errors.append(f"第 {n} 项 {x.get('scene', '?')} / {x.get('id', '?')}，{reason}")

        if x.get("scene") not in SCENES:
            bad("场景无效")
        else:
            if x["scene"] in scenes:
                bad("同一场景重复计入")
            scenes.add(x["scene"])
        for k in ("id", "dataset", "video", "task", "truth", "history", "hidden", "feedback"):
            if not _text(x.get(k)):
                bad(f"缺少 {k}")
        if _text(x.get("id")):
            if x["id"] in ids:
                bad("重复样本 ID")
            ids.add(x["id"])
        if x.get("origin") not in ("recorded_requested", "recorded_spontaneous", "authored"):
            bad("补全来源不明")
        if x.get("origin") == "authored" and x.get("scene") != "S1":
            bad("只有已由原片核实的操作历史允许重构文字反馈")
        if x.get("status") != "review":
            bad("API 试标应标为 review")
        p, i, u = (x.get(k) if isinstance(x.get(k), dict) else {} for k in ("p", "i", "u"))
        if p.get("answer") != "ASK" or not _text(p.get("reason")):
            bad("感知缺少 ASK 及其理由")
        states = x.get("states")
        if not isinstance(states, list) or any(
            len(
                {
                    s[k].strip()
                    for s in states
                    if isinstance(s, dict) and _text(s.get("state")) and _text(s.get("output"))
                }
            )
            < 2
            for k in ("state", "output")
        ):
            bad("缺少两种会改变交付的相容状态")
        if (
            not _strings(i.get("options"), 4)
            or len({unicodedata.normalize("NFKC", s).strip().casefold() for s in i["options"]}) != 4
        ):
            bad("问询需要四个不同的选项")
        if (
            type(i.get("correct")) is not int
            or i["correct"] not in range(4)
            or not _strings(i.get("why"), 4)
            or not _text(i.get("target"))
        ):
            bad("问询答案下标、逐项理由或追问目标无效")
        if (
            u.get("sufficient") is not True
            or not _text(u.get("answer"))
            or not _strings(u.get("rubric"))
        ):
            bad("使用缺少答案或评分点")
        start, join, cut, end = (x.get(k) for k in ("start", "join", "cut", "end"))
        times_ok = (
            all(_number(t) for t in (start, join, cut, end)) and 0 <= start <= join < cut < end
        )
        hashes = {}
        if not times_ok:
            bad("母片时间顺序无效")
        else:
            if (x.get("scene") == "S1") != (start < join):
                bad("只有历史缺失类需要中途接入，其他类别必须保留候选窗前缀")
            key = (str(x.get("dataset")), str(x.get("video")))
            if key in decisions:
                bad("同一录像重复计入")
            decisions.add(key)
            use_end = x.get("use_end")
            if not _number(use_end) or not cut <= use_end <= end:
                bad("补全片段的终点无效")
                use_end = end
            for key, duration in [
                ("media", end - start),
                ("prefix_mp4", cut - join),
                ("usage_mp4", use_end - join),
            ]:
                try:
                    fn = x.get(key)
                    if (
                        not _text(fn)
                        or not fn.startswith("media/")
                        or not fn.lower().endswith(".mp4")
                    ):
                        raise ValueError("需要相对路径 media/*.mp4")
                    path = _path(root, fn)
                    if not path.is_relative_to(root / "media"):
                        raise ValueError("文件不在 media 内")
                    hashes[key] = _media(path, duration)
                except (OSError, RuntimeError, ValueError) as e:
                    bad(f"{key} 无效，{e}")
            if hashes.get("prefix_mp4"):
                if hashes["prefix_mp4"] == hashes.get("media"):
                    bad("前缀泄漏完整核验片段")
                if (hashes["prefix_mp4"] == hashes.get("usage_mp4")) != (
                    x.get("origin") == "authored"
                ):
                    bad("文字补全仅复用前缀，实录补全应含新证据")
            try:
                if not _text(x.get("id")) or Path(x["id"]).name != x["id"] or "\\" in x["id"]:
                    raise ValueError("样本编号无效")
                av = _object(_path(root, f"audit/{x['id']}-av.json").read_text(encoding="utf8"))
                if (
                    any(av.get(k) != x.get(k) for k in ("video", "dataset"))
                    or av.get("sha256") != hashes.get("media")
                    or av.get("start_s") != start
                    or not _number(av.get("end_s"))
                    or abs(av["end_s"] - end) > 0.2
                    or not all(
                        _number(av.get(k)) and av[k] > 0 for k in ("audio_samples", "video_frames")
                    )
                    or av.get("near_silent") is not False
                ):
                    bad("原片来源、时间或双轨解码记录不一致")
            except (OSError, RuntimeError, ValueError, TypeError) as e:
                bad(f"原片核验记录不可用，{e}")
        if not isinstance(x.get("evidence"), list) or not x["evidence"]:
            bad("缺少原片证据")
        else:
            events = []
            for e in x["evidence"]:
                if (
                    not isinstance(e, dict)
                    or not _text(e.get("fact"))
                    or e.get("kind") not in ("audio", "video", "both")
                    or not _number(e.get("time"))
                    or (times_ok and not start <= e["time"] <= end)
                ):
                    bad("证据类型、时间或内容无效")
                else:
                    events.append(e)
            if times_ok:
                if not all(
                    any(e["kind"] in (k, "both") for e in events) for k in ("audio", "video")
                ):
                    bad("缺少画面或声音依据")
                prefix = {e["fact"].strip() for e in events if join <= e["time"] < cut}
                if len(prefix) < (2 if x.get("scene") == "S4" else 1):
                    bad("前缀证据不足，冲突类需两条不同线索")
                if not any(
                    e["time"] < join if x.get("scene") == "S1" else e["time"] >= cut for e in events
                ):
                    bad("缺少隐藏历史或后续独立验证")
        if not _strings(x.get("calls"), len(STAGES)):
            bad("缺少完整的调用链")
            continue
        last_pos, last_dt = 0, None
        trace = {}
        for stage, cid in zip(STAGES, x["calls"]):
            r = calls.get(cid)
            if not r or r.get("stage") != stage:
                bad(f"{stage} 调用记录缺失或阶段不匹配")
                continue
            if (
                r.get("status") != 200
                or not _text(r.get("model"))
                or r["model"] != models.get(stage)
            ):
                bad(f"{stage} 请求未成功或模型不匹配")
            batched = r.get("batch") is True
            if batched and stage not in TEXT:
                bad(f"{stage} 音视频阶段不允许批量调用")
            if cid in used and stage != "screen" and not (batched and stage in TEXT):
                bad(f"{stage} 跨样本复用同一调用")
            used.add(cid)
            if not batched and stage != "screen" and r.get("candidate") != x.get("id"):
                bad(f"{stage} 关联了错误的候选")
            if positions[cid] <= last_pos:
                bad(f"{stage} 调用顺序错误")
            last_pos = positions[cid]
            try:
                dt = _call_date(r)
                if last_dt and dt < last_dt:
                    bad(f"{stage} 调用时间早于前一阶段")
                last_dt = dt
            except (ValueError, OverflowError):
                bad(f"{stage} 调用时间无效")
            if not all(_digest(r.get(k)) for k in ("request_sha256", "response_sha256")):
                bad(f"{stage} 请求或响应摘要无效")
            try:
                if not re.fullmatch(r"r[0-9]{4,}-[0-9a-f]{10}", cid):
                    raise ValueError("调用编号异常")
                req = _object(
                    _path(root, "audit/" + cid + "-request.json").read_text(encoding="utf8")
                )
                resp = _path(root, "audit/" + cid + "-response.json").read_bytes()
                canon = json.dumps(
                    [req["model"], req["prompt"], req["media_sha256"]],
                    ensure_ascii=False,
                    sort_keys=True,
                ).encode()
                if (
                    req["media_sha256"] != r.get("media_sha256")
                    or req["model"] != r.get("model")
                    or hashlib.sha256(canon).hexdigest() != r["request_sha256"]
                    or not resp
                    or hashlib.sha256(resp).hexdigest() != r["response_sha256"]
                ):
                    bad(f"{stage} 存档与调用日志不一致")
                if not _text(req["prompt"]) or not _input_matches(stage, req["prompt"], x):
                    bad(f"{stage} 输入有额外提示或与试标题不符")
                if req.get("batch", False) is not batched or r.get("batch", False) is not batched:
                    bad(f"{stage} 批量标记与调用日志不符")
                mapping = None
                if stage == "screen" or batched:
                    mapping = _object(
                        _path(root, "audit/" + cid + "-source_ids.json").read_text(encoding="utf8")
                    )
                answer = parse_response(resp)
                if batched:
                    answer = _batch_result(stage, req["prompt"], answer, x, mapping, trace)
                if stage == "task":
                    trace["task"] = answer
                if stage == "verify":
                    task = _object(req["prompt"].rsplit("\n输入数据\n", 1)[-1])["task"]
                    if {k: v for k, v in task.items() if k != "id"} != trace.get("task"):
                        bad("全片核验输入与冻结的用户委托不同")
                if stage == "inquiry":
                    trace["inquiry"] = answer
                if not _compare(stage, answer, x, mapping):
                    bad(f"{stage} 返回结果与试标内容不符")
            except (
                OSError,
                RuntimeError,
                KeyError,
                ValueError,
                TypeError,
                IndexError,
                OverflowError,
                AttributeError,
            ) as e:
                bad(f"{stage} 缺少可核对的请求或响应存档 {e}")
            if "provider_id" not in r or (
                r["provider_id"] is not None and not _text(r["provider_id"])
            ):
                bad(f"{stage} 服务端请求号字段无效")
            if stage in MEDIA:
                expected = hashes.get(MEDIA[stage])
                if not expected or r.get("media_sha256") != expected:
                    bad(f"{stage} 调用与媒体摘要不匹配")
            elif "media_sha256" not in r or r["media_sha256"] is not None:
                bad(f"{stage} 应仅使用文本")
        if trace_ok and len(errors) == before:
            valid.add(n)
    errors.extend(f"{s} 缺少感知、问询和使用题" for s in SCENES if s not in scenes)
    return errors, valid


def validate(run):
    return _inspect(run)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    defects = validate(parser.parse_args().run)
    if defects:
        for defect in defects:
            print("-", defect)
        raise SystemExit(1)
    print(
        "4×3 题目、调用链和 MP4 双轨结构及文件摘要一致。此检查无法独立证实服务端调用或标注正确性。"
    )
