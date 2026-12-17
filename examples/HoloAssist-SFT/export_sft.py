"""Render single-target SFT examples from local case records. Python 3.10+, no API."""
import json
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent


def text(s):
    return {"type": "text", "text": s}


def av(file):
    # A single container. The loader must decode BOTH tracks.
    return {"type": "video", "path": file, "use_audio": True}


def message(role, content, loss=0):
    return {"role": role, "content": content, "loss": loss}


def make_rows(r):
    p = r["plan"]
    act = r["teacher_2_output"]
    clips = {k: av(v["file"]) for k, v in p["files"].items()}
    a, b = clips["prefix"], clips["supplement"]
    goal = text(act["goal"])
    q = text(act["ask"])
    prefix = message("user", [goal, a])
    value = act["feedback"]["payload"]
    mode = p["mode"]
    if mode == "continuous":
        assert act["feedback"]["format"] == "text"
        response = [text(value)]
        control = [goal, clips["full"]]
    else:
        assert act["feedback"]["format"] == "video" and value == "supplement"
        if mode == "replay":
            response = [text("这是拆盖前的回放。"), b]
            control = [goal, text("拆盖前的回放。"), b, text("第一次试放。"), a]
        else:
            assert mode in ("report", "test")
            response = [b]
            control = [goal, a, b]
    # Do not backpropagate through an earlier assistant question in a USE record.
    rows = [
        [prefix, message("assistant", [q], 1)],
        [prefix, message("assistant", [q]), message("user", response),
         message("assistant", [text(act["final_answer"])], 1)],
        [message("user", control), message("assistant", [text(act["direct_answer"])], 1)],
    ]
    return [{"id": r["sample_keys"][k], "messages": m} for k, m in zip(("ask", "use", "direct"),rows)]


def validate(r, rows, files):
    x = r["teacher_2_output"]
    p = r["plan"]
    groups = [set(x[k]) for k in ("visible_ids", "held_out_ids", "offline_ids")]
    known = {v["id"] for v in r["teacher_1_output"]["facts"]}
    assert set.union(*groups) == known and sum(map(len, groups)) == len(known)
    # The complete coffee clip also establishes continuity via H3.
    direct_ids = known if p["mode"] == "continuous" else groups[0] | groups[1]
    assert groups[1] and groups[1] <= set(x["support_ids"]) <= direct_ids
    assert set(x["feedback"]["support_ids"]) <= groups[1] | groups[2]
    prefix, supplement = [p["files"][n]["range_s"] for n in ("prefix","supplement")]
    assert prefix[0] >= supplement[1] or prefix[1] <= supplement[0]
    for f in r["teacher_1_output"]["facts"]:
        t = f["time_s"]
        if f["id"] in groups[0]:
            assert prefix[0] <= t[0] and t[-1] <= prefix[1]
        if f["id"] in groups[1]:
            assert supplement[0] <= t[0] and t[-1] <= supplement[1]
    assert rows[0]["messages"][0] == rows[1]["messages"][0]
    assert rows[1]["messages"][1]["content"] == rows[0]["messages"][1]["content"]
    assert rows[0]["messages"][0]["content"] == [text(x["goal"]), av(p["files"]["prefix"]["file"])]
    for row in rows:
        msgs = row["messages"]
        assert [m["loss"] for m in msgs] == [0] * (len(msgs)-1) + [1]
        assert msgs[-1]["role"] == "assistant"
        for m in msgs:
            for v in m["content"]:
                if v["type"] == "video":
                    item = files[v["path"]]
                    assert item["audio"]["channels"] > 0 and item["video"]["frames"] > 0
                    assert item["decoded_contiguous"] and v["use_audio"]
                    assert hashlib.sha256((ROOT / v["path"]).read_bytes()).hexdigest() == item["sha256"]
    assert not any("context.mp4" in json.dumps(row) for row in rows)


def main():
    files = json.loads((ROOT / "media_manifest.json").read_text("utf8"))["files"]
    pool, review = [], []
    for file in sorted((ROOT / "records").glob("S?.json")):
        record = json.loads(file.read_text("utf8"))
        rows = make_rows(record)
        validate(record, rows, files)
        (review if record["teacher_2_output"]["status"] == "review" else pool).extend(rows)
    assert (len(pool), len(review)) == (9, 3)
    for name, batch in (("sft_examples.jsonl",pool),("s4_review.jsonl",review)):
        (ROOT / name).write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in batch),encoding="utf8")
        print(name,len(batch))


if __name__ == "__main__":
    main()
