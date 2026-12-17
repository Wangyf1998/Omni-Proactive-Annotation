"""Render a small local review page. Links point to the original pre-cut clips."""

import json
import os
import re
from pathlib import Path
from urllib.parse import quote

from .workflow import encode, write_atomic


def preview(target, root, audit, rows, limit, mode, language="en"):
    lookup = {x["id"]: x for x in audit}
    examples = []
    media = {}
    for row in rows:
        if not row["id"].endswith("/dialogue"):
            continue
        record = lookup[row["group_id"]]
        case = record["candidate"]
        for step in row["trajectory"]:
            av = step["inputs"][0]
            if av["modality"] != "audio_video":
                continue
            file = av["file"]
            path = (root / file).resolve()
            try:
                link = quote(Path(os.path.relpath(path, target.resolve())).as_posix())
            except ValueError:  # Windows drive letters
                link = path.as_uri()
            media[file] = link
        examples.append(
            {
                "scene": case["scene"],
                "video": case["video_id"],
                "status": record["status"],
                "row": row,
                "facts": record["evidence"]["facts"],
                "limits": record["evidence"]["limits"],
            }
        )
        if len(examples) >= limit:
            break
    data = encode({"examples": examples, "media": media, "mode": mode}).replace("<", r"\u003c")
    page = Path(__file__).with_name("timeline.html").read_text("utf-8")
    labels = json.loads(Path(__file__).with_name("ui.json").read_text("utf-8"))
    page = re.sub(r"@@(\w+)@@", lambda m: labels[m[1]][language], page)
    write_atomic(target / "timeline.html", page.replace("__SFT_DATA__", data))
