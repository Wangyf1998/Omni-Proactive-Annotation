"""Prepare a small local source tree from the included original HoloAssist event excerpts."""

import argparse
import json
import os
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("examples/HoloAssist-SFT"))
    parser.add_argument("--out", type=Path, default=Path("runs/raw-source-example"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sessions = []
    for n in range(1, 5):
        item = json.loads((args.source / "records" / f"S{n}.json").read_text("utf8"))
        sessions.append({"video_name": item["video_id"], "events": item["source_events"]})
        for clip in item["teacher_1_input"]["clips"]:
            src = (args.source / clip["file"]).resolve()
            if not src.is_relative_to(args.source.resolve()) or src.suffix.lower() != ".mp4":
                raise ValueError("Unexpected source media path")
            name = f"{item['video_id']}--{clip['source_start_s']}--{clip['source_end_s']}.mp4"
            dest = args.out / name
            if dest.parent.resolve() != args.out.resolve():
                raise ValueError("Invalid video ID")
            if not dest.exists():
                try:
                    os.link(src, dest)
                except OSError:
                    shutil.copyfile(src, dest)
    path = args.out / "holo-all-ranges.json"
    if path.exists() and json.loads(path.read_text("utf8")) != sessions:
        raise ValueError("Choose an empty example directory")
    path.write_text(json.dumps(sessions, ensure_ascii=False), encoding="utf8")
    shutil.copyfile(args.source / "CDLA-Permissive-2.0.txt", args.out / "CDLA-Permissive-2.0.txt")
    print(
        f"Wrote {len(sessions)} partial source sessions under {args.out}. No reference interaction was copied."
    )


if __name__ == "__main__":
    main()
