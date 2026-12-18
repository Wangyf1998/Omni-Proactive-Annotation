"""Build a portable handoff with the complete repository and offline reports."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEDIA = Path("examples/HoloAssist-SFT")
# Explicitly include public configuration. Never archive a local override or the runs tree.
FILES = (
    ".gitattributes",
    ".gitignore",
    "ruff.toml",
    "README.md",
    "EVALUATION.md",
    "eval.example.ini",
    "reports/eval-pilot-check.json",
    "START-HERE.md",
    "SFT.md",
    "S4.md",
    "s4.example.ini",
    "reports/s4-offline.json",
    "RAW-VALIDATION.md",
    "requirements.txt",
    "requirements-sft.txt",
    "sft.example.ini",
    "config.json",
    "models.ini",
    "models.g35.ini",
    "plans/omni-1216b.json",
    "plans/rl-piu/README.md",
    "plans/rl-piu/jobs.en.json",
    "plans/rl-piu/r089.json",
    "plans/rl-piu/replay.py",
    "plans/rl-piu/test_replay.py",
    "omni/sft/holo_en.json",
    "omni/sft/ui.json",
    "omni/sft/timeline.html",
    "tools/pipeline.css",
    "tools/pipeline.js",
    "tools/holo_demo/README.md",
    "tools/holo_demo/items.json",
    "tools/holo_demo/page.html",
    "tools/holo_demo/page.js",
    "tools/holo_demo/page.css",
    "reports/index_summary.json",
    "reports/prepare_summary.json",
    "reports/smoke_summary.json",
    "reports/offline-tests.json",
)
REPLAY = (
    "README.md",
    "timeline.html",
    "summary.json",
    "audit.jsonl",
    "scripts.jsonl",
    "instances.jsonl",
    "review.jsonl",
    "review_instances.jsonl",
)
DEMO = (
    "CDLA-Permissive-2.0.txt",
    "README.md",
    "四例与完整提示词.md",
    "index.html",
    "export_sft.py",
    "prepare_media.py",
    "media_manifest.json",
    "s4_review.jsonl",
    "sft_examples.jsonl",
    "prompts/01-Omni.txt",
    "prompts/02-LLM.txt",
)


def project_files():
    yield from map(Path, FILES)
    for directory in (
        "omni",
        "omni/eval",
        "omni/s4",
        "omni/sft",
        "omni/sft/raw",
        "tests",
        "tools",
        "tools/holo_demo",
    ):
        for path in sorted((ROOT / directory).glob("*.py")):
            if directory == "tests" and path.name.startswith("test_rl"):
                continue  # Unreleased RL prototypes are outside this Benchmark/SFT handoff.
            yield path.relative_to(ROOT)
    spec = Path("benchmark/v2")
    for name in (
        "derive.py",
        "selfcheck.py",
        "标注规范.md",
        "README.md",
        "episode.schema.json",
        "prompts.json",
        "prompts.en.json",
        "examples/S1-coffee.json",
        "examples/S2-scale.json",
        "examples/S3-lid.json",
        "examples/S4-count.json",
        "preview/inputs.json",
        "preview/private_keys.json",
        "preview/private_media_plan.json",
        "preview/report.json",
    ):
        yield spec / name
    pilot = Path("examples/eval-pilot")
    for name in (
        "CDLA-Permissive-2.0.txt",
        "inputs.json",
        "private_keys.json",
        "media/checksums.json",
        "README.md",
    ):
        yield pilot / name
    for name, sha in json.loads((ROOT / pilot / "media/checksums.json").read_text("utf8")).items():
        if name != sha[:20] + ".mp4" or Path(name).name != name:
            raise ValueError("unrecognized pilot clip")
        clip = pilot / "media" / name
        if hashlib.sha256((ROOT / clip).read_bytes()).hexdigest() != sha:
            raise ValueError("pilot checksum mismatch")
        yield clip
    for lang in ("en", "zh"):
        yield Path("omni/s4/prompts") / f"{lang}.json"
        for name in ("miner.txt", "task.txt", "dialog.json"):
            yield Path("omni/trial_prompts") / lang / name
        for role in ("miner", "evidence", "interaction"):
            yield Path("omni/sft/prompts") / lang / f"{role}.txt"
    for directory in ("reports/replay", "reports/zh/replay"):
        for name in REPLAY:
            yield Path(directory) / name


def demo_files(source):
    manifest = json.loads((source / "media_manifest.json").read_text("utf-8"))["files"]
    names = set(DEMO)
    media = set()
    for number in range(1, 5):
        name = f"records/S{number}.json"
        record = json.loads((source / name).read_text("utf-8-sig"))
        names.update((name, f"prompts/S{number}-1.json", f"prompts/S{number}-2.json"))
        media.update(info["file"] for info in record["plan"]["files"].values())
    if len(media) != 13 or media != {name for name in manifest if name.endswith(".mp4")}:
        raise ValueError("demo records and media manifest disagree")
    for name, metadata in manifest.items():
        path = Path(name)
        if path.parent != Path("media") or path.suffix not in (".mp4", ".jpg"):
            raise ValueError("unexpected path in demo")
        clip = (source / path).resolve()
        if not clip.is_relative_to(source / "media"):
            raise ValueError("unexpected media destination")
        if hashlib.sha256(clip.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError(f"media checksum mismatch for {name}")
        names.add(name)
    return sorted(names)


def build(source, out):
    source = source.resolve()
    files = {name: ROOT for name in project_files()}
    files.update({MEDIA / name: source for name in demo_files(source)})
    paths = {}
    for name, directory in files.items():
        relative = name.relative_to(MEDIA) if name.is_relative_to(MEDIA) else name
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or path == out.resolve():
            raise ValueError(f"invalid or missing release file {name}")
        paths[name] = path
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in paths.items():
            method = zipfile.ZIP_STORED if name.suffix in (".mp4", ".jpg") else zipfile.ZIP_DEFLATED
            archive.write(path, name, compress_type=method)
    print(f"{out} ({len(paths)} files, {out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / MEDIA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.out)
