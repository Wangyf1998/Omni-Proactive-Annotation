"""Synthetic trajectories and placeholder container headers. No external I/O."""

import base64
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from omni.trial_report import SCRIPT, render


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = dict(
            summary=dict(passed=0, previous=20, attempts=3, overall=23, limit=24),
            models={"miner": "fixture"}, items=[],
        )

    def preview(self, *items):
        self.data["items"] = items
        p = self.root / "annotations.json"
        p.write_text(json.dumps(self.data), encoding="utf-8")
        out = render(self.root)
        self.assertEqual(out, self.root / "preview.html")
        html = out.read_text(encoding="utf-8")
        self.assertNotIn('src="http', html)
        self.assertIn("default-src 'none'", html)
        return html

    def test_empty_or_all_incomplete(self):
        self.assertIn("未生成场景记录", self.preview())
        attack = '</summary><script>alert(1)</script>'
        html = self.preview(
            dict(scene="S1", status="error", stage="mine", message=attack),
            dict(scene="S2", status="rejected", stage="gap", media="missing.mp4"),
            dict(scene="S3", status="control", stage="perception",
                 p=dict(answer="WAIT", reason="检查进行中")),
            dict(scene="S4", status="review", stage="choice_check",
                 checks={"flags": ["inquiry_disagreement"]}),
        )
        for label in ("运行失败", "已淘汰", "对照样本", "存在争议", "检查进行中", "盲选与拟题存在分歧"):
            self.assertIn(label, html)
        self.assertNotIn(attack, html)
        self.assertEqual(html.count("<article hidden>"), 4)
        self.assertNotIn("<video", html)
        self.assertNotIn("参考答复", html)

    def test_demo_scene(self):
        self.data["summary"]["passed"] = 1
        for clip in ("source", "prefix"):
            raw = b"\x00\x00\x00\x20ftypisom" + clip.encode()
            (self.root / (clip + ".mp4")).write_bytes(raw)
        html = self.preview(dict(
            scene="S1", status="pending", stage="complete", goal="合成委托",
            media="source.mp4", prefix_mp4="prefix.mp4", start=20,
            visible_history={"visual": {"facts": ["<svg/onload=alert()>"]}, "audio": {}},
            timeline=dict(join=22, cut=24, trigger=None, available=None),
            evidence=[dict(id="v1", start=21, end=21.2, evidence_ready=21.1, fact="合成依据")],
            p=dict(answer="ASK", reason="不足"), i=dict(options=list("甲乙丙丁"), correct=2),
            feedback="模拟回复", feedback_type="authored_from_evidence", support=["v1"],
            u=dict(answer="合成交付", rubric=["评分点一"]), alternative=dict(feedback="不同事例"),
        ))
        self.assertIn(base64.b64encode(raw).decode(), html)
        self.assertIn('data-t="1.000000"', html)
        self.assertIn('data-t="4.000000"', html)
        self.assertNotIn("<svg", html)
        self.assertEqual(html.count("<video"), 2)
        for label in ("C　丙", "合成依据", "评分点一", "不同事例", "依据原片重构", "合成交付"):
            self.assertIn(label, html)

    def test_unsafe_media(self):
        with self.assertRaises(ValueError):
            self.preview(dict(scene="S3", status="error", stage="cut", media="../bad.mp4"))

    @unittest.skipUnless(shutil.which("node"), "Node required for JS syntax only")
    def test_js(self):
        code = SCRIPT.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "--check", "-"], input=code.encode(), check=True, timeout=15)
