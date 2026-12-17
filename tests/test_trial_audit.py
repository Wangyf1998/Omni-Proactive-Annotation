"""Structural checks only. No network, providers, credentials or real clips."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from omni.trial_audit import audit, render_all


class ReportAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.requests = self.root/"requests"
        self.requests.mkdir()
        summary = dict(attempts=1, previous=0, overall=1, limit=3, passed=0, screened_windows={"S1":2},
                       attempted_candidates={"S1":2})
        candidates = [dict(scene="S1", attempt_number=i, event_group_id=f"fake-{i}", video=str(i),
                           stage="gap", dataset="synthetic", status="rejected", message="fixture", attempt_calls=1)
                      for i in [1,2]]
        self.data = dict(summary=summary, human_review=False, models={"constructor":"stub"},
                         items=[dict(candidates[0],attempts=candidates,scene_calls=1)])
        (self.root/"summary.json").write_text(json.dumps(summary))
        (self.root/"annotations.json").write_text(json.dumps(self.data))
        (self.requests/"001-result.json").write_text(json.dumps(dict(status=200,parsed={"ok":True})))

    def check(self, extra):
        inp=dict(scene="S1",definition="d",evidence=[],duration=10,**extra)
        req=dict(scene="S1",step="gap",model="stub",role="constructor",event_group_id="fake-1",
                 prompt="rule\n输入数据\n"+json.dumps(inp))
        (self.requests/"001-request.json").write_text(json.dumps(req))
        with patch("omni.trial_audit.find_ffmpeg",return_value="ff"):
            return audit(self.root)

    def test_report_all_rejected_attempts(self):
        report=self.check({})
        self.assertEqual(report["issues"],{})
        render_all(self.root,report)
        self.assertEqual((self.root/"all-attempts.html").read_text(encoding="utf-8").count("<article hidden>"),2)

    def test_unexpected_original_index(self):
        report=self.check(dict(events=[]))
        self.assertEqual(report["issues"]["raw_index_in_gap"],1)
