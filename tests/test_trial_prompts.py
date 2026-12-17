"""Bilingual annotation contracts. These checks never contact a model."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from omni.trial_config import ROLES, Trial, parse
from omni.trial_dialog import prompts
from omni.trial_language import ANCHORS, DEFINITIONS, RETRY, task_prompt
from omni.trial_mining import MIN_SPACE_MS, iter_picks
from tools.package_sft import project_files

ROOT = Path(__file__).resolve().parents[1]


def structure(value):
    if isinstance(value, dict):
        return {key: structure(v) for key, v in value.items()}
    if isinstance(value, list):
        return [structure(v) for v in value]
    return type(value)


class BilingualAnnotation(unittest.TestCase):
    def test_episode_jobs_match_and_freeze_the_existing_task_schema(self):
        base = ROOT / "benchmark/v2"
        en, zh, schema = [
            json.loads((base / name).read_text(encoding="utf-8"))
            for name in ("prompts.en.json", "prompts.json", "episode.schema.json")
        ]
        self.assertEqual(structure(en), structure(zh))
        for jobs in (en, zh):
            self.assertEqual(jobs["version"], "episode.v2")
            self.assertEqual(set(jobs["candidate_miner"]["return"]), {"candidates"})
            result = jobs["task_constructor"]["return"]
            self.assertEqual(set(result["task"]), set(schema["$defs"]["task"]["required"]))
            for stage in ("candidate_miner", "task_constructor"):
                self.assertTrue(jobs[stage]["prompt"].strip())
        self.assertNotRegex(json.dumps(en, ensure_ascii=False), r"[\u4e00-\u9fff]")

    def test_trial_miner_uses_actual_files_without_attaching_video_or_answers(self):
        window = dict(start=0, end=12, events=[[1, 2, "speech", "The display reads E1."]])
        for language in ("en", "zh"):
            folder = ROOT / "omni/trial_prompts" / language
            request = Mock(return_value={"picks": []})
            list(iter_picks("S2", {"w0": window}, request, [], language=language))
            request.assert_called_once()
            role, stage, body, data = request.call_args.args
            self.assertEqual((role, stage), ("miner", "mine"))
            self.assertEqual(set(data), {"scene", "definition", "windows"})
            self.assertEqual(data["definition"], DEFINITIONS[language]["S2"])
            self.assertEqual(data["windows"]["w0"][0]["kind"], "speech")
            template = (folder / "miner.txt").read_text("utf-8").strip()
            self.assertEqual(body, template.replace("{min_space_ms}", str(MIN_SPACE_MS)))
            self.assertIn(str(MIN_SPACE_MS), body)
            gap = task_prompt(language)
            self.assertIn((folder / "task.txt").read_text("utf-8").strip(), gap)
            self.assertTrue(gap.endswith(ANCHORS[language]))
            for key in ("ready_at_end", "insufficient", "first_leak", "truth", "context"):
                self.assertIn(key, gap)
            if language == "en":
                self.assertNotRegex(body + gap + RETRY[language], r"[\u4e00-\u9fff]")
            self.assertTrue(prompts(language)["inquiry"])

    def test_new_trials_choose_english_and_old_run_files_remain_readable(self):
        settings = Trial(dict.fromkeys(ROLES, "demo"), dict.fromkeys(ROLES, "text"),
                         ("S1",), 12, 1)
        text = settings.serialize().replace("language = zh\n", "")
        self.assertEqual(parse(text).language, "zh")
        spec = parse(text, default_language="en")
        self.assertEqual(spec.language, "en")
        self.assertEqual(parse(spec.serialize()), spec)
        with self.assertRaises(ValueError):
            parse(spec.serialize().replace("language = en", "language = invalid"))

    def test_complete_release_contains_each_prompt_set(self):
        included = set(project_files())
        for lang in ("en", "zh"):
            for name in ("miner.txt", "task.txt", "dialog.json"):
                self.assertIn(Path("omni/trial_prompts") / lang / name, included)
            for name in ("miner.txt", "evidence.txt", "interaction.txt"):
                self.assertIn(Path("omni/sft/prompts") / lang / name, included)
        for name in ("prompts.json", "prompts.en.json"):
            self.assertIn(Path("benchmark/v2") / name, included)
