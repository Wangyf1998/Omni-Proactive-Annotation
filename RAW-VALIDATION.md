# Raw SFT pipeline verification

## Included reports

The full offline suite passed 223 tests, including 30 S4 collection tests, 27 SFT tests, 96 Benchmark trial tests and 21 benchmark evaluation tests. The [test record](reports/offline-tests.json) lists individual cases, dependency versions and the command used. Thirteen additional checks cover episode.v2 annotation rules. The [benchmark preflight](reports/eval-pilot-check.json) covers 19 questions. The tests use intercepted model responses. Live model quality was outside the scope of this run.

The [S4 collection report](reports/s4-offline.json) records three physically cropped proposals from four HoloAssist excerpts, one readback and two control actuations. The candidate count measures rule retrieval only. A separate test exercises both channels with synthetic test media and intercepted ASR, TTS and Chat Completions responses. It checks the blind observer's inputs, the two P decisions and the I/U drafts. No external model requests were sent.

The English and Chinese Benchmark pilots were exercised from mining through paired responses with synthetic provider replies. Both followed the same 13-request test trajectory. The tests also read both generations of audit logs, verify that the gap constructor receives no raw candidate index and check that the two v2 job sheets match the task schema. The SFT tests cover spoken readbacks, device responses, dense event tables and rejection of isolated noise, questions and intervening repairs.

| Check | Result | Data |
|---|---|---|
| Three annotation sources | 2,298 recordings, 6,272 rule proposals | [Index summary](reports/index_summary.json) |
| Real excerpts from five recordings | 9 prepared candidates | [Preparation summary](reports/prepare_summary.json) |
| Bundled HoloAssist excerpts | 4 prepared candidates across S1 to S4 | [Smoke test](reports/smoke_summary.json) |
| English manual replay | 12 main windows and 4 review windows | [Report](reports/replay/README.md) · [Timeline](reports/replay/timeline.html) |
| Chinese manual replay | 12 main windows and 4 review windows | [Report](reports/zh/replay/README.md) · [Timeline](reports/zh/replay/timeline.html) |

## Corpus indexing

The offline index run used the original annotation files listed below with the default limit of two proposals per scene and recording. It used annotation directories alone. `with_media` is therefore zero in that index. This measures rule retrieval only. No model reviewed these 6,272 proposals.

| Annotation source | Recording IDs | S1 history | S2 view | S3 check | S4 conflict | Proposals |
|---|---:|---:|---:|---:|---:|---:|
| HoloAssist | 1,758 | 3,440 | 28 | 1,275 | 273 | 5,016 |
| HD-EPIC | 156 | 307 | 150 | 227 | 0 | 684 |
| CaptainCook4D | 384 | 491 | 0 | 81 | 0 | 572 |
| **Total** | **2,298** | **4,238** | **178** | **1,583** | **273** | **6,272** |

The new rules nominated 3 possible spontaneous readbacks (`operator_readback`) and 36 operations near a potential response (`check_with_response`). Counts appear under `by_rule` in the index. The pool grew by nine relative to the earlier 6,263-proposal run. A rule may replace or reclassify a previous candidate within the same recording. These figures do not measure confirmed sound attribution, successful questions or training yield.

Inputs were `holo-all-ranges.json`, `HD_EPIC_Narrations.pkl`, `HD_EPIC_Sounds.csv`, `complete_recipes.json` and `complete_step_annotations.json`. The S4 rule looks for competing speech claims. Its coverage depends on access to dialogue annotations. A zero in this table indicates no match under the current rules.

## Real media checks

A separate local run supplied excerpts from five recordings with their original time offsets. Nine proposals passed FFmpeg rendering and audio and video duration checks, with five from HoloAssist, three from HD-EPIC and one from CaptainCook4D. The counts by scene were 5, 1, 2 and 1. This small test checks that the adapters locate usable media. It provides no estimate of corpus-level acceptance.

The portable package includes four HoloAssist source examples. To exercise the raw path without inference, run the following in a fresh output directory after installing the [dependencies](README.md).

```sh
python tools/raw_example.py
python -m omni.sft raw --dataset-root runs/raw-source-example --prepare-only --limit 4 --out runs/smoke
python -m unittest discover -s tests -p "test_sft*.py"
```

The preparation command should report one prepared case per scene and zero requests. The automatic source intervals can differ from the manual examples. The S2 prefix ends before the recorded instructor question. The S4 prefix contains the disagreement and the supplement comes from an earlier part of the same recording.

## What the end-to-end test covers

The test in [test_sft_raw.py](tests/test_sft_raw.py) intercepts all inference requests and returns controlled responses. Real MP4 files go through retrieval, trimming, evidence isolation, timing and export. The expected result is 12 main windows and 4 review windows. The review windows correspond to the S4 historical replay. The second run must reuse all nine cached responses. The separate offline replay command reads the manual demonstrations directly.

No live endpoint was used in these checks. To evaluate a deployment, run `raw` on your own recordings with `--limit 4 --max-calls 9` and a new output directory. Inspect `summary.json`, the rendered clips in `timeline.html` and any rejection reasons in `audit.jsonl`. The semantic selector may reject a proposed scene and either model can return `insufficient`. The pilot has no guaranteed sample yield.
