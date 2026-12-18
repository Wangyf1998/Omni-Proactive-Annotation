# Omni-Proactive · Benchmark annotation and streaming SFT

**RL data collection.** The [PIU collection plan](plans/rl-piu/README.md) includes [English annotation worksheets](plans/rl-piu/jobs.en.json) and a reproducible HoloAssist reference rollout. The example uses simulated feedback and does not train a policy.

Both pipelines use the same four situations (missing history, limited view, physical checks and conflicting information). Benchmark items test perception, inquiry and utilization. A recorded remark, a visible change or a device sound can establish a fact in any of these situations. No separate audio category or minimum audio quota is required.

| Goal | Where to start | English | 中文 |
|---|---|---|---|
| Collect S4 Benchmark conflicts from recorded checks | [Run and audit S4](S4.md) · [API configuration](s4.example.ini) | [Prompts](omni/s4/prompts/en.json) | [提示词](omni/s4/prompts/zh.json) |
| Select Benchmark events and freeze the user request for independent annotation | [Episode v2 guide](benchmark/v2/README.md) | [Job sheets](benchmark/v2/prompts.en.json) | [标注作业单](benchmark/v2/prompts.json) |
| Run the isolated Benchmark pilot on an existing pool | [Pilot instructions](#benchmark-pilot) | [Miner](omni/trial_prompts/en/miner.txt) · [Task](omni/trial_prompts/en/task.txt) · [Dialogue](omni/trial_prompts/en/dialog.json) | [候选](omni/trial_prompts/zh/miner.txt) · [任务](omni/trial_prompts/zh/task.txt) · [交互](omni/trial_prompts/zh/dialog.json) |
| Mine local recordings and export SFT windows | [Raw workflow](#start-here) | [Miner](omni/sft/prompts/en/miner.txt) · [Evidence](omni/sft/prompts/en/evidence.txt) · [Task](omni/sft/prompts/en/interaction.txt) | [候选](omni/sft/prompts/zh/miner.txt) · [证据](omni/sft/prompts/zh/evidence.txt) · [任务](omni/sft/prompts/zh/interaction.txt) |

**S4 Benchmark collection** starts from a real recount, inspection or other independent check. On the collection server, install FFmpeg and the packages in `requirements-sft.txt`. Indexing is offline. Before the second command, [start the speech services and check a round trip](#s4-speech-services), then set the two remaining model IDs in `s4.local.ini`.

~~~sh
python -m omni.s4 --dataset-root /data/ego --index-only --out runs/s4-index
python -m omni.s4 --candidates runs/s4-index/candidates.jsonl --config s4.local.ini --channel both --limit 1 --max-calls 10 --out runs/s4-pilot
~~~

One fallible source observation and one authored statement must disagree about the same fact. The second statement can be spoken by a preset TTS voice or delivered as a premise in the question. The collector checks the rendered speech with ASR, then asks a fresh observer to locate both claims before it releases the recorded verification. All P/I/U outputs require independent review. [Protocol and commands](S4.md) · [Offline verification](reports/s4-offline.json). The previous natural-conflict trial and raw SFT entry points retain their own rules.

**Example.** The user asks for a record of how the two controls performed. The recording shows the down button being pressed and the motor responding. If the up button is still untested and no check is underway, the assistant can ask the operator to try just that button. The view identifies the button. Its associated sound can establish how long the motor ran. If the response could have come from another machine, leave the result unresolved. Keep the original audio throughout.

For **benchmark evaluation**, start with the [evaluation guide](EVALUATION.md) and [model profiles](eval.example.ini). Use `python -m omni.eval` for the independent perception, inquiry and utilization tasks. The SFT workflow below has separate configuration.

[从这里开始 · 使用说明、配置与测试报告](START-HERE.md) · [Offline checks](RAW-VALIDATION.md) · [English replay](reports/replay/timeline.html) · [中文回放](reports/zh/replay/timeline.html)

Use `python -m omni.sft raw` to mine local **HoloAssist, HD-EPIC and CaptainCook4D** recordings. It runs proposal retrieval, batched semantic selection, FFmpeg cuts, audiovisual grounding, interaction construction, evidence isolation, response timing and SFT export. English is the default. [中文运行说明](SFT.md) includes the same entry point.

## S4 speech services

Use [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) to transcribe the two original clips separately and check the synthesized report after rendering. Use [Qwen3-TTS CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) to speak only the conflicting report. The neutral user request stays in text. The `query` channel skips both services.

| [s4.example.ini](s4.example.ini) | Served model ID | Local endpoint | Request and response |
|---|---|---|---|
| `[asr]` | `openai/whisper-large-v3` | `POST http://127.0.0.1:8002/v1/audio/transcriptions` | Multipart `file`, `model`, `language=en`, `response_format=json`. Read the JSON `text` field. |
| `[tts]` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `POST http://127.0.0.1:8003/v1/audio/speech` | JSON `input`, `model`, `voice=aiden`, `response_format=wav`. Save the non-streaming PCM WAV. |

### Install on the GPU server

The following Bash example uses Linux, Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/) and an NVIDIA driver compatible with CUDA 13.0. Run from the repository root. Keep the two servers in separate environments from the collector. The examples follow the [vLLM audio API](https://docs.vllm.ai/en/stable/serving/online_serving/speech_to_text/), the [vLLM-Omni wheel installation guide](https://docs.vllm.ai/projects/vllm-omni/en/stable/getting_started/installation/gpu/) and the [0.32.0 TTS recipe](https://docs.vllm.ai/projects/vllm-omni/en/v0.32.0/serving/speech_api/). For another CUDA version, choose a compatible wheel pair before installing.

```bash
uv venv --python 3.12 .venv-asr
uv pip install --python .venv-asr/bin/python 'vllm[audio]==0.32.0' --torch-backend=cu130
uv venv --python 3.12 .venv-tts
uv pip install --python .venv-tts/bin/python 'vllm==0.32.0' --torch-backend=cu130
uv pip install --python .venv-tts/bin/python 'vllm-omni==0.32.0'
```

### Start both servers

In terminal 1, start Whisper. Adjust the example GPU indices to your allocation. These commands bind to loopback on the collection host.

```bash
source .venv-asr/bin/activate
CUDA_VISIBLE_DEVICES=0 vllm serve openai/whisper-large-v3 \
  --host 127.0.0.1 --port 8002
```

In terminal 2, locate the TTS deployment file in the installed package. The launch flag `--trust-remote-code` permits model code to run, so use a trusted checkpoint.

```bash
source .venv-tts/bin/activate
TTS_CONFIG=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm_omni").origin).parent / "deploy" / "qwen3_tts.yaml")')
test -f "$TTS_CONFIG" || { echo "Missing $TTS_CONFIG" >&2; exit 1; }
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --omni --host 127.0.0.1 --port 8003 --deploy-config "$TTS_CONFIG" \
  --trust-remote-code --enforce-eager
```

### Call TTS and ASR with the collector

In terminal 3 use the collector environment with FFmpeg and `requirements-sft.txt` installed. If you already have `s4.local.ini`, merge the two speech sections from [s4.example.ini](s4.example.ini) before the test. The command below preserves existing files.

Once both servers are ready, run this two-request smoke test. It synthesizes a short English report, converts it to 16 kHz mono and checks the recognized number against the original sentence using the [same client](omni/s4/speech.py) as collection. It uses no dataset recordings. These two requests are separate from any later batch budget.

```bash
test -f s4.local.ini || cp s4.example.ini s4.local.ini
python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from omni.s4.media import wav_for
from omni.s4.speech import Speech, verify_readback

calls = []
client = Speech(Path("s4.local.ini"), calls.append)
client.validate()
Path("runs").mkdir(exist_ok=True)
out = Path(mkdtemp(prefix="speech-check-", dir="runs"))
report = "I counted twelve items in this box."
client.synthesize(report, out / "report.wav")
wav_for(out / "report.wav", out / "asr.wav", "ffmpeg")
heard = client.transcribe(out / "asr.wav")
print(out, calls, heard)
verify_readback(report, heard)
print("Readback passed")
PY
```

Listen to `report.wav` if the check fails. Whisper uses `language = en` for both source audio and readback. Clear it for mixed languages. The TTS server detects the text language and uses the English preset `aiden` by default in our configuration. You can select `ryan` in `[tts]`. Use a base URL ending in `/v1` for each service. For a separate host use HTTPS or an SSH tunnel. When authentication is required, put the environment variable name in `api_key_env` and export the credential in the collector shell.

For a full [S4 run](S4.md), fill `[evidence]` and `[interaction]` in the local copy. The `speech` channel uses up to eight requests per candidate, including three Whisper calls and one Qwen3-TTS call. The `both` channel shares the original transcriptions and needs at most ten requests total per candidate.

~~~sh
python -m omni.s4 --dataset-root /data/ego --channel speech \
  --config s4.local.ini --limit 1 --max-calls 8 --out runs/s4-speech
~~~

## Start here

Give Codex the root directory or directories, two served model IDs, the two OpenAI-compatible base URLs, and the names of existing key environment variables if authentication is needed. The two endpoints may be on the same gateway. The client requires Python 3.10+, FFmpeg with H.264 and AAC, and the packages below. It does not download private datasets or start model servers.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-sft.txt
ffmpeg -version
python -m omni.sft raw --dataset-root /data/ego \
  --evidence-model tencent/WeMM-Video-35BA3B --evidence-base-url http://127.0.0.1:8000/v1 \
  --interaction-model deepseek-ai/DeepSeek-V4.1-Flash-1214 --interaction-base-url http://127.0.0.1:8001/v1
```

The example names are already configured in [sft.example.ini](sft.example.ini). For running services with those names and ports, `python -m omni.sft raw --dataset-root /data/ego` is sufficient. For a gateway or custom names, see [endpoint settings](#choose-the-two-endpoints). The WeMM backend requires its matching runtime patch. For an alias such as `video-teacher`, specify `--evidence-media-format video_url+wemm` or the appropriate compatible format.

**Request volume** depends on the candidate pool. Unrestricted `raw` processes all selected candidates. With N proposed events, default batches of eight and no cache hits, the upper bound is `ceil(N/8) + 2*N` requests. Rejections cost less. A first trial with `--limit 4 --max-calls 9` allows one selection call and four complete annotations. `--max-calls` covers all workers, all three roles, and failed HTTP attempts in the current process. It is independent of the older benchmark ledger.

A reusable instruction for Codex follows.

> Read the raw workflow in README.md. Use my local dataset roots and the two specified running inference endpoints. Run the offline index first. Check the matched recordings and the S1 to S4 distribution. Then run the English raw workflow using my request budget, if specified. Report candidate counts, filtered items, review items, failures and actual generated windows by source and scene. Preserve the audit, media, preview and run README. Never substitute the four manual replay fixtures for real collection.

## Local dataset layouts

Provide unpacked recordings and annotations. One shared parent works, as do separate directories via `--dataset-root /data/holo /data/hd-epic /data/cook`. The flag may be repeated, including for a distinct annotation tree. The program recursively indexes paths, matches recording IDs and reads local files. Use one release per annotation family. Avoid pointing at unrelated experiment directories or multiple copies of a release.

| Dataset | Source annotations | Expected recording |
|---|---|---|
| [HoloAssist](https://github.com/holoAssist/holoassist.github.io/blob/main/data_links/README.md) | The v1.1 JSON list with `video_name` and `events`, e.g. `holo-all-ranges.json`. Uses conversation, speaker purpose, fine actions and error hints. | `<video_name>/Export_py/Video_pitchshift.mp4` preferred, then `Video_compress.mp4`, or `<video_name>.mp4` |
| [HD-EPIC](https://github.com/hd-epic/hd-epic-annotations) | `HD_EPIC_Narrations.pkl` or `HD_EPIC_Narrations.csv`. Optional `complete_recipes.json` and `HD_EPIC_Sounds.csv` add ingredient and sound anchors. | `Videos/<participant_id>/<video_id>.mp4` |
| [CaptainCook4D](https://github.com/CaptainCook4D/annotations) | `complete_step_annotations.json`. Uses each recording's step intervals, descriptions and error flags. Missing and reversed timestamps are skipped. | [GoPro layout](https://github.com/CaptainCook4D/downloader) with `gopro/resolution_360p/<recording_id>_360p.mp4` or `gopro/resolution_4k/<recording_id>_4K.mp4`, or `<recording_id>.mp4` |

HD-EPIC uses a non-executing reader for the verified v1 narration file. The known SHA-256 is `4b4aebaaa5a37da4dd780e8800000a34616c10dc69a148ddf255e9e519063212`. For another release provide the CSV columns `unique_narration_id,video_id,narration,start_timestamp,end_timestamp` with times in seconds. The CSV takes precedence. Require original embedded audio with the video. Unextracted archives and separate audio stores such as HDF5 are outside this loader. For already sliced source media, the optional name `<video_id>--<source_start_s>--<source_end_s>.mp4` carries the original clock. A later clip may draw on an earlier excerpt in replay mode.

## Retrieval and annotation

1. Parse original intervals, skip invalid times and rank local event chains. By default retain at most two proposals per recording and scene, separated by at least eight seconds at their proposed cuts. Interleave scenes, then datasets. Use `--per-video`, `--scenes S1 S3`, `--dataset holoassist` or `--limit` to change the pool. The other dataset selectors are `hd_epic` and `captaincook4d`.
2. The **miner** reuses the interaction endpoint. It sees batched source events and provisional ranges. Its only allowed output is a subset of the proposed IDs. `--miner-batch` changes batch size. `--selection rules` bypasses only this semantic pass.
3. FFmpeg decodes and re-encodes the context clips. The **evidence** agent grounds visible facts, speech, environmental sound and first usable timestamps. A recording without both tracks cannot enter training.
4. The **interaction** agent selects the anchors, held-out facts and recovery evidence and writes the English request, question, feedback and delivery. The software narrows the proposed windows using cited facts and renders separate AV files. Final crops must retain the cited evidence. The context clip is reserved for annotation.
5. Python aligns speech decisions on the input clock, then emits matched response, silence, use and direct-answer windows. The contextual recording and audit stay out of training inputs.

| Scene | Retrieval cue | Evidence isolation and restoration |
|---|---|---|
| S1 | A state-changing action followed by concealment or a later dependency | Join after the earlier fact. Restore by a grounded factual report. Use a continuous full-history control. |
| S2 | A requested or spontaneous readback, or a reveal of an unavailable attribute | Stop before the request or reveal. Recover the actual readback or view, excluding the instructor's original request. |
| S3 | A physical check, measurement or operation with a nearby device response or operator report | Isolate the test and its result. Confirm that the response belongs to the operation. Reject an uninformative press or an intervening repair. |
| S4 | Conflicting statements and independent verification | Preserve both claims before the cut. Use `recheck` for a later check, or `replay` for earlier reference footage. The historical fallback always goes to review. |

All four rules search the available evidence. A dataset may have no usable example of a given scene. Error labels alone cannot establish a conflict. The rule counts are hypotheses and do not estimate annotation accuracy.

In `index.jsonl`, `operator_readback` marks a possible S2 disclosure. `check_with_response` marks an S3 operation and nearby response. In dense windows, the miner keeps anchors and nearby speech, action and sound cues within its existing event limits. A missing sound label says nothing about the audio. The evidence step must verify the recording and the interaction step must check everything already known before asking. Do not simulate lost audio or insert the answer into the request or a video caption. If the evidence already settles the task, skip that ASK proposal. Preserve direct-answer controls for accepted events.

Review the rule counts in `index_summary.json` under `by_rule`. The number of proposals can change. The SFT request bound per proposal is unchanged. Prompt content participates in cache keys. To compare with an earlier collection, choose a new `--out` directory and keep the same model settings and source recordings.

## Inspect a batch without model calls

See the [verification report](RAW-VALIDATION.md) for raw annotation counts, coverage by source, real clip checks and the boundaries of the mocked inference test.

```sh
# Inspect a proposed pool, even when only source annotations are present.
python -m omni.sft raw --dataset-root /data/ego --index-only --out runs/index

# Crop real candidate media with the rules only. No requests to either service.
python -m omni.sft raw --dataset-root /data/ego --prepare-only --limit 12 --out runs/cuts

# Exercise the same retrieval and cutting path with the bundled HoloAssist excerpts.
python tools/raw_example.py
python -m omni.sft raw --dataset-root runs/raw-source-example --prepare-only --limit 4 --out runs/smoke
```

The sample builder uses only original event excerpts and the input clip offsets. The files are partial recordings, so automatic boundaries may differ from the four hand-authored demonstrations. No reference dialogues, candidate assignments or target answers are passed to the raw workflow.

`--index-only` includes unmatched recordings in the proposal count. Normal collection and `--prepare-only` only consider matched video sources. `index_summary.json`, `index.jsonl` and `missing_media.jsonl` describe the pool before `--limit`. `--prepare-only` produces `prepare_summary.json`, `prepare_audit.jsonl`, `media/` and `candidates.jsonl`. You can use that directory as the media root for the independent `run` command. For final evidence-based recutting use the full `raw` command directly.

## Results, restart and quality checks

The default production directory is `runs/raw/`. Open its generated `README.md`, `summary.json` and `timeline.html`. `summary.json` groups outcomes by dataset and scene and reports actual calls, cache hits, and jobs left unstarted. `audit.jsonl` includes proposal ranges, decisions, filtered cases and errors. `candidates.jsonl` contains reusable final records. `scripts.jsonl` and `instances.jsonl` are the main outputs. Keep `review*.jsonl` separate. Read relative video paths against the run directory and keep the original `split_group` together when splitting data.

Use the same output path, inputs, batch ordering and models to resume. Cached evidence, interaction, selection and intact media cuts are reused. Previously completed stages can be reused even after a partial failure. Failed network calls are never retried automatically. The budget is per process. A new run in the same output directory replaces the reports and retains the cache. Use a separate directory per experiment and do not run two processes concurrently into the same directory. Run the client near the data, tune `--workers` for FFmpeg and gateway capacity, and plan disk space for context and final clips. The default is two workers. Production collection can use a larger request budget than the four-example command below.

The separate `collect` command stays available for the original four pre-cut cases. It has its own default cap of eight requests. `replay` needs no model and does not count as a production run.

## Choose the two endpoints

Use the IDs actually registered on the inference servers. The supplied [sft.example.ini](sft.example.ini) points at the recommended models on ports 8000 and 8001 of the **machine running the client**. Override only the fields that differ. The same settings apply to `raw`, `check`, `run` and `collect`.

```sh
export SFT_EVIDENCE_MODEL=tencent/WeMM-Video-35BA3B
export SFT_EVIDENCE_BASE_URL=http://127.0.0.1:8000/v1
export SFT_INTERACTION_MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1214
export SFT_INTERACTION_BASE_URL=http://127.0.0.1:8001/v1
python -m omni.sft raw --dataset-root /data/ego --out runs/pilot --limit 4 --max-calls 9
```

For a gateway set its HTTPS base URL and give the **name** of an existing environment variable, for example `SFT_EVIDENCE_API_KEY_ENV=MY_AV_KEY` or `SFT_INTERACTION_API_KEY_ENV=MY_TEXT_KEY`. These two settings contain names, never credentials. Leave them unset for keyless local servers. A central gateway may serve both roles at the same URL. Only loopback endpoints accept plain HTTP. The client appends `/chat/completions` to a versioned base URL. See the [vLLM API contract](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/).

For persistent settings copy `sft.example.ini` to `sft.local.ini` and edit the two sections. Precedence is command-line overrides, `SFT_*` environment variables, then the selected INI. `--config` selects a file. Otherwise `sft.local.ini` takes priority over `sft.example.ini`. To run without editing any file, set `--evidence-model`, `--evidence-base-url`, `--interaction-model` and `--interaction-base-url` directly. If a custom alias hides the model family, also supply `--evidence-media-format`.

## Recommended self-hosted models

These are first choices for this specific annotation task. They have not been ranked by an experiment on these four clips.

| Role | First choice | Selection rationale |
|---|---|---|
| Evidence agent | [tencent/WeMM-Video-35BA3B](https://huggingface.co/tencent/WeMM-Video-35BA3B) | The model processes original audio and timestamped video frames together. This matters for readbacks and sounds whose duration differs from the action. The authors report strong joint audio-video results in the [technical report](https://arxiv.org/abs/2611.26409). |
| Interaction agent | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | A text-only call for this role keeps media on the first server. This checkpoint continues the earlier DeepSeek setup and has an [upstream vLLM deployment recipe](https://github.com/vllm-project/vllm/blob/main/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml). Choose a server profile for the actual GPU cluster. |
| Alternative evidence agent | [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | Use the [vLLM-Omni thinker-only deployment](https://docs.vllm.ai/projects/vllm-omni/en/stable/user_guide/examples/online_serving/qwen3_omni/) for text responses from audio and video. |

**Deployment matters.** WeMM requires Tencent's [matching patched vLLM runtime](https://huggingface.co/tencent/WeMM-Video-35BA3B#serving). Follow the [official installation and serving instructions](https://github.com/Tencent/WeMM-Video) in its own environment. Use a separate environment for the DeepSeek service and its matching vLLM version. The upstream DeepSeek recipe lists 552B total parameters, so capacity planning must consider the full checkpoint. If a site already serves another reliable JSON-capable instruct model, change just the interaction route.

The evidence server must accept inline base64 video data and up to two video/audio pairs per request for the replay scenario. Keep enough context for the longest clip and the configured output budget. Verify at least one speech-based example and one environmental-sound example before scaling.

| `media_format` | Request behavior |
|---|---|
| `auto` | Selects WeMM or Qwen Omni by model name. Unknown names require an explicit format. |
| `video_url+wemm` | Sends `video_url.use_audio=true`, 2 fps and up to 128 frames per clip, with thinking disabled. See [Tencent's request example](https://github.com/Tencent/WeMM-Video/blob/main/examples/chat.py). |
| `video_url+embedded_audio` | Sends `mm_processor_kwargs.use_audio_in_video=true` for a compatible Omni backend. |
| `video_url+audio` | Sends an MP4 plus a separate 16 kHz mono WAV for servers that process only video frames from the MP4. |
| `video_url` | Use only when the server automatically decodes the audio track. |

## Prompt languages and data boundaries

| Stage | English production | Chinese debugging |
|---|---|---|
| Select candidate IDs from raw events | [Miner](omni/sft/prompts/en/miner.txt) | [候选筛选](omni/sft/prompts/zh/miner.txt) |
| Extract grounded evidence and readiness timestamps | [Evidence](omni/sft/prompts/en/evidence.txt) | [证据提取](omni/sft/prompts/zh/evidence.txt) |
| Construct the goal, evidence partition, question, feedback and delivery | [Interaction](omni/sft/prompts/en/interaction.txt) | [交互构造](omni/sft/prompts/zh/interaction.txt) |

English prompts, generated fields and reports are the default. The original media remains unmodified. The local language check rejects detected non-English fields. Short Latin-script phrases and spoken language still need quality sampling. Use `--language zh` for debugging under `<out>/zh/`. A custom `--prompts` directory needs `evidence.txt`, `interaction.txt` and, for semantic raw retrieval, `miner.txt`.

The evidence agent sees the original context clips, event index and observation focus. The interaction agent receives the fact table, time ranges, scene and task constraints. It receives no video bytes or manual target answers. The two stages share evidence via a [LangGraph workflow](omni/sft/workflow.py). `insufficient` stops a case early. Python aligns the accepted evidence and exports decision labels. No additional model audits are required.

## Offline replay, starter collection and custom pools

The full handoff includes the four existing demonstrations and 13 pre-cut MP4 files under `examples/HoloAssist-SFT/`. A source-only checkout looks for `../outputs/HoloAssist-SFT/`. Override via `--source` when needed. Keep the supplied dataset notice with the media. No download is needed for the full bundle.

```sh
# Offline inspection. These commands use zero requests.
python -m omni.sft replay
python -m omni.sft replay --language zh
python -m omni.sft prepare
python -m omni.sft prepare --with-evidence

# Optional alternative to full collection. Reuse the English manual facts.
python -m omni.sft collect --with-evidence --out runs/from-facts --max-calls 4

# A different pool of already cut MP4 clips. Use a budget chosen for that run.
python -m omni.sft run --candidates /data/candidates.jsonl --media-root /data --out runs/batch-01 --workers 4 --max-calls 100 --preview 8
```

`prepare` writes `runs/sft/candidates.jsonl`. Use one line as the template for each new candidate, with a unique `id`, a video-level `video_id`, scene, mode, source events, English focus and task constraints. `files` specifies real relative MP4 paths and half-open source ranges in seconds. `prefix` is the initial observation. `supplement` contains the missing evidence. `context` is available to the evidence model only. `continuous` also needs `full` ending at the same cut as `prefix`. In `report` and `test` modes the supplement follows the prefix in the source. In `replay` mode the earlier clip is delivered after the question. See [schema.py](omni/sft/schema.py) for validation. Supply `query_s` when a real request completion timestamp is available. Without it, the request time is constructed from visible anchors.

`run --with-evidence` expects an additional `evidence` field on every line. `prepare --with-evidence` provides an example. Changing only the interaction prompt leaves the evidence cache reusable. The request cap applies to the entire current process, including unsuccessful HTTP requests. It is independent of other runs. Reusing an output directory replaces its reports and retains validated cache entries. Use separate experiment directories for independent collections.

## Outputs and checks

Start with `runs/raw/README.md` after raw collection or `runs/sft/README.md` after `collect`. `timeline.html` references local media. `summary.json` records counts. `scripts.jsonl` contains complete dialogues and direct controls. `instances.jsonl` contains four windows per accepted event, covering a question, matched inactive-task silence, use of feedback and direct response. `review*.jsonl` stays separate. `audit.jsonl` includes hidden evidence and must never be concatenated into model input. `replay/` is reserved for offline demonstrations. The four manual fixtures produce 12 main and 4 review windows. Actual generations may differ.

The [ALIVE-inspired timing policy](https://arxiv.org/pdf/2611.21366#page=6) labels each input step with R for response or S for silence. `t0` marks the request, `t1` marks usable information feedback and `t_star` marks sufficient new observational evidence. A response step indicates when to act. A model-specific adapter still needs to map these steps to tokens and any synthesized speech. Keep `split_group` together and read only the indicated `clip_interval` in each step. Earlier assistant turns are masked in subsequent windows.

Run offline tests with `python -m unittest discover -s tests -p "test_sft*.py"`. A nonzero collection exit means at least one request or validation failed. Inspect the stage and reason in the audit, fix the specific cause and rerun with the same output directory to reuse completed stages. A run with only `insufficient` or `review` items may exit successfully with no main windows. Always inspect the counts.

<!-- benchmark-workflow -->

<a id="benchmark-pilot"></a>

# Omni-Proactive · Benchmark 标注

**先选入口。** [episode.v2](benchmark/v2/README.md) 用于正式标注分工与出题。先执行 `candidate_miner`，再由 `task_constructor` 依据委托时刻已知的情境拟定任务，冻结后交给 A/B 独立核验。下方 `omni.trial` 在已有候选池上试标，输出 `annotations.json` 草案。两者有各自的输入和返回格式。试标不能直接替代 v2 的合并与人工批准。

**自动试标的语言。** 新批次默认英文，可在 `[trial]` 下设 `language = zh` 或传 `--language zh` 调试，命令行优先。筛选、声画取证、任务构造、检查、独立观察和交互共用该选择。批次记录保存语言，历史无语言设置的批次复测仍沿用中文。原始引文和事件 ID 保留原貌。试标的 U 反馈继续用文本模板，引用声音依据时也须区分原话和据实重构。正式标注 v2 可保留原声反馈。

```sh
# 两行都只在本机检查配置，不经 SSH，不请求模型
python tools/try_models.py --language en
python tools/try_models.py --language zh
python benchmark/v2/selfcheck.py
```

`tools/try_models.py` 只转发配置。若要在 BJ2080 试标，先将本版本代码和整个 `omni/trial_prompts/` 目录部署到远端仓库，保留远端密钥、候选池及既有账本。此次打包不自动同步服务器。使用新旧不同版本的客户端与服务器时，服务器可能拒绝新的语言设置。

沿用原片质量检查。自动试标仍跳过近静音素材，完整事实表缺少任一路观察时会标记待复核。画面足以完成的任务可以保留，无需编造对交付有用的声音。

## 新版独立声画试标

### 这一版如何判断能不能追问

1. 从原事件表和音视频提取事实。若模型把截断的原事件误标为完整匹配，隔离该行，其他证据编号保持不变。隔离的语音仍可否决不安全的切点，不能成为肯定证据。涉及隔离的样本即使完成所有步骤也需人工确认。
2. 在任务构造阶段约束为一个客观变量、一次取证、一个交付目标。先验证证据编号，再调用一次独立检查。检查者仅看到变量、取证方式和被引用的事实，需给出可确认的值以及原文引句。程序检查引句确实存在于提取出的事实表。事实表本身的准确性仍依赖原片核实。
3. 感知判断只使用委托和截断后独立观察的信息。拟题模型可以看到这一观察所支持的多种可能状态，但拿不到它们的交付、原始历史和独立检查得到的值。盲审模型只接收委托、前缀观察与打乱的选项。
4. 追问必须明确对象、时段及必要单位。反馈模型只收到追问、最小回复要求、前缀观察和支持事实。输出单个 `[VALUE]` 模板和两个取值，程序分别渲染后独立求解。模板只约束文本结构，两份回复是否只改变一个事实、能否实质改变交付，仍由独立模型检验。
5. `checks.choice_status` 区分唯一有效、无解、多解、选择不一致和审查格式错误。分开统计感知已确定、问询唯一、两路交付齐全、自动通过四项。感知为 `REVIEW` 不计入已确定。完整三题仍可能有上游风险。

### 模型与运行入口

保留原来的 [models.ini](models.ini)。使用 [models.g35.ini](models.g35.ini) 可单独选择 Gemini 3.5 Flash Lite，音频接口 `gateway_gemini` 使用已配置的媒体网关和 Gemini 原生协议。普通 `media` 路径使用网关原有的媒体格式。真实请求只在 BJ2080 上发送。

```powershell
python -B tools/try_models.py --config models.g35.ini --check
python -B tools/try_models.py --config models.g35.ini --run
```

复测可在 BJ2080 的仓库目录中使用 `python3 -B -m omni.trial_refine 旧批次目录名` 只检查剩余额度。指定 `--run trial-新批次名 --max-calls N` 才开始请求，批次名使用英文字母、数字、下划线或连字符，N 替换为该批可用次数。每批有独立记录，所有批次共用累计额度。

| 模式 | 输入和停止条件 |
|---|---|
| 不加其他选项 | 固定原目标、时间轴、声画观察和感知判断，只重建交互，保留原始证据分歧等上游标志 |
| `--boundaries` | 仅重试前次确因跨窗误标而无法归一化的候选，到前缀裁剪即止 |
| `--support-only` | 仅测原缺失变量和相同事实表上重新构造的任务有无证据支持，输出 `support.json`，不产生评测题 |

复测沿用原批次的模型表。交互模式与证据检查模式要求每个场景至多一条有感知裁决的输入。前缀裁剪模式要求每个场景至多一条可恢复输入。所有模型调用和格式重试照常计数。

在本地仓库打开 [models.ini](models.ini)，填写 `[models]` 下的六个模型 ID。默认网关沿用 BJ2080 的配置，勿写密钥。默认只改第一个 `audio` 字段，第二个属于 `[routes]`，指向接口。画面观察者接收带时间信息的 JPEG 帧，听觉观察者只接收截断后的 WAV。音频理解需要网关实际转发 `input_audio`。`qwen-audio-3.0-asr-flash` 另有仅转写适配，不能覆盖独立环境声分析，该兼容路径仅用合成回包测试过。

在本地仓库目录按需运行。只有最后一行启动真实试标。

```powershell
python -B tools/try_models.py
python -B tools/try_models.py --check
python -B tools/try_models.py --run
```

第一行只检查本地格式。第二行通过 SSH 在 BJ2080 检查配置、候选索引和预算，不请求模型。最后一行使用本地表中已验证的字段在服务器启动新批次，完成后将 `preview.html`、`annotations.json` 和 `summary.json` 取回上级目录的 `outputs/trial-*/`。预览内嵌短片，原数据集和请求日志留在服务器上。

### 初筛、证据和时间

首批按原来的固定种子，每类抽取至多 16 个不同母片的窗口。初筛模型在每批提名最多三个窗口。程序检查必要上下文完成至核查、泄漏或截止的最短间隔，要求至少 1.001 秒（切点在就绪后至少 1 毫秒，再留 1 秒）。边界未知或被裁剪时推迟到实片核验。S4 在首批耗尽后可追加两批，每批最多 16 个新母片。各类先固定首批，再为 S4 扩池。

1. 原始索引供召回和声画核验。提取模型报告观察事实，程序统一分配 `EV_001` 等编号。原始事件经过声画确认、完整且粒度相同时，复用原起止时间。新事实、细分动作、跨窗观察按实片定位。输出的 `source_event_ids` 和 `time_source` 用于溯源。原始索引的不同来源可能包括自动标注，程序不假定所有时间都是人工真值。
2. 任务构造只接收场景定义、片长与一张标准证据表。禁止索引、旧编号、召回猜测和未来回答进入委托。程序校验引用，错误时只允许重选一次非法编号。任务、合法引用、原片事实都保持不变。
3. 只有 `context`、`truth`、`available` 中的证据需要 `evidence_ready`。明确依赖事件完整结束的事实取其末端。其余由声画模型对关键事件所在的裁剪区间定位，换算成窗口时间，每条错误定位至多重试一次。没有证据则拒绝。最终对外层事件表和时间线统一使用母片秒，独立观察相对接入点，定位日志相对候选窗口。

### 递补和预算

每类按提名顺序处理，遇到第一条自动通过的 ASK 停止。取片失败、证据不足、无合法窗口、判断为对照或仍有争议则尝试下一个，保留所有裁决。问询多解时冻结正确问题，仅允许换一次干扰项，再独立盲验。返回已完成且无拒绝标记的错误 JSON 时，普通请求可重发一次。传输失败或网关异常不会靠换样本重试。并发中已经发出去的请求仍会计数。没有自动换模型或放宽时间阈值。

批次使用 `models.ini` 中的 `max_calls`（当前 48）作为所有场景合计的上限。即使只跑一个场景，也以该数为限。所有局部定位、修复、失败、递补与 S4 补筛均扣减同一上限，预算不足时可能无法覆盖所有场景。此次项目还会扣除 `omni-1216b`、`auto-1216c` 以及已有 `trial-*` 的请求记录，累计上限 200。每次运行均创建新目录。

`annotations.json` 中 `items` 每类显示一条，附带 `mining` 各批统计、`attempts` 全部尝试及 `operations` 局部处理记录。没有通过的 ASK 时，展示项依次优先保留对照、争议、淘汰或运行错误。同级取最早一条。自动通过仍待人工确认。旧批次可用 `python3 -B -m omni.trial_replay runs/<旧批次>` 在服务器做离线结构回放，仅统计可唯一映射的编号及后续应进入的步骤，不生成真实标注。

## 历史版本

这个仓库将候选事件索引转为可复核的 HTML Demo。一次试跑以 **4 条不同母片、每个场景 1 条主动问询事件、每条事件 3 道题** 为目标。某类没有足够证据时会保留缺项。输出是待人工复核的试标，不能直接当成独立盲审通过的正式测试集。

## 在 BJ2080 开始

在远程终端中执行。已有的候选池、FFmpeg 和认证文件都放在仓库之外。

```bash
cd ~/works/omni-proactive-annotation
python3 -m omni plan
```

直接在 BJ2080 上编辑 `~/works/omni-proactive-annotation/config.json` 的 `models` 对象（第 2 至 10 行）。[查看配置模板](config.json)。七项初始均为空，同一模型可填在多个阶段。原有认证文件里的模型名称不会参与选择。四个带声画阶段必须选支持原声视频的服务与模型，服务若只处理抽帧或自动忽略音轨，结果不满足本研究要求。

| 配置键 | 输入要求 | 实际任务 | 通过条件 |
|---|---|---|---|
| `screen` | 文本 | 一次读取分成四组的事件和话语，每个场景最多保留 3 个窗口 | 有可追溯的事实和补充线索，允许返回空列表 |
| `task` | 文本 | 从活动类型、开头信息和任务方向冻结用户委托 | 用户只交付一个自然目标，不能暗示答案或要求模型追问 |
| `verify` | 原声视频 | 检查完整窗口及源标注，记录可见与隐藏历史 | 关键事实、接入点、决策截点、补充出处及声画证据完整 |
| `prefix` | 原声视频 | 只看匿名声画前缀和委托，独立判定感知并拟问 | 判 ASK、至少两种相容状态会改变交付、一个有效问题和三个可信干扰项 |
| `inquiry` | 原声视频 | 在新上下文看片并审核乱序问句 | 仍判 ASK，唯一有效项与拟题结果吻合 |
| `use` | 原声视频 | 看到接入后的可用材料与新证据，完成原任务 | 能指出补充如何影响答复，给出答案与评分点 |
| `judge` | 文本 | 核对上游输出、截点、证据和反例 | 排除可直接回答、可等、问法多解、补充无增益等情形 |

```bash
python3 -m omni doctor
python3 -m omni run --name pilot01 --workers 4
python3 -m omni check runs/pilot01
```

- `plan` 只检查候选池和分组。`doctor` 只检查模型字段、依赖、路径与认证来源是否存在。空模型会令 `doctor` 返回 2。
- **只有 `run` 发起模型请求。** 模型名缺一项时，在读取认证值、创建输出、请求视频或模型之前退出。指定的输出目录已存在时会停止，避免覆盖此前结果。省略 `--name` 会生成新时间戳目录。
- `--workers` 取 1 到 4，默认 1。上例最多同时处理四个不同场景的候选，同一母片每批只处理一次。每条候选按 `verify → prefix → inquiry → use` 顺序执行。调度前为每条候选预留 4 次调用，另为本轮共享终审留 1 次。并行组全部结束后，未用额度可供替补。所有并发请求共用同一上限。HTTP 或传输错误会阻止后续新请求，已发出的调用仍会计数。
- `run` 在最后自动生成复核页面，也可用 `python3 -m omni render runs/pilot01` 重新生成。离线查看时保留 `index.html` 与同级 `media/` 的相对位置。
- 完整结果且通过结构核验返回 0，配置或运行错误返回 2，缺场景或审计未通过返回 3。程序不自动重试付费请求。换一个运行名会重新执行并产生新的调用。
- 要保留仓库里的空配置，可把 `config.json` 复制为被 Git 忽略的 `config.local.json`，然后给 `plan`、`doctor`、`run` 分别加 `--config config.local.json`。相对路径按配置文件所在目录解析。

## API 和成本

`api.env_file` 默认为 `~/.config/evo-safety/phase1.env`。运行时只解析 `EVO_BASE_URL` 和 `EVO_API_KEY` 的字面赋值，进程中已有的同名变量优先。不会执行文件内的 Shell 命令。请将地址和密钥作为配套的两项配置使用。不要将密钥写进模型字段、配置 JSON 或 Git。

### 模型选择与接口分配

| 对应模型字段 | 候选及填写依据 | 音频与部署限制 |
|---|---|---|
| `screen`、`task`、`judge` | [Qwen3-8B 权重](https://huggingface.co/Qwen/Qwen3-8B) 采用 Apache 2.0，[SiliconFlow](https://www.siliconflow.com/models/qwen3-8b) 的模型 ID 为 `Qwen/Qwen3-8B` | 仅用于文本。初筛合并多个候选，需留足上下文及回答空间 |
| `verify`、`prefix`、`inquiry`、`use` | [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) 采用 Apache 2.0，[官方 API 指南](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/api.md) 列出 `MiniCPM-O-4.5-9B` | 适合优先评估本地部署。[视频接口](https://raw.githubusercontent.com/OpenBMB/MiniCPM-V/main/docs/api.md) 支持 MP4 输入，文档未明确保证读取音轨，开展正式标注前应核实 |
| 同上四项，需显式提取视频音轨时 | [NVIDIA Nemotron 3 Nano Omni](https://build.nvidia.com/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning) 的 API ID 为 `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | [开放权重](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16) 适用 NVIDIA Open Model Agreement，部署资源需求较高。[NIM 原声视频文档](https://docs.nvidia.com/nim/vision-language-models/1.7.0/examples/nemotron-3-nano-omni-30b-a3b-reasoning/api.html) 提供显式音轨开关，需确认托管端同样支持该参数 |

表里的 ID 属于各自服务商。使用现有代理时请按[一步 API 文档](https://yibuapi.apifox.cn/)在模型广场中确认实际 ID、接口格式和音轨透传情况。未实测代理或账户权限。七个字段均未预填。

若文本和音视频模型分别由两个服务商提供，可在同一认证文件或进程环境中分别设置地址和密钥。将 `api.media_base_url_env`、`api.media_api_key_env` 同时填成第二组环境变量的**名称**，例如 `OMNI_MEDIA_BASE_URL`、`OMNI_MEDIA_API_KEY`。这只切换四个音视频阶段，文本仍用第一组 Chat Completions 地址和密钥。当两项都为空时，使用原有单一服务。所有阶段共享请求总额。

选定模型后核对网关的请求格式。默认所有阶段共用同一个服务入口。仓库不会自动探测服务、替换模型或退化成纯文本推理。

| `api.media_format` | 发送方式 |
|---|---|
| `video_url`（默认） | Chat Completions 消息，文本加内嵌的带声 MP4 data URL。网关需同时支持该字段和视频音轨 |
| `video_url+audio` | 在上一种格式上附加从同一段 MP4 解码的 16 kHz 单声道 WAV，网关需支持同时输入两种内容 |
| `video_url+embedded_audio` | 在含 MP4 的请求中显式加入 `mm_processor_kwargs.use_audio_in_video=true`，适用于支持此字段的托管端或自部署服务 |
| `gemini_inline` | 使用原生 generateContent，视频以 `inlineData` 提交。共享单入口时所有阶段走此原生服务 |

请求使用 HTTPS，不跟随模型端重定向。默认每次请求超时参数为 180 秒，单次原始媒体上限为 18 MiB，附加 WAV 时合计计算。Base64 编码会增大实际网络载荷。服务端的请求体、计费和音轨支持需要用选定模型另行确认。

**每次 run 最多发起 28 次模型请求**，包含失败尝试，所有阶段及所有轮次合并计数。配置项 `sampling.max_calls` 默认 28，只能调低。可用 `--max-calls 19` 临时压低一次运行的上限。重新启动另一个 run 会重新计数。这是次数上限，费用还取决于输入长度和每个模型的计费方式。

- 每个场景首轮抽取最多 8 个不同母片的窗口，最多 32 窗合并一次初筛，每类最多提名 3 条。所有提名用一次请求生成委托。最后一次请求汇总终审。三个文本步骤都按匿名编号核验返回，乱序可匹配，重复、错配或缺失不放行。
- 四个音视频阶段保持独立上下文，首选全部通过时为 3 次文本加 4 × 4 次音视频，共 19 次调用，得到 4 条事件、12 道题。余下的 9 次可用于替补或下一轮。例如三条候选在问询复核时各用掉 3 次后被淘汰，四条合格候选仍有机会在第 28 次调用完成终审。素材不足或审核失败时仍可能缺项。
- 在预算允许时才进入下一轮，每次运行最多 3 轮。多轮仍共用同一个 28 次上限。运行结果按实际通过数量展示，不会将模拟响应补进缺项。调整 `sampling.seed` 可更换抽样及选项顺序。

## 证据与隔离

- **S1 操作历史缺失**。接入前有真实动作，接入后不能反推。只有这一类允许将已核实历史重构成用户文字回复，并标记 `authored`。此时使用题只复用决策前缀，另给文字回复。
- **S2 观测范围受限**。要求当前第一视角无法辨认、后续展示或读回可以核实同一状态。若用户已在转动镜头且来得及，保留等待判断并淘汰该 ASK 候选。
- **S3 物理状态不可直接感知**。要有主动检查和可解释的结果。先修正后检查的片段不能用来证明修正前的状态。
- **S4 信息不一致**。此旧试标入口保留原生冲突。新版 [S4 Benchmark 采集](S4.md) 支持在一条真实线索上加入一条受控陈述，独立裁决始终来自原片。

[七阶段提示词](omni/stages.py) 与 [编排代码](omni/pilot.py) 分开维护。完整核验窗只交给 `verify`。P 感知三选一、I 问询四选一共用从接入到截点的独立裁片。P 可判 ASK、WAIT 或 ANSWER，不确定可转 REVIEW。这个 Demo 只录用通过主动问询判定的事件，其余判断留在审计或淘汰记录中，不能据此评价过度追问率。U 使用题提供标准问句与补充，不依赖被测者是否在 I 中选对。实录仅播放到反馈完整时刻外加最多一帧。实录区分应请求补充 `recorded_requested` 和自发补充 `recorded_spontaneous`。用户委托由模型编写，状态统一保留 `review`。

## 候选数据和输出

默认读取服务器上的 `~/works/omni-proactive-api-pilot/dec15/pool.json`。三个来源为 [HoloAssist](https://holoassist.github.io/)、[HD-EPIC](https://hd-epic.github.io/site/) 和 [CaptainCook4D](https://captaincook4d.github.io/captain-cook/overview.html)。用户须按各来源条款处理视频及外部推理。源文件不进代码仓库。服务器对候选片段按范围读取，临时裁片位于 `/dev/shm`，只有通过的片段会保存在运行目录。流程不下载整库。

| 分组 | HoloAssist | HD-EPIC | CaptainCook4D | 窗口数 |
|---|---:|---:|---:|---:|
| S1 | 36 | 121 | 103 | 260 |
| S2 | 95 | 43 | 0 | 138 |
| S3 | 50 | 70 | 23 | 143 |
| S4 | 105 | 0 | 0 | 105 |

既有索引排除了 23 条旧录像，646 个窗口来自 357 条母片。S4 中 86 个窗口来自补充检索规则。分组是检索线索，均需核实。读取时跳过两个起止时间倒置的动作事件，记录原位置，保留窗口中的其他有效事件。

可用 `--pool FILE` 指向另一份数组型 JSON。每条需 `id`、`stratum`、母片秒 `start/end`、`events` 和 `source`。事件结构为 `[开始秒, 结束秒, 角色或类型, 文本]`。来源含 `dataset` 与 `video`。其中 `holo` 还需官方 TAR 中的 `offset` 和 `bytes`，`hd_epic` 或 `captaincook` 需允许的来源 URL。已有候选索引可直接运行。仅重建索引时需要 [tools/build_pool.py](tools/build_pool.py) 及原工作区的 `outputs` 目录，使用 `--outputs PATH --emit` 将 JSON 写到标准输出。

每次运行在 `runs/<name>/` 保留以下材料。

| 文件 | 用途 |
|---|---|
| `index.html`、`media/` | 题目、选项与答案、带原声片段和证据时间轴 |
| `demo.json` | 入选事件、各阶段模型、题目与标准答案、原片定位 |
| `pool_stats.json`、`selections.jsonl`、`rejections.jsonl` | 抽样参数、被排除的倒置标注、提名与淘汰依据。没有相应事件时部分文件不会创建 |
| `calls.jsonl`、`audit/` | 时间、请求号、模型、提示词、输入媒体摘要、成功响应原文、可用的用量统计及双轨解码记录 |

审计检查请求和原始响应的一致性、选项打乱映射、前缀隔离、音视频轨道、时间边界及四个场景覆盖。内容真伪、音频是否被模型真正理解及主动问询是否必要，仍需人工审核。

## 安装与离线测试

需要 Python 3.10 及以上、requests 和具备 H.264/AAC 编解码能力的 FFmpeg。BJ2080 已有这些依赖。其他环境可在虚拟环境运行 `python3 -m pip install -r requirements.txt`，并通过 `FFMPEG` 或 `paths.ffmpeg` 指向可执行文件。

```bash
export FFMPEG="$(python3 -c 'from omni.settings import find_ffmpeg; print(find_ffmpeg("auto"))')"
python3 -B -m unittest discover -s tests -v
```

测试仅使用临时合成声画与模拟响应。缺少 FFmpeg 时编解码相关用例会跳过。测试不会访问真实网关，不生成可冒充真实标注的交付物。
## 声画证据与独立盲审版

本轮使用 `omni.pipeline_v2`，运行环境为 BJ2080 上的 Linux、Python 3.10+ 和 FFmpeg。与旧版 `python3 -m omni run` 分开。旧版仍保留 28 次保护。新版使用 `--budget` 设置整个运行目录累计的模型请求上限，默认 28，最高 200。不要把 200 写进沿用旧接口的 `config.json`。相同目录重启会读取原有账本。创建不同目录会另起账本。

### 在服务器重跑四条试标

先使用本仓库原有的候选池和配置。模型、池路径与认证位置沿用服务器的 `config.local.json`。下面命令用新目录重新处理四条精选窗口，会产生新的模型调用。仅查看本批结果可直接打开已有的 `runs/omni-1216b/preview.html`。

```bash
run=runs/my-trial
mkdir -p "$run"
cp plans/omni-1216b.json "$run/plan.json"
python3 -m omni.pipeline_v2 "$run" fetch --workers 4
python3 -m omni.pipeline_v2 "$run" ground --workers 5 --budget 200
python3 -m omni.pipeline_v2 "$run" all --workers 6 --budget 200
python3 -m omni.pipeline_v2 "$run" export --budget 200
```

1. `fetch` 通过原始数据索引分段取片。窗口界限是原池起点加 `offsets`，允许负起点偏移以取回冲突发生前的参照物。只读取对应母片的有限范围。
2. `ground` 并行进行文本初筛和原始音视频核验。初筛以召回为目的。候选进入后续流程之前，需核准决策时刻、原片动作与声音。首次使用新视频时先看 `drafts/*-ground.json`，再确定 `plan.json` 的 `anchor`。本次四条的复核点和人工约束已附在示例计划中。
3. `prepare` 冻结委托和决策前缀。参考感知标注依据可见事实、缺口和两种不同交付。用 `contract` 将单一取证变量、提问限制、干扰项范围和原片核验依据分开。出题员看不到私有取值，用户模拟员根据已核实的最小事实重构一句反馈。文字反馈不声称是原声。
4. `test` 并行发出三个相互独立的声画请求。感知只给委托和前缀。问询增加乱序选项。使用只加拟选问句和最小反馈。三路均不能访问全片、标注答案和其它模型的预测。即使盲审预测 WAIT 或 ANSWER，仍继续问询和使用。
5. `audit` 逐项核验追问是否充分且唯一、反馈有无夹带额外事实、反事实回复是否改变交付。盲审分歧保留供人工复核。命令 `all` 连续执行准备、测试和质检。单个阶段失败可以在同目录续跑。相同输入和文件摘要的成功响应会复用，失败和重试单独记账。
6. `export` 不发模型请求。核对请求、响应、乱序映射、媒体摘要和盲审输入后写入 `annotations.json` 与离线 `preview.html`。所有外层时间以母片秒计。`anchor_provenance` 与原始模型证据笔记使用窗口内秒数。对照用反事实回复为假设，不能当作实录。状态 `review` 表示已通过自动质检、待人工复核，`disputed` 表示仍有争议。

所有子命令可在阶段名后列出一个或多个源 ID。改动截点或取证要求后请从 `prepare` 开始续跑相关条目。原始请求与回包在 `requests/`，不可直接作为测试输入。打包版仅附四条复核计划，原始视频和认证文件不会随代码分发。重复跑批会因模型采样产生不同措辞及判断。
