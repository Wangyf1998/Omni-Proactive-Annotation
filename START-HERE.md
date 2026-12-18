# Omni-Proactive 数据收集仓库

**RL 数据采集**见 [P/I/U 采集方案](plans/rl-piu/README.md)，含四场景分支规则、[英文作业单](plans/rl-piu/jobs.en.json) 和 [R089 离线回放](plans/rl-piu/replay.py)。示例用规则复算参考值，不含真实策略训练结果。

**Benchmark 标注**保留 S1–S4 和感知、问询、使用三项能力。候选筛选时关联动作、口头报告和设备响应，构造任务时先核对当前画面和声音已经说明了什么，只询问剩余的最小事实。不要人为静音或虚构录音故障。无需给音频任务单独分组。

| 工作 | 英文正式版 | 中文调试版 |
|---|---|---|
| [S4 Benchmark 反向筛选与语音构造](S4.md) · [Whisper 与 Qwen3-TTS 部署和调用](README.md#s4-speech-services) · [配置模板](s4.example.ini) | [英文提示词](omni/s4/prompts/en.json) | [中文提示词](omni/s4/prompts/zh.json) |
| [Benchmark v2 作业单](benchmark/v2/README.md) | [筛选与委托构造](benchmark/v2/prompts.en.json) | [筛选与委托构造](benchmark/v2/prompts.json) |
| [自动试标](README.md#benchmark-pilot) | [候选](omni/trial_prompts/en/miner.txt) · [任务](omni/trial_prompts/en/task.txt) | [候选](omni/trial_prompts/zh/miner.txt) · [任务](omni/trial_prompts/zh/task.txt) |
| [流式 SFT](SFT.md) | [候选](omni/sft/prompts/en/miner.txt) · [任务](omni/sft/prompts/en/interaction.txt) | [候选](omni/sft/prompts/zh/miner.txt) · [任务](omni/sft/prompts/zh/interaction.txt) |

新批次默认英文，自动试标和 SFT 都可加 `--language zh`。本机运行 `python tools/try_models.py --language en` 只校验试标配置。执行远端试标须先部署同版程序及提示词。v2 作业单供标注人员分配任务，`derive.py` 只读取审核合并后的事件。

**Benchmark 评测**请读 [EVALUATION.md](EVALUATION.md)，使用 [eval.example.ini](eval.example.ini)。用 `python -m omni.eval check --data examples/eval-pilot --split pilot` 可以离线检查四场景试题。下方为训练数据采集说明。

**从原始视频收集英文流式 SFT 数据，只需要配置根目录下的 [sft.example.ini](sft.example.ini)。** 先将它复制为 `sft.local.ini`，再修改副本里的 `[evidence]` 和 `[interaction]`。前者负责看视频、听音频和定位证据，后者负责批量选择候选并构造交互。两者可以使用同一个网关。

## 首次运行

在能访问数据和模型服务的机器上解压整个仓库。使用 Python 3.10 或更新版本，安装支持 H.264 和 AAC 的 FFmpeg。以下命令从仓库根目录执行。已有 `sft.local.ini` 时保留原文件。

```sh
python -m pip install -r requirements-sft.txt
ffmpeg -version
cp -n sft.example.ini sft.local.ini
```

在配置副本里填写服务注册的 `model` 和以 `/v1` 结尾的 `base_url`。需要鉴权时，`api_key_env` 填服务密钥所在的环境变量名。自定义的声画模型别名还需指定 `media_format`。自部署模型与协议见 [README](README.md#choose-the-two-endpoints)。

| 目的 | 在仓库根目录执行 |
|---|---|
| 先用包内素材回放，无需模型 | `python -m omni.sft replay` |
| 查看原始标注的候选分布，零请求 | `python -m omni.sft raw --dataset-root /data/ego --index-only --out runs/index` |
| 试裁 4 条，零请求 | `python -m omni.sft raw --dataset-root /data/ego --prepare-only --limit 4 --out runs/cuts` |
| 试标最多 4 条，整轮最多 9 次请求 | `python -m omni.sft raw --dataset-root /data/ego --limit 4 --max-calls 9 --out runs/pilot` |
| 对所有候选执行正式采集 | `python -m omni.sft raw --dataset-root /data/ego --out runs/raw` |

将 `/data/ego` 换为已解压的原始标注和带音轨 MP4 所在目录。多个目录可以紧接在同一个 `--dataset-root` 后。支持 HoloAssist、HD-EPIC、CaptainCook4D。全量命令按候选池大小计算请求上限，按量计费时可加 `--max-calls`。运行后从输出目录的 `README.md` 和 `timeline.html` 查看结果。训练使用 `instances.jsonl`，`review_instances.jsonl` 留待复核。

## 文件导航

| 想了解的内容 | 包内入口 |
|---|---|
| 数据目录结构、模型选型、API、预算与断点续跑 | [完整 README](README.md) · [中文使用指南](SFT.md) |
| 当前正式提示词 | [英文筛选](omni/sft/prompts/en/miner.txt) · [英文取证](omni/sft/prompts/en/evidence.txt) · [英文交互](omni/sft/prompts/en/interaction.txt) |
| 中文调试提示词 | [中文筛选](omni/sft/prompts/zh/miner.txt) · [中文取证](omni/sft/prompts/zh/evidence.txt) · [中文交互](omni/sft/prompts/zh/interaction.txt) |
| 当前流式训练格式的四例回放 | [英文时间轴](reports/replay/timeline.html) · [中文时间轴](reports/zh/replay/timeline.html) |
| 离线导出文件、训练窗口、审核记录 | [英文回放报告](reports/replay/README.md) · [中文回放报告](reports/zh/replay/README.md) |
| 早期手工案例与原始提示词 | [案例说明](examples/HoloAssist-SFT/README.md) · [逐例输入输出](examples/HoloAssist-SFT/四例与完整提示词.md) · [示例页面](examples/HoloAssist-SFT/index.html) |
| 测试结论及逐项记录 | [验证报告](RAW-VALIDATION.md) · [全部测试结果](reports/offline-tests.json) |
| 三套原始标注的候选量与实片裁剪 | [索引统计](reports/index_summary.json) · [三套数据实片裁剪](reports/prepare_summary.json) · [包内四例裁剪](reports/smoke_summary.json) |

早期手工示例保留问询、使用和直接回答三种目标。当前 SFT 导出增加任务未激活时的静默对照，包含四类窗口。训练接口请以 [SFT.md](SFT.md) 和 `reports/replay/instances.jsonl` 为准。浏览 HTML 时保留 `examples/` 和 `reports/` 的相对位置。

## 其他配置与复现

[config.json](config.json)、[models.ini](models.ini)、[models.g35.ini](models.g35.ini) 和 [历史标注方案](plans/omni-1216b.json) 供 README 后半部分的 Benchmark 工作流使用。`omni.sft raw` 无需填写这些文件。包内保留公开配置与示例，不包含个人环境文件、密钥、私有服务配置或整套原始数据。

```sh
python -m unittest discover -s tests -v
python tools/package_sft.py --out dist/Omni-Raw-SFT-Handoff.zip
```

上述命令依次运行离线测试、重新打包仓库。已附的测试报告记录交付时的结果。离线测试拦截了模型请求，实际服务的生成质量需另外验证。
