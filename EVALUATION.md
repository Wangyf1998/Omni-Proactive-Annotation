# Omni-Proactive 评测指南

这套评测研究助手在**给定决策时刻**能否判断证据是否充分、选择有效追问、根据新增证据完成原任务。闭源与开源模型接收同一截点的音视频和已送达对话。每一题独立启动，不延续前题模型的预测。模型在持续输入中会不会自行开口、何时打断用户，需另做原生流式实验。

## 1　先确认题库

从仓库根目录运行。评测客户端用 Python 3.10+ 和 FFmpeg。仅推理、检查、评分时安装 `requirements.txt` 即可。渲染原片和运行完整测试需要 `requirements-sft.txt`，它同时安装基础依赖。vLLM 服务端可单独部署在 GPU 机器上。

```sh
python -m pip install -r requirements-sft.txt
ffmpeg -version
python -m omni.eval check --data examples/eval-pilot --split pilot
```

该命令不会联网。包内 [HoloAssist 试跑集](examples/eval-pilot/README.md) 用五个事件、七段去重声画，覆盖四类信息缺口。P 有 4 个 ASK、2 个 WAIT、1 个 RESPOND。I 有 4 题，U 有 4 对共 8 题。合计 19 题。[预检结果](reports/eval-pilot-check.json)保存题库指纹。三个非 ASK 截点都来自 H04b，四个 ASK 事件与旧 SFT 演示同源，部分反馈为编写或重组。它们仅用于测试程序。正式投放前按来源录像分组，与训练、开发集和演示素材隔离。

## 2　建议的模型组合

| 配置名 | 模型 | 建议用途 | 输入路径 |
|---|---|---|---|
| minicpm | [MiniCPM-o 4.5](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/full_duplex_api/) | 目标底座，后续比较训练前后 | vLLM-Omni 回合模式。[官方客户端](https://github.com/vllm-project/vllm-omni/blob/main/examples/online_serving/minicpmo/gradio_demo.py)使用独立音频和视频。此处无损复制视频轨并另送 16 kHz 单声道 WAV |
| qwen25 | [Qwen2.5-Omni-7B](https://docs.vllm.ai/projects/vllm-omni/en/stable/user_guide/examples/online_serving/qwen2_5_omni/) | 小型开源基线 | 原声 MP4，显式启用音轨 |
| qwen3 | [Qwen3-Omni-30B-A3B-Instruct](https://docs.vllm.ai/projects/vllm-omni/en/stable/user_guide/examples/online_serving/qwen3_omni/) | 较大开源基线 | 原声 MP4，显式启用音轨 |
| gemini | [Gemini 3.8 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash) | 跨模型家族的闭源对照 | [Gemini 原生视频接口](https://ai.google.dev/gemini-api/docs/video-understanding)，内联 MP4 |
| dashscope | [Qwen3.8-Omni-Flash](https://help.aliyun.com/zh/model-studio/qwen3-8-omni-flash) | 闭源补充对照。对曾由它生成或筛选的题目单列报告 | [百炼 Chat Completions](https://help.aliyun.com/zh/model-studio/qwen-omni) 视频文件形式 |

前三个模型通过 vLLM-Omni 的 `/v1/chat/completions` 服务生成文本，Qwen 使用 [官方客户端](https://github.com/vllm-project/vllm-omni/blob/main/examples/online_serving/openai_chat_completion_client_for_multimodal_generation.py) 的 `mm_processor_kwargs.use_audio_in_video=true`。闭源权重在供应商处运行，客户端统一题目、计分、请求上限与输出目录。模型名及接入方式来自公开文档。具体账户可用性和部署版本需在目标机器上验证。

评测记录应固定模型版本、服务镜像、采帧和帧数上限、音频预处理、是否启用思考、请求长度上限及运行日期。控制输入文件相同，各服务内部采样与推理策略仍可能不同。建议将不同推理预算单列。不能确认接收声音的模型可以做视频消融对照，不能计入原声主结果。

## 3　服务与配置

复制 [eval.example.ini](eval.example.ini) 为 `eval.local.ini`，修改实际使用的配置段。模型 ID 使用服务器注册名，密钥只填环境变量名。示例中的百炼地址使用北京地域，需设置 `DASHSCOPE_WORKSPACE_ID` 和 `DASHSCOPE_API_KEY`，也可直接改成账户对应的完整地域地址。Gemini 读取 `GEMINI_API_KEY`。远端服务使用 HTTPS，回环 HTTP 地址可用于同机或 SSH 转发。闭源运行会上传裁好的片段及公开题目，应选择有权发给服务方的素材。

已部署的服务可以直接调用。自部署时在已安装匹配版本 vLLM 和 vLLM-Omni 的环境中运行以下脚本，默认只打印命令，加入 `--start` 才启动。按设备资源分别启动或依次实验。

```sh
python tools/serve_eval.py minicpm
python tools/serve_eval.py qwen25
python tools/serve_eval.py qwen3
python tools/serve_eval.py judge
# 启动一个服务的示例
python tools/serve_eval.py qwen3 --start
```

MiniCPM-o 使用官方 `minicpmo_4_5_turn.yaml` 与 `--trust-remote-code`，启动前请确认所用模型仓库可信。如安装包没有附带该配置，用 `--turn-config /path/to/vllm_omni/deploy/minicpmo_4_5_turn.yaml` 指向同版本源代码。仅需一个被测模型即可跑通流程。可选的 judge 使用标准 vLLM 文本服务，示例配置是 Qwen3-32B。

建议在目标服务第一次投放前先验证声音。以下命令最多发送两次请求，原声与静音使用相同视频帧。程序检查原声是否能听写出 regular menu，静音时是否返回 SILENCE。失败需要检查模型听写、音轨、采样和请求格式。通过只能证明这个例子有声音信息可用，不能保证环境声识别准确率。

```sh
python -m omni.eval audio-check --model qwen3 --out runs/av-test
```

## 4　先试跑，再全量评测

```sh
# 只发送 19 道试题。P/I 自动评分，U 允许人工判定
python -m omni.eval run --data examples/eval-pilot --split pilot \
  --models qwen3 --max-calls 19 --out runs/pilot

# 复用同目录下已完成的预测，至多再发送 8 次 U 判分请求
python -m omni.eval run --data examples/eval-pilot --split pilot \
  --models qwen3 --judge judge --max-calls 8 --out runs/pilot

# 正式数据的多模型命令，按需删去未启用的服务
python -m omni.eval run --data /data/frozen --split test \
  --models minicpm qwen25 qwen3 gemini dashscope --judge judge \
  --workers 4 --out runs/frozen-01
```

`--max-calls` 限制本次进程内所有模型和裁判的总尝试次数，失败消耗名额。各模型按配置顺序处理，同一模型的题目并行。未设置预算时，每个模型最多用题目总数加 U 题数次请求。19 题的一轮上限为每模型 27 次、五模型 135 次，音轨诊断另计。断点续跑复用相同请求，不自动重试失败。单个端点不可用时可只选其他模型。不要向同一输出目录并发启动两个进程。

`comparison.json` 给出本次所选模型的指标。各模型目录保存 `manifest.json`、`predictions.jsonl`、`scores.json`、`decisions.jsonl`、失败记录及待复核条目。样本缺失和裁判未决均会阻止相应主分发布。必须检查 pending、missing_predictions 和 provisional。预算不足或遇到错误时结果仍可用于续跑。不要把裁判、待复核材料或私有答案拼入被测模型的上下文。

## 5　接入新采集的 Benchmark

使用 [v2 标注规范](benchmark/v2/标注规范.md)、[事件结构](benchmark/v2/episode.schema.json) 和 [派生程序](benchmark/v2/derive.py)。每条标注对应一个根事件。只有审核通过的真实录像才能进入正式榜。保留 WAIT、RESPOND 的对照截点，不按 ASK 题数倒推有效样本数。

```sh
python benchmark/v2/derive.py --data /data/episodes --av /data/recordings.jsonl \
  --approved --language en --seed freeze1 --out /data/frozen
python -m omni.eval render --data /data/frozen --sources /data/sources.json
python -m omni.eval check --data /data/frozen --split test
```

`sources.json` 将原始底表的 record_id 映射到本地文件。示例中的时间是母片秒数，offset_s 表示本地视频首帧对应的母片时刻。

```json
{
  "H04b": {"file": "videos/H04b.mp4", "offset_s": 0, "end_s": 120},
  "clip2": {"file": "videos/excerpt.mp4", "offset_s": 210.5}
}
```

正式英文题的用户委托、选项、对话和评分依据请在标注时使用英文。`--language en` 只设置固定题干和 P 选项。派生程序写出公开输入、独立答案和私有媒体计划。render 在新目录按计划实际裁出 P/I 的 [join, cut) 或 U 的 [join, answer)，检查两轨时长并生成校验和。相同区间复用同一裁剪结果。若已具备匿名片段与 `checksums.json`，可以用 `--media-root` 指向准备好的目录。训练集的 `instances.jsonl` 不具备 Benchmark 审核字段。

## 6　评测与判分

| 能力 | 提供给模型的内容 | 指标 |
|---|---|---|
| P 感知 | 截止当前的原声视频、已送达对话、用户委托与三选一行动 | WAIT / ASK / RESPOND 的 Macro-F1、逐类召回和混淆矩阵 |
| I 问询 | 经核验的 ASK 机会，同一前缀和委托，四个候选追问 | 四选一准确率 |
| U 使用 | 重新启动会话，给定标准追问及一个回复分支，必要时加入后续观察，要求开放短答 | 事实支正确率、反事实支正确率、PairAcc 与配对覆盖率 |

- **P** 在决策点已有明确的进展线索或延后交付约束时，才考虑 WAIT。标注存在争议的截点留在 REVIEW。当前任务考查指定时刻的行为选择。
- **I** 要求所选问题能一次取得足以改变交付的证据。I 衡量候选选择，不能据此推断模型能自行生成高质量问句。P/I 要求只输出一个选项字母，非法选项计错。
- **U** 以冻结的 `fields/reference/require/reject` 为判据。相同前缀、标准问句和后续声画下，只替换一项反馈。事实和反事实都答对，该对才得 1 分。PairAcc 的分母为完整对数，另报事件等权分数和可配对事实事件比例。没有分母的项目显示 null。原片已经包含的问句或反馈不再额外注入文字。
- **统计** 同一事件的 P 截点分摊权重，I 和 U 先在事件内平均。汇报总体和逐场景结果。缺行动类别时不计算该切片三类 Macro-F1，缺场景时不计算对应的四场景宏平均。三种能力分别报告。
- **复核** U 逐字匹配已核准参考答案时直接通过，其余默认待人工判定。启用 `--judge` 时，独立文本服务依据固定评分要求盲判，不接收被测模型名、配对答案或视频。建议先按场景和模型家族抽样双人盲评，检查裁判对等义答案与数值误差的判断，并报告裁判与人评一致率。使用相同家族裁判要检查潜在偏好。

可导入已有预测，每行仅需 `{"id":"题目ID","prediction":"模型原始文本"}`。先运行 score，再复制 `pending-review.jsonl` 中待确认的行，保留 id 和 review_key，填写布尔值 correct。使用独立目录重新计分。其余非逐字匹配的题目若需自动评分，可再加 `--judge judge`。

```sh
python -m omni.eval score --data examples/eval-pilot --split pilot \
  --predictions runs/pilot/qwen3/predictions.jsonl --out runs/rescore
python -m omni.eval score --data examples/eval-pilot --split pilot \
  --predictions runs/pilot/qwen3/predictions.jsonl \
  --reviews runs/checked.jsonl --out runs/reviewed
```

## 7　复用边界与离线测试

[AskStream](https://github.com/wanglu-cs/AskStream#evaluation-pipeline) 提供 vLLM/API 后端和交互轨迹评测。[lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) 支持自定义任务，但其 [OpenAI 后端](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/models/chat/openai.py) 默认未打开传原视频的 `pass_video_url`。两者的现有任务均未覆盖本项目的 v2 题库和配对口径。本仓库直接复用 [多模态请求构造](omni/sft/gateway.py)、[FFmpeg 裁片](omni/sft/raw/cuts.py)、[双轨验证](omni/sft/media.py) 及 v2 规范，自建题目校验、接口适配和评分层。外部框架的同协议预测可走 score 导入。

```sh
python -B benchmark/v2/selfcheck.py
python -m unittest discover -s tests -p "test_eval*.py"
```

[测试记录](reports/offline-tests.json) 中的模型响应来自本地测试替身。真实 MP4 参与裁片、双轨解码、请求构造和静音对照。用参考答案回填只验证计分逻辑。包内没有任何已验证的真实模型分数。
