# 从第一人称音视频到流式追问 SFT

**研究目标**是让助手在承接任务时知道何时需要开口、需要向用户索取什么事实，以及何时已经有依据交付。默认正式采集使用英文。运行前在能够访问数据的服务器准备 Python 3.10+、带 H.264 与 AAC 编解码的 FFmpeg 和两个兼容 Chat Completions 的推理服务。

## 从原始数据开始

[验证记录](RAW-VALIDATION.md)列出了各个数据集的候选数量、真实音视频裁剪结果和模拟推理测试的范围。

只需指定已解压数据所在目录、声画模型和文本模型的服务地址及模型名。一个总目录可以同时包含三套数据。分开存放时，`--dataset-root` 后面可以跟多个目录。文本模型同时负责批量筛选和交互构造。

```sh
python -m pip install -r requirements-sft.txt
python -m omni.sft raw --dataset-root /data/ego \
  --evidence-model tencent/WeMM-Video-35BA3B --evidence-base-url http://127.0.0.1:8000/v1 \
  --interaction-model deepseek-ai/DeepSeek-V4.1-Flash-1214 --interaction-base-url http://127.0.0.1:8001/v1
```

预填了上面的推荐配置。使用自定义模型别名时，请标明声画协议，如 `--evidence-media-format video_url+wemm`。服务的密钥只取自指定环境变量。模型部署条件与可替换的后端见 [英文 README](README.md)。

| 数据集 | 需要准备的原始标注与视频 | 优先寻找的证据 |
|---|---|---|
| HoloAssist | 含 `video_name` 和 `events` 的 JSON 数组，以及每个录像目录下的 `Export_py/Video_pitchshift.mp4` | 操作历史、请求展示与读回、测试、对话冲突和复查 |
| HD-EPIC | 官方 v1 的 `HD_EPIC_Narrations.pkl` 或相同字段 CSV，以及 `Videos/Pxx/录像ID.mp4`。可补充 `HD_EPIC_Sounds.csv` 和 `complete_recipes.json` | 配料、状态合并、属性展示和测量 |
| CaptainCook4D | `complete_step_annotations.json`，以及 GoPro 的 `录像ID_360p.mp4` 或 `录像ID_4K.mp4` | 有时间依据的操作依赖和检查步骤 |

程序读取本地文件，不自动申请数据许可、下载或解压数据集。视频须包含音轨。HD-EPIC 的其他 pickle 版本可改用官方字段 CSV，当前不拼接单独存放的 HDF5 原始音频。

```text
原始声画与标注 → 统一事件表 → S1 至 S4 规则召回和去重
         ↓
文本模型按批次返回值得取证的候选 ID
         ↓
FFmpeg 裁剪上下文并验证声画
         ↓
Omni 模型提取客观事实与首次可确认时间
         ↓
文本模型构造委托、证据分组、追问、反馈和回答
         ↓
根据证据 ID 收窄区间，物理裁出首轮、补充和完整对照
         ↓
逐步标发言与静默，生成 SFT 窗口和审核记录
```

默认每套数据、每条录像、每类场景最多保留两条相隔至少 8 秒的提议，可用 `--per-video` 调整。小批量先在场景间轮换，再在数据集间轮换。S4 有两条路径，后续复查用 `recheck`，历史画面用 `replay`，后者单独待复核。错误标签不能单独成立 S4。

**候选和委托怎么选。** 在 `index.jsonl` 的 `rule` 字段中，`operator_readback` 表示疑似操作者主动读回（S2），`check_with_response` 表示某次操作附近有设备声索引或操作者报告（S3）。密集片段会优先保留锚点和邻近的动作、语音、声音事件。索引中没有音效标签仍可进入声画核验。现有四类场景都能利用声音，也都可以保留有价值的视觉任务。

以“帮我记下两个按键分别有什么反应”为例。若下键已经按过且能听出对应的响应，上键尚未测试，当前也没人准备继续测试，可请求“能试一下上键吗？”补充片段要保留上键画面和实际响应。两者归属不清时放弃这条任务。若先前的口头报告已经给足信息，不再构造重复追问。避免人为静音、假设收音故障或把响应内容抄到输入文字中。

查看 `index_summary.json` 的 `by_rule` 可以确认各条规则命中了多少条候选。正式采集使用下方英文提示。无需额外调用模型做逐条静音对照。更换提示词后，相应缓存键会变化。新旧批次对比请使用不同的 `--out` 目录。

**请求预算**由三项共同消耗。默认每 8 个候选做一次语义筛选，每个入选候选最多再发 2 次请求。没有指定 `--limit` 和 `--max-calls` 时会处理所有候选。首次验证可加 `--limit 4 --max-calls 9`。只使用规则筛选可指定 `--selection rules`，这仍然会执行声画取证和交互构造。

```sh
# 只统计原始标注候选，无模型请求
python -m omni.sft raw --dataset-root /data/ego --index-only --out runs/index
# 离线校验真实裁片，无模型请求
python -m omni.sft raw --dataset-root /data/ego --prepare-only --limit 12 --out runs/cuts
# 用交接包自带的原始事件节选试跑四类场景，无需完整数据集
python tools/raw_example.py
python -m omni.sft raw --dataset-root runs/raw-source-example --prepare-only --limit 4 --out runs/smoke
```

`--index-only` 统计时保留无本地视频的记录。实际裁剪和正式标注只使用已匹配到视频的候选。完整采集结果在 `runs/raw/`。先看 `index_summary.json`、`missing_media.jsonl` 和 `index.jsonl`，再看 `summary.json`、`README.md` 与 `timeline.html`。`candidates.jsonl` 在完整采集中保存裁剪后的样本，`media/` 存放实际片段。重启时保留同一目录即可复用已通过验证的阶段。不同实验请分目录。

[LangGraph](https://docs.langchain.com/oss/python/langgraph/workflows-agents) 管理状态传递与短路。两个生成节点均可返回 `insufficient`，后续节点随即停止。证据模型读取完整取证素材和原事件索引。交互模型只接收事实表、片段范围及任务条件。程序负责取文件、对齐、分流和打包，无额外裁判模型。

| 角色 | 正式英文版（默认） | 中文调试版 |
|---|---|---|
| 批量候选筛选 | [Miner](omni/sft/prompts/en/miner.txt) | [候选筛选](omni/sft/prompts/zh/miner.txt) |
| 声画证据 | [Evidence](omni/sft/prompts/en/evidence.txt) | [证据提取](omni/sft/prompts/zh/evidence.txt) |
| 交互构造 | [Interaction](omni/sft/prompts/en/interaction.txt) | [交互构造](omni/sft/prompts/zh/interaction.txt) |

解压完整交接包后，先读 [英文运行手册](README.md)。默认使用英文提示词、英文候选约束、英文回复和英文时间轴。加 `--language zh` 可调试中文，结果与缓存自动隔离在输出目录的 `zh/` 下。语言检查只检查文本。原始声画保持不变。

## 1 · 先看四条已有记录

以下命令从仓库根目录执行。使用 Python 3.10+，正式生成时确保 `ffmpeg` 在 PATH 中，或指定 `--ffmpeg`。已有 HoloAssist-SFT 目录包含 `records/`、`media/` 和 `media_manifest.json`。

```shell
python -m pip install -r requirements-sft.txt
python -m omni.sft replay --out runs/sft --preview 4
python -m omni.sft prepare --out runs/sft
python -m omni.sft prepare --out runs/sft --with-evidence
```

打开 `runs/sft/replay/timeline.html`。页面引用原片，移动目录时保留相对路径或重新生成。回放沿用人工示范，所有模型请求计数为零。它验证输入、时间标注、证据恢复和导出是否连通。模型标注质量须另行试跑。

| 场景 | 追问时可见内容 | 恢复方式 | 首次追问步 → 回答步 | 母片决策块末端 |
|---|---|---|---|---|
| S1 历史 | 加奶，缺少此前倒包的动作 | 用户依据历史重构一句回复 | 16 → 17 | 143.28 s → 文本事件 |
| S2 视角 | 有点击指令，屏幕不可见 | 只恢复原始读回，排除指导者的提问 | 9 → 12 | 248.56 → 255.32 s |
| S3 实测 | 拨杆操作，未测上键 | 按上键的实测画面和原声 | 10 → 15 | 173.84 → 204.52 s |
| S4 冲突 | 保留两段相互矛盾的判断 | 用户提供拆盖前的回放 | 15 → 17 | 193.16 → 34.60 s |

S4 的原片位置回跳，输入步号依然递增。这条样本同时涉及历史缺失，保留在待复核文件。S1 的用户回复没有实录声音，不给它虚构母片秒数。这些委托和助手语句均为构造内容。

## 2 · 配置模型

复制 `sft.example.ini` 为 `sft.local.ini`。两个节点各自有 `base_url`、`model` 和 `api_key_env`，最后一项只填已配置的环境变量名。无鉴权的本机服务留空。下例混用两个服务，运行前替换示例值。

```ini
[evidence]
base_url = http://127.0.0.1:8000/v1
model = YOUR_SERVED_OMNI_ID
api_key_env =
media_format = video_url+embedded_audio

[interaction]
base_url = https://gateway.example.org/v1
model = YOUR_TEXT_MODEL_ID
api_key_env = SFT_LLM_API_KEY
```

客户端调用 [vLLM 的 OpenAI 兼容 Chat Completions 接口](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/)。使用本机服务时，需先启动相应推理服务，并把 `model` 写成实际提供的模型 ID。HTTP 明文仅限回环地址。支持 HTTPS 网关。云端仅提供原生私有协议时，需要先提供兼容端点。`json_mode` 在服务支持 `response_format` 时可打开。默认不开启，服务仍须返回完整 JSON。

| `media_format` | 请求内容 | 适用条件 |
|---|---|---|
| `auto` | 根据模型 ID 选择下列协议 | 标准 WeMM 或 Qwen Omni 名称。自定义别名需显式指定 |
| `video_url+wemm` | 在 `video_url` 内加 `use_audio=true` | [腾讯 WeMM 的专用 vLLM 服务](https://huggingface.co/tencent/WeMM-Video-35BA3B#serving) |
| `video_url+embedded_audio` | 带声 MP4 和 `mm_processor_kwargs.use_audio_in_video=true` | [支持此参数的 Omni 后端](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen2_5_omni/) |
| `video_url+audio` | MP4 和另行提取的 16 kHz 单声道 WAV | 后端支持同次请求接收 [video_url 和 input_audio](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)，视频通道只解析画面 |
| `video_url` | 原始带声 MP4 | 后端明确承诺自动处理音轨 |

服务是否真正理解音轨仍需实测。S4 的取证请求包含两段视频，后端也需允许该数量的多模态输入。没有自动降级到纯视觉的分支。`max_media_mb` 约束编码前素材总大小，网关另有请求体限制时需预留 Base64 空间。

## 3 · 正式生成

从完整原始数据起步使用 `raw`。已准备好的四条示范使用 `collect`，已有自定义候选和切片使用 `run`。下面两行是四条示范的两种试跑方式，分别使用完整生成和复用人工事实表。

```shell
python -m omni.sft collect --out runs/generated --workers 2 --max-calls 8
python -m omni.sft collect --with-evidence --out runs/reused --workers 2 --max-calls 4
```

- `--max-calls` 是本次进程所有候选和节点共享的 HTTP 上限，包含失败请求。本机端点也计数。它与旧版 benchmark 的累计账本独立。无自动重试、模型探测或服务切换。
- `--with-evidence` 只读取交互节点配置。`--workers` 并行处理候选，单条内部按依赖顺序执行。`--limit` 限制候选数。`--prompts` 可切换两份同名提示词所在目录。
- 同一输出目录复用 `cache/`。模型、端点、提示词和节点实际输入参与缓存键。只改交互提示词会复用已通过校验的事实表。换 `--seed` 可重采训练窗口。重跑会重写本次汇总文件，保留缓存。不同实验建议使用独立目录。
- 新数据按 `candidates.jsonl` 的每行结构组织。`id` 是候选唯一编号，`dataset` 和 `video_id` 标识母片。事件含 `id`，可带 `start_s/end_s/verb/obj/speaker/words/source_comment`。`focus` 提供观察重点，`task_constraint` 约束任务。`query_s` 可选，表示已有委托完整到达的母片时刻。
- `files` 至少含 `context`、`prefix`、`supplement`，每项保存相对 `--media-root` 的 `file` 和母片时间 `range_s=[start,end)`。`continuous` 需要额外的 `full`。`report/test` 的补充在首轮之后，`continuous/replay` 的补充在首轮之前。不要把整条母片伪装成已裁切文件。存在配套清单时比对 SHA-256、母片和时间，其他情况用 FFmpeg 解码校验双轨与时长。仅凭时长无法验证裁切的绝对位置。

## 4 · 何时发言

[ALIVE §3.3、§4.1](https://arxiv.org/pdf/2611.21366#page=5) 先定位候选区间，再用前后文细化最早可确认的观测，按因果顺序对齐用户消息、反馈和回复。每个决策位置预测 `R` 或 `S`。策略由后续文字表达。本文对声画输入做以下适配。

| 标签 | 来源与计算 |
|---|---|
| `time_s` 与 `ready_s` | 第一项记录一段事实覆盖的母片区间或关键帧。第二项表示仅依赖已到达信息，首次足以确认整个事实的母片秒数。无法细化的旧区间按末端保守对齐，并记录回退 ID。 |
| `t0` | 请求到达后的首次决策步。优先用 `query_s`，否则按 `query_anchor_ids` 全部成立的时间合成委托。旧记录用全部可见 ID 充当锚点。接入前没有这条委托的步骤标静默。 |
| `t1` | 信息回复首次可用的步骤。S1 在追问后插入一次文本到达事件，S2 以实际读回为准。 |
| `t_star` | 新观测已支持回答的首个输入步。S3 需同时能确认按钮和连续声音，S4 需能确认回放中的相对方向。 |
| `direct` | 用户委托在证据完整时到达，在同一步直接回答。 |

当有两种尚未消除的状态且需要一次交互时，`t0` 标 `R + ask`。请求已经发出、证据尚未充分的步标 `S`。在 `t1` 或 `t_star` 标 `R + answer`。交付后恢复 `S`。若首次决策时用户已在主动获取证据且只需等待，当前 ASK 生成提示词要求跳过。该数据训练的是**给定委托到达时刻的决策和补充后的响应**，仍缺少长任务执行中自行选择首次追问时机的独立监督。

**S3 的实际对齐**。上键按压证据覆盖 200.20–204.035 秒，连续嗡鸣约在 200.52–203.80 秒。仅判断满两秒，202.52 秒已到阈值。当前回答还陈述总时长，因此保留完整声响，旧动作区间取末端后两项都就绪于 204.035 秒。补充片段从 199.52 秒开始，下一完整观测块末端为 204.52 秒，即轨迹第 15 步。原片中间跳过的时段不生成伪静默标签。

[ALIVE §5.1–5.2](https://arxiv.org/pdf/2611.21366#page=10) 的采样设置与评测容忍区间用途不同。这里使用约一秒一个声画决策块，每段保留短尾。`step` 是输入序号，`source_interval` 是母片时间，`clip_interval` 是实际文件内时间。素材拼接和纯文本事件会让这三者不同。原论文评测中部分任务允许前后一决策步的误差，训练不把证据到达前的步标为正确回答。

## 5 · 训练输入与损失

| 文件 | 内容 |
|---|---|
| `scripts.jsonl` | 每条合格事件两段完整脚本，追问、等待、交付和直接回答对照 |
| `instances.jsonl` | 每条四个窗口。`ask` 监督追问，`inactive` 在同图像、声音和比较时刻撤去委托并监督静默，`use` 监督使用反馈，`direct` 在完整证据下直接作答 |
| `review.jsonl` 与 `review_instances.jsonl` | 单独保留待核样本，不能混进常规训练 |
| `audit.jsonl` | 原始条件、证据、原因、调用来源和时间依据，仅供审查 |
| `summary.json` | 各状态数、两节点请求数和缓存命中数 |

窗口按 [ALIVE §4.1、图 3](https://arxiv.org/pdf/2611.21366#page=7) 以回答为中心，向后均匀采样 0–4 个位置，截止于下一回复前或轨迹末端。门控对照截止于比较位置。窗口长度从 10–30 内按可用长度均匀采样，不足 10 时全部保留。若裁切会丢失依赖的声画，程序向前扩展并标 `extended_for_evidence`。例如 S1 完整对照必须保留早先加料的关键帧。`inactive` 是无活跃任务的简单合成负例，未覆盖取消或多任务切换。

训练加载器按 `history` 和 `steps` 顺序工作。每步只解码 `inputs` 中当前 `clip_interval` 的画面与音频，先读输入再预测 `gate` 和可选 `response`。不能一次加载整个视频文件，也不要把 `variant`、未来步、事实表、时间原因或标准答案作为输入。按 `split_group` 中的数据集和母片划分训练与测试。

- 当前目标回复的门控和文本损失均开启。早先追问仅作历史，两个掩码为零。所有静默位置开启门控监督。
- `omni.sft.windows.batch_weights(batch)` 在实际组批后计算门控权重。有效回复为 1，静默为整批有效回复数除以静默数。纯静默窗口应与正例混合组批。
- 这是时间标注和模型无关的 SFT 中间格式。接入 MiniCPM-o 4.5 等双工训练器时，需映射真实的控制 token、音视频采样、文本分块和因果掩码。若训练语音输出，还需渲染并对齐语音及声学 token。原始 `R` 表示发言决策，不能把它直接当成整段讲话的持续时间。

离线测试可运行 `python -m unittest discover -s tests -p test_sft.py`。
