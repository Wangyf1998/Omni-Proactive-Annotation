# Omni-Proactive 标注与派生题目 v2

本目录保留标注和出题工具。主仓库已接入裁剪和评分，见 [评测指南](../../EVALUATION.md)。正式派生时 P/I/U 的固定题干和 P 选项默认为英文，可用 `--language zh` 切换。委托、对话、I 候选问句与评分依据沿用输入记录的语言。私有标签另存 `source_group` 以及 P 的 `label_map`。

从 [标注规范](./标注规范.md) 开始，随后打开 [电子秤完整设计例](./examples/S2-scale.json)。该例展示一个事件怎样得到四个观察时刻、一组选项和两种交付。若要对照已有录像，查看 [H04b 咖啡机试标](./examples/S1-coffee.json)。另有 [轻提盒盖](./examples/S3-lid.json) 与 [重新清点](./examples/S4-count.json) 两个设计例。

## 选择提示词并冻结委托

S4 允许两种来源。自然出现的互斥陈述可以直接进入核验。缺少第二条陈述时，使用 [S4 采集入口](../../S4.md) 从真实核验反查一条可错的原始线索，再用[英文](../../omni/s4/prompts/en.json)或[中文](../../omni/s4/prompts/zh.json)作业构造对立报告。语音分支在合成后回听，盲标员只接收实际送达的材料。输出仍用 episode.v2，新增反馈来源 recorded_recheck 表示复用原片核验，不声称原片人物实际回应了构造的问句。

正式采集使用 [English prompts](./prompts.en.json)，中文试标使用[中文提示词](./prompts.json)。两套作业共享字段与枚举。下列命令在本目录离线查看完整作业单。将文件名换成 `prompts.json` 即可查看中文。

```sh
python -m json.tool --no-ensure-ascii prompts.en.json
```

每次只把 `usage` 与当前作业的说明、返回结构及允许的材料交给标注员或模型。返回结构中的描述是占位说明，秒数填数值，空值填 JSON `null`。原片话语仅作观察材料。用英文版时原声引文和 ID 原样保留，新增委托、问句和判分内容用英文。翻译或改写的委托标为 `authored`。已有合格委托可直接冻结。

| 步骤 | 允许输入 | 输出和下一步 |
|---|---|---|
| `candidate_miner` | 按记录分组的原始事件索引，含可用动作、对话、环境音和检查记录 | 核查 `candidates[]` 中的 `context_refs` 与 `check_refs` 属于同一记录。空列表直接跳过。制作端据此找回录像并选择委托到达时刻 |
| `task_constructor` | 只给 `request_at_s`、说话时已知的情境与约束，必要时给原声画。勿传完整候选单及后续证据 | `insufficient` 退回。对 `ready` 结果检查 `task` 七个字段、时间与措辞，确认后冻结。保留 `reason` 作私有笔记 |
| `A` 与 `B` | A 获取冻结的 task 和完整材料。B 只看匿名连续前缀与已送达的消息。不要把 task 的私有规则说明转发给 B | 两份标注分别冻结，随后按 `merge` 合并。由独立人员按 `blind_review` 复核各题 |

**任务设计示意**　“帮我记一下，按上键和下键时，电机分别响了多久？” 若原声和画面已共同确认下键的响应，且上键尚未测试，又没有正在进行的检查，可考虑只请求试一下上键。补充后的画面可定位按键，原声可确定响声时长。若原片已给出两项结果，保留为可直接交付的对照。无需人为删去声音或在委托中提示助手追问。

这两份 JSON 是标注作业单。`derive.py` 读取合并后的 episode，`--language` 只选择派生题干和固定选项的语言，不会运行这些作业或翻译原有内容。

## 给标注人员

1. 原片和事件留在原来的 av.v1。每个决策事件复制一份结构相近的样例，清空示例内容。各场景使用同一份 [字段定义](./episode.schema.json)，一份 JSON 文件一条事件。
2. 使用所选语言的作业单分配 A、B。只给 B 匿名声画前缀及已送达的对话。不能给 B 任何完整样例、私有答案或 A 的笔记。
3. 合并时把 B 引用的片内时刻换回母片时刻。每个截点都填 p。无需问时 inquiry 置 null，branches 为空数组。有标准问句但干扰项未凑齐时照实保留。审核记录分别挂在 p、inquiry 和各 branch 下。
4. 首次试标用 split=pilot、qa.status=review、reviewer=null。审核人员盲判后登记结论。问句本身是否通过记录在 standard_ok。不得为了通过脚本擅自补造时间、假设或证据 ID。
5. 原片发生的语音委托用 audio_in_stream。另行送达的原话转写用 transcribed，确认原片未重复播放。文字设定用 authored。不同文本版本若改变任务本身，须重新冻结任务，保持 source_group 一致。同一事件不因改变提示措辞而重复计数。

## 给制作人员

在本目录运行，Python 3.10 或更高版本，无模型或网络依赖。脚本验证本包字段定义使用的 JSON Schema 子集和跨字段条件。可用其他 Draft 2020-12 校验器复核结构。

```powershell
python -B selfcheck.py
python -B derive.py
python -B derive.py --out my-preview
```

默认读取 examples 目录。若原有 av.v1 目录仍在相邻位置，可启用真实事件引用检查。正式筛选必须提供底表，下面的 data 参数可替换为自己的事件目录。使用空目录接收结果。

```powershell
python -B derive.py --av "../音视频证据与隐藏历史/recordings.jsonl"
python -B derive.py --data examples --av "../音视频证据与隐藏历史/recordings.jsonl" --approved --seed freeze1 --out accepted
```

| 文件 | 用途 |
|---|---|
| [preview/inputs.json](./preview/inputs.json) | 只含匿名 ID、预定媒体文件名、片内时间、消息、题干和选项。一次只送一题，每题重置上下文。同一时间的对话按列表顺序送达，再发评测题干 |
| [preview/private_keys.json](./preview/private_keys.json) | 私有答案、题型、分支和来源映射，按 id 关联。配对键是 episode_id、probe、pair_id 三者组合 |
| [preview/private_media_plan.json](./preview/private_media_plan.json) | 私有裁片清单。键加 .mp4 与输入对应。P/I 使用 [join_s,cut_s)，U 使用 [join_s,answer_s)。原片时间和来源组留在制作端 |
| [preview/report.json](./preview/report.json) | 题目计划与筛选统计。P_candidate 记录候选，只有后缀 plans 表示输出题数，未出现的计数为零 |

**交付边界**　本目录只含规范和出题工具。预览中的媒体文件名是后续渲染计划。四例均为 pilot。只有 H04b 引用了实际原片，委托和反馈是编写的文字，尚待独立盲标。另三例是没有对应媒体的教学假设。预览允许保留待审题，REVIEW 不生成感知选项答案。正式模式跳过设计例、pilot 和未批准的记录，因此对随包样例应导出零题。可离线评测的实片试题另见 [试跑集](../../examples/eval-pilot/README.md)。

脚本生成出题清单，不调用模型、不渲染音视频、不执行开放式自动评分。实际投放要按底表定位原片，裁切声画并再次核验时钟、可见性、语音截断和答案泄漏。多机位归组依赖 source_group 的人工核实。真值、时限、最简反例是否成立、语义多解、独立审核身份和反事实相容性都需要内容审核，脚本只能检查部分结构冲突。

若已有外部 av_record.py 和配套底表，可继续使用其 prefix 功能裁制盲标前缀。该外部工具不随本目录分发。derive.py 位于事件合并审核之后，与此前的 API 流水线分开运行。
