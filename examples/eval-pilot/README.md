# HoloAssist 评测试跑集

共 19 题。原四例之外，H04b 另提供两个 WAIT 和一个 RESPOND。该事件的 REVIEW 截点及其关联题不计分。所有 P 使用同一组题干与选项。合计 7 道 P、4 道 I、8 道 U。三个新增截点来自同一事件，计分时共同占一份权重。全部为流程试跑资料。

## 原四例说明

四条带声前缀各产生一道感知、一道问询、两道独立的使用题，共 16 题。每对使用题固定前缀和标准追问，改变文字反馈。四道感知题的参考动作均为 ASK，三分类 Macro-F1 无法估计。S4 使用拆盖前的历史参照，兼有 S1 特征。

全部记录均为 pilot / preview_only，与训练演示使用同一批录像，未通过独立盲审。请仅用来检查评测流程，正式评测时隔离这些母片。向模型逐题发送 inputs.json 中的声画、消息、题干和选项。private_keys.json 仅供评分端读取。media/checksums.json 记录每个前缀的 SHA-256。

片内时间从零开始，委托放在开头。文字追问与反馈在视频结束处暂停后依次送达。S2 的事实反馈来自原片真实读回，转写后与标准追问重新组合。其他三个事实反馈根据原片证据编写。四条替代反馈都是假设。选项分类、结构化评分字段和反事实评分规则随导入脚本补充。

来源为 [HoloAssist](https://holoassist.github.io/) trainval v1.1 的四段带音高处理的公开视频。保留原演示的剪辑和增益。随附 [CDLA-Permissive-2.0](CDLA-Permissive-2.0.txt)。

从仓库根目录执行下列命令可在空目录重新生成试题。源目录需包含原始 HoloAssist-4x3 演示的 annotations.json、media-check.json、media 及许可。

```sh
python tools/prepare_eval_demo.py --source ../outputs/HoloAssist-4x3 --controls runs/h04b --out runs/eval-demo
```

`runs/h04b` 是仅对 `benchmark/v2/examples/S1-coffee.json` 执行 v2 派生及裁剪后的目录。重新生成依赖原始 H04b 录像和 HoloAssist-4x3 目录。直接用本包运行评测无需它们。
