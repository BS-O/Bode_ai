
## 强化记录（2026-12-09 ~ 12-14）

主训练停在 step 5000（val 2.9666 后回升到 3.19，开始过拟合），之后做了三轮强化，
全部从上一轮的 best.pt 初始化、步数归零、优化器重置：

| 轮次 | 数据 | 步数 / lr | val | 结果 |
|---|---|---|---|---|
| ft1 | 2 万条 Bode 问答 + 2500 回放，答案掩码 | 400 / 1e-4 | 0.0033 | 身份问答基本正确，`你会做什么`/`1+1` 仍错 |
| ft2 | 2 万条（`你会做什么` x5）+ 8 条算术 + 8000 回放，答案掩码 | 300 / 4e-5 | 0.0049 | 15 道问答全对，但**故事能力退化到一句** |
| ft3 | 1.2 万条问答 + 2.5 万篇故事/维基，**不掩码** | 300 / 1.5e-5 | 3.30（通用 LM loss） | 问答保留，故事续写恢复 |

关键教训：`--use_answer_mask` 只对 `答：` 行算 loss，回放文档 mask=0 **不参与训练**，
所以纯掩码强化做多了会把模型变成问答机（只会答一句然后 EOS）。ft3 用不掩码 + 极低
学习率把语言建模能力找回，代价是个别身份题（如「你是男孩还是女孩」）在模型里重新变模糊，
但这些都在问答库里，由检索层兜底。

当前推荐权重：`runs\bode_ft3\best.pt`（tokenizer 用 `data\bode_ft3_bin\tokenizer.json`）。

## 检索外壳：tools/bode_chat.py

35M 模型不适合开放问答，所以最外层加了一个检索：

1. 规范化后精确匹配（去标点、空格、大小写、`问：` 前缀）→ 返回标准答案
2. 包含匹配 + difflib 模糊匹配（阈值 0.6）→ 覆盖「你叫啥」「你几岁」「天气如何」
3. 没命中：含「故事」/「从前」→ 故事续写模式；否则默认礼貌拒答
4. `--model_chat` 才让模型自由回答开放问题（效果有限）

```powershell
# 交互（默认：检索 + 故事）
.\.venv\Scripts\python.exe tools\bode_chat.py
# 单条
.\.venv\Scripts\python.exe tools\bode_chat.py --ask "你是谁"
# 纯检索，秒回
.\.venv\Scripts\python.exe tools\bode_chat.py --no_model --ask "你会做什么？"
```

交互内命令：`/model off` `/model on` `/debug` `quit`。

## 磁盘与清理

checkpoint 每个约 408 MB（含 AdamW 状态）。已删除 `runs\smoke`、`runs\smoke35`
（冒烟测试）和 `runs\base\best.pt`（step 2500 中间档，step 5000 的 `ckpt.pt` 保留）。
