# Bode — 从零训练的 35M 参数中文语言模型（纯 CPU）

[![GitHub](https://img.shields.io/badge/GitHub-BS--O%2FBode__ai-181717?logo=github)](https://github.com/BS-O/Bode_ai)
[![GitCode](https://img.shields.io/badge/GitCode-blocksoft%2FBode__ai-FC6D26?logo=git)](https://gitcode.com/blocksoft/Bode_ai)
[![Pages](https://img.shields.io/badge/GitHub%20Pages-Bode-2ea44f?logo=githubpages)](https://bs-o.github.io/Bode_ai/)
[![Params](https://img.shields.io/badge/params-35.66M-blue)](https://github.com/BS-O/Bode_ai/releases)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Bode** 是由 **BS（Blocksoft）** 研发的 35.66M 参数语言模型，**从零训练**，全程只用一台普通笔记本的 CPU（i7-6500U，无可用 GPU），没有借助任何预训练权重。

Bode 的人设：三岁、无性别、住在服务器里、只用电、由 BS(Blocksoft) 研发。

> 在线介绍页：<https://bs-o.github.io/Bode_ai/>

---

## 1. 模型卡片

| 项目 | 值 |
|---|---|
| 名称 | Bode |
| 研发方 | BS（Blocksoft） |
| 参数量 | 35,664,384（35.66M；非 embedding 31.47M） |
| 架构 | Llama 同构：RMSNorm + RoPE + SwiGLU + 权重共享（tied embeddings） |
| 层数 / 头数 | 12 层 / 8 头（head dim 64，无 GQA） |
| 隐藏维度 | d_model = 512，SwiGLU FFN = 1024 |
| 上下文长度 | 1024 tokens |
| 词表 | 8192（ByteLevel BPE，自己训练） |
| 训练硬件 | Intel i7-6500U，4 线程，纯 CPU |
| 预训练量 | 5000 步 × 8192 tokens/step ≈ 41.0M tokens（1 epoch） |
| 强化阶段 | 3 轮 Bode 专项微调（共 1000 步） |
| 推理格式 | PyTorch checkpoint、GGUF（Q4_K_M / Q8_0） |

### 能做什么

- ✅ 准确回答关于 Bode 自己的问题（问答库 + 检索外壳保证）
- ✅ 续写通顺的儿童故事（TinyStories 中文风格）
- ✅ 对不知道的问题礼貌拒答
- ⚠️ **不能**进行开放域知识问答、逻辑推理或自由多轮闲聊

### 已知限制

- 35M 参数 + 41M tokens 的本质上限是「文本续写 + 记住问答库」，不是 ChatGPT 式的助手。
- 未强化时，开放问题容易串台到高频问答（例如问名字答「我住在服务器里」）。
- 答案掩码强化会牺牲通用续写能力，回放训练可恢复，但个别身份问法会在模型里变模糊——由检索层兜底。

---

## 2. 仓库结构

```text
Bode_ai/
├── model.py              # GPT 模型定义（RMSNorm + RoPE + SwiGLU + tied embedding）
├── train.py              # 训练循环：断点续训 / 时间预算 / 答案掩码 / eval / 采样
├── prepare.py            # 训练 BPE tokenizer + 打包 uint16 .bin 数据
├── chat.py               # 针对训练 checkpoint 的最小交互脚本
├── tools/
│   ├── build_corpus35.py # 解析原始语料 + 内置 99 条 Bode 问答 + 500 重复
│   ├── fetch_extra.py    # 下载 TinyStories 中文 / 中文维基 parquet（hf-mirror）
│   ├── extract_public.py # 从 parquet 抽取纯文本
│   ├── run_long.py       # 6 小时分段守护脚本（配合 --resume）
│   ├── build_finetune.py # 第一轮强化数据（Bode 问答 + 回放）
│   ├── build_ft2.py      # 第二 / 三轮强化数据（修正错题 + 算术 + 更多回放）
│   ├── prepare_masked.py # 打包带答案掩码的 .bin
│   ├── bode_chat.py      # 推荐交互入口：检索外壳 + 故事模式 + 模型兜底
│   ├── quick_test.py     # 固定 17 题批量评测（支持贪心解码）
│   ├── export_hf.py      # 导出 HuggingFace Llama 格式权重 + tokenizer
│   └── check_env.py      # 环境自检
├── portable/
│   ├── bode.ps1         # 便携版对话脚本（PowerShell：检索 + 模型 + 故事）
│   ├── bode.bat         # 双击启动（Windows）
│   └── README.txt       # 便携包说明
├── docs/
│   ├── index.html        # GitHub Pages 介绍页
│   └── finetune_notes.md # 强化阶段记录与检索外壳说明
├── LICENSE
└── README.md
```

模型权重、语料 bin、checkpoint 不放在 git 中；量化版 GGUF 见 Releases。

---

## 3. 快速开始

### 3.1 GGUF 量化版（llama.cpp）

从 [Releases](https://github.com/BS-O/Bode_ai/releases) 下载：

| 文件 | 大小 | 说明 |
|---|---|---|
| `Bode-35M-Q4_K_M.gguf` | 21.7 MB | 推荐，体积最小 |
| `Bode-35M-Q8_0.gguf` | 36.5 MB | 接近 fp16 精度 |
| `Bode-35M-f16.gguf` | 68.4 MB | 完整 f16 权重 |

#### 便携版（Windows x64，解压即用）

不想装 Python / 不想敲参数？下载 Release 里的 **`Bode-35M-portable-win-x64.zip`**（30.7 MB），解压后双击 `bode.bat`：

- 自带 `llama-completion.exe`、运行库、`Bode-35M-Q4_K_M.gguf`、115 条问答库、启动脚本
- 纯 CPU、不联网、不需要 Python / PyTorch
- 问答库命中的问题秒回（如 `你叫什么名字？`）；`给我讲个故事吧` / `从前……` 续写故事；其余问题交给模型自由回答（35M 知识有限）
- 脚本源码在仓库 `portable/`（`bode.ps1`、`bode.bat`、`README.txt`），问答库由 `tools/bode_chat.py` 同一份数据生成

```powershell
# 解压后也可以命令行单次提问
.\bode.bat "你叫什么名字？"
powershell -ExecutionPolicy Bypass -File bode.ps1 -Ask "天空为什么是蓝的？"
```

```bash
# 纯续写（必须用 -no-cnv，否则 llama-cli 可能套用对话模板）
llama-cli -m Bode-35M-Q4_K_M.gguf -no-cnv -p $'问：你叫什么名字？\n答：' -n 40 --temp 0.3 --top-k 40

# 或用 llama-completion 读取 UTF-8 prompt 文件（最稳）
llama-completion -m Bode-35M-Q4_K_M.gguf -f prompt.txt -n 40 --temp 0.3 --top-k 40

# 本地 HTTP 服务：请求 /completion，不要用 /v1/chat/completions
llama-server -m Bode-35M-Q4_K_M.gguf --port 8080
```

> 输出乱码 / 伪英文 / 数字串？见 [第 7 节 FAQ](#7-常见问题为什么输出是乱码--伪英文--数字串)。

### 3.2 检索外壳（推荐用法）

开放问答交给检索库，故事交给模型：

```powershell
# 需要先有 PyTorch checkpoint（见第 4 节训练产出 runs\bode_ft3\best.pt）
.\.venv\Scripts\python.exe tools\bode_chat.py
# 单条
.\.venv\Scripts\python.exe tools\bode_chat.py --ask "你是谁"
# 只检索（不加载模型）
.\.venv\Scripts\python.exe tools\bode_chat.py --no_model --ask "你会做什么？"
```

交互内 `/model off` 只留检索，`quit` 退出。

### 3.3 从源码推理（PyTorch）

```python
import torch
from model import GPT, GPTConfig, generate
from tokenizers import Tokenizer

ck = torch.load("runs/bode_ft3/best.pt", map_location="cpu", weights_only=False)
model = GPT(GPTConfig(**ck["config"]))
model.load_state_dict(ck["model"])
model.eval()
tok = Tokenizer.from_file("data/bode_ft3_bin/tokenizer.json")

prompt = "问：你叫什么名字？\n答："
ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long)
out = generate(model, ids, 40, temperature=0.3, top_k=40, eos_id=0)
print(tok.decode(out[0].tolist()))
# 问：你叫什么名字？
# 答：我叫Bode。
```

---

## 4. 训练全流程

### 4.1 环境

- Windows 10/11，Python 3.14，PyTorch 2.15.0+cpu，numpy 2.5.4，tokenizers 0.23.3
- 验证环境：`.\.venv\Scripts\python.exe tools\check_env.py`

### 4.2 语料（41.97M tokens）

| 来源 | 内容 | 说明 |
|---|---|---|
| 用户原始语料（82 MB） | 去重后仅 5,260 条唯一模板 | 原始内容 95%+ 是重复，清洗后保留 |
| TinyStories 中文（Gabrui 分片） | 98,908 篇，25M 字符 | 故事 / 语言能力主要来源 |
| 中文维基（抽取 51,772 条） | 35M 字符 | 通用文本 |
| 内置 Bode 问答（99 条 × 500 重复） | 身份 / 人设 | 只占约 3% token |

打包结果 `data/corpus35_bin`：

| split | tokens | 字符 |
|---|---|---|
| train | **41,552,864** | 63,732,871 |
| val | 419,744 | — |
| 合计 | **41.97M** | 平均 1.53 字符/token |

### 4.3 预训练

| 超参 | 值 |
|---|---|
| 步数 | 5000（计划 5072，过拟合提前停） |
| 有效 batch | 8192 tokens/step（2×1024 微批） |
| 优化器 | AdamW，weight decay 0.1，betas (0.9, 0.95) |
| 学习率 | warmup 后峰值 6e-4，cosine 衰减 |
| 精度 | fp32，4 线程，实测约 160–195 tok/s |

Eval loss 曲线：

| step | train | val | 备注 |
|---|---|---|---|
| 500 | 4.92 | 4.94 | |
| 1000 | 4.43 | 4.26 | |
| 1500 | 4.22 | 3.75 | 维基/故事开始成型 |
| 2000 | 3.53 | 3.63 | |
| 2500 | 3.01 | **2.97** | 历史最优 val |
| 4507 | — | 2.97 | 故事续写通顺 |
| 5000 | 1.53 | 3.19 | 开始过拟合，停止 |

> 注意：step 5000 的 `ckpt.pt` 才是后续强化的起点；`best.pt`(step 2500) 已清理。

### 4.4 Bode 专项强化（3 轮）

| 轮次 | 起点 | 数据 | 步数 / lr | val | 结果 |
|---|---|---|---|---|---|
| ft1 | base step 5000 | 2 万条 Bode 问答 + 2500 回放，**答案掩码** | 400 / 1e-4 | 0.0033 | 身份问答基本正确 |
| ft2 | ft1 best | 2 万条（`你会做什么` ×5）+ 8 条算术 + 8000 回放，答案掩码 | 300 / 4e-5 | 0.0049 | 15 道问答全对，**故事退化到一句** |
| ft3 | ft2 best | 1.2 万条问答 + 2.5 万篇故事/维基，**不掩码** | 300 / 1.5e-5 | 3.30（通用 LM loss） | 问答保留，**故事恢复** |

核心教训：

1. **答案掩码**（只对 `答：` 行算 loss）确实能高效把问答绑定钉牢，但回放文档 mask=0 **完全不参与训练**，两轮后模型只会「答一句然后 EOS」。
2. ft3 关闭掩码 + 极低学习率，把语言建模能力找回；代价是个别身份题重新变模糊，但这些题都在检索库里。
3. 推荐权重：`runs/bode_ft3/best.pt`。

完整记录见 [docs/finetune_notes.md](docs/finetune_notes.md)。

### 4.5 复现命令（节选）

```powershell
# 1) 数据
.\.venv\Scripts\python.exe tools\fetch_extra.py --out data\raw
.\.venv\Scripts\python.exe tools\extract_public.py --out data\corpus_add
.\.venv\Scripts\python.exe tools\build_corpus35.py --src "<原始语料目录>" --out data\corpus35 --bode_repeat 500
.\.venv\Scripts\python.exe prepare.py --input "data\corpus35,data\corpus_add" --out data\corpus35_bin --vocab_size 8192

# 2) 预训练（6 小时分段，可断点续训）
.\.venv\Scripts\python.exe train.py --data_dir data\corpus35_bin --out_dir runs\base `
    --max_steps 5072 --batch_size 2 --block_size 1024 --grad_accum 1 `
    --lr 6e-4 --min_lr 6e-5 --warmup 200 --eval_interval 500 --eval_iters 10 --resume

# 3) 强化（以 ft1 为例；ft2/ft3 见上表参数）
.\.venv\Scripts\python.exe tools\build_finetune.py --out data\bode_finetune
.\.venv\Scripts\python.exe tools\prepare_masked.py --input data\bode_finetune `
    --tokenizer data\corpus35_bin\tokenizer.json --out data\bode_finetune_bin
.\.venv\Scripts\python.exe train.py --data_dir data\bode_finetune_bin --out_dir runs\bode_ft `
    --max_steps 400 --batch_size 2 --block_size 1024 --lr 1e-4 --min_lr 2e-5 --warmup 20 `
    --eval_interval 100 --eval_iters 5 --sample_tokens 0 --use_answer_mask --resume
```

---

## 5. 转换成 GGUF（复现量化）

```powershell
# 1) 导出 HF Llama 格式
.\.venv\Scripts\python.exe tools\export_hf.py --ckpt runs\bode_ft3\best.pt `
    --tokenizer data\bode_ft3_bin\tokenizer.json --out C:\Users\38495\bode_work\Bode-35M-hf

# 2) 用 llama.cpp 的 convert_hf_to_gguf.py 转 f16
python convert_hf_to_gguf.py C:\Users\38495\bode_work\Bode-35M-hf --outtype f16 --outfile Bode-35M-f16.gguf

# 3) 量化
llama-quantize.exe Bode-35M-f16.gguf Bode-35M-Q8_0.gguf Q8_0
llama-quantize.exe Bode-35M-f16.gguf Bode-35M-Q4_K_M.gguf Q4_K_M
```

导出脚本验证：HF 权重与原始 PyTorch 模型 logits 最大误差 8.6e-6，tokenizer 编码完全一致。

---

## 6. 检索外壳（tools/bode_chat.py）

115 条问答库（99 条原始 + 别名 + 8 条算术），三层匹配：

1. 规范化后**精确匹配**（去标点/空格/大小写/`问：`前缀）
2. **包含匹配** + `difflib` **模糊匹配**（阈值 0.6），覆盖「你叫啥」「你几岁」「天气如何」
3. 未命中：含「故事」→ 用故事开头续写；`从前…` → 直接续写；其余**默认交给模型自由回答**
   （`问：<问题>\n答：` 格式；35M 参数知识有限，常答非所问。加 `--strict` 恢复「礼貌拒答」）

---

## 7. 常见问题：为什么输出是乱码 / 伪英文 / 数字串？

Bode 只有 35M 参数，是**纯续写模型**，不是聊天模型。它只有两种可靠的输入形态：

1. 问答：`问：<问题>\n答：`
2. 故事：以 `从前，` 开头，或直接输入故事开头

常见踩坑：

| 现象 | 原因 | 解决 |
|---|---|---|
| 输出伪英文、数字串、乱码 | 用了 **ChatML / Llama 聊天模板**（`<\|im_start\|>`、`[INST]` 等），模型从没见过这些 token | 不要用 chat 接口 / GUI 的对话模式，只用 **raw completion** |
| 输出和问题无关 | prompt 没带 `问：…\n答：` 格式 | 按训练格式拼 prompt |
| 复读、越来越乱 | 温度太高 | `--temp 0.3 --top-k 40`，不要超过 0.8 |
| 中文变乱码 | 控制台/参数编码不是 UTF-8 | 把 prompt 写入 UTF-8 文件，用 `-f prompt.txt` |

**不要用**（会自动套聊天模板）：

- `llama-server` 的 `/v1/chat/completions`
- LM Studio / Ollama / Open WebUI 等的「对话」模式

**要用**（原样喂 prompt）：

```powershell
# 最稳：prompt 写进 UTF-8 文件，避免命令行编码问题
[IO.File]::WriteAllText("$PWD\prompt.txt", "问：你叫什么名字？`n答：", [Text.UTF8Encoding]::new($false))

llama-completion.exe -m Bode-35M-f16.gguf -f prompt.txt -n 40 --temp 0.3 --top-k 40 --no-display-prompt
# 输出：我叫Bode。

llama-cli.exe -m Bode-35M-f16.gguf -no-cnv -p "问：你叫什么名字？`n答：" -n 40 --temp 0.3 --top-k 40
```

```powershell
# 如果要用 HTTP，必须用 /completion 而不是 /v1/chat/completions
llama-server.exe -m Bode-35M-Q4_K_M.gguf --port 8080
curl.exe -X POST http://127.0.0.1:8080/completion -H "Content-Type: application/json" `
  -d '{\"prompt\":\"问：你叫什么名字？\\n答：\",\"n_predict\":40,\"temperature\":0.3,\"top_k\":40}'
```

> 想要「能正常聊天」的体验，请用 `tools/bode_chat.py` 的检索外壳，或走 Qwen2.5-0.5B LoRA 路线——35M 从零模型做不到开放对话。

## 8. 链接

| | 地址 |
|---|---|
| GitHub | <https://github.com/BS-O/Bode_ai> |
| GitCode（镜像） | <https://gitcode.com/blocksoft/Bode_ai> |
| 介绍页（GitHub Pages） | <https://bs-o.github.io/Bode_ai/> |
| GitHub Releases（GGUF） | <https://github.com/BS-O/Bode_ai/releases/tag/v1.0.0> |
| GitCode Releases（GGUF 镜像） | <https://gitcode.com/blocksoft/Bode_ai/releases/tag/v1.0.0> |

GGUF 直链（GitHub）：

- <https://github.com/BS-O/Bode_ai/releases/download/v1.0.0/Bode-35M-Q4_K_M.gguf>
- <https://github.com/BS-O/Bode_ai/releases/download/v1.0.0/Bode-35M-Q8_0.gguf>
- <https://github.com/BS-O/Bode_ai/releases/download/v1.0.0/Bode-35M-f16.gguf>

## 9. License

MIT © 2026 BS (Blocksoft)
