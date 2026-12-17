Bode-35M 便携版（Windows x64）
================================

Bode 是由 BS(Blocksoft) 研发的 35.66M 参数语言模型，纯 CPU 从零训练。
本便携包不需要安装 Python / PyTorch，不需要联网，解压即用。

一、运行
--------
1. 双击 bode.bat
   （如果 Windows 提示"已保护你的电脑"，点"更多信息 -> 仍要运行"；
     或先右键 zip -> 属性 -> 解除锁定，再解压）
2. 在黑色窗口里输入问题，回车发送。
3. 输入 退出 结束。

命令行单次提问：
  bode.bat "你叫什么名字？"
  powershell -ExecutionPolicy Bypass -File bode.ps1 -Ask "天空为什么是蓝的？"

二、它能做什么
--------------
- 命中内置 115 条问答库（身份、年龄、人设、别名问法、算术）：秒回，答案准确
- "给我讲个故事吧" 或 "从前……"：用模型续写 TinyStories 风格的故事
- 其它任意问题：交给 35M 模型自由回答（配合 问：… 答： 格式）
  注意：35M 参数太小，开放知识题经常答非所问，这是模型能力上限。

三、文件说明
------------
bode.bat                  双击启动
bode.ps1                  对话脚本（检索问答库 + 调用模型 + 故事模式）
qa.json                   115 条问答库
Bode-35M-Q4_K_M.gguf      量化模型（推荐，21.7 MB）
llama-completion.exe      llama.cpp 推理程序（b7600，CPU）
*.dll                     llama.cpp 运行库（含多种 CPU 指令集版本，自动选择）
LICENSE-*                 llama.cpp 所带第三方库的许可

想用更高精度：把 Bode-35M-Q8_0.gguf 或 Bode-35M-f16.gguf 放到本目录，
并把原 Q4 文件移走（脚本按 Q4 -> Q8_0 -> f16 顺序自动选择）。

四、手动用 llama.cpp 调用（不经脚本）
-------------------------------------
1) 把 prompt 写入 UTF-8 文件 prompt.txt，内容例如：
     问：你叫什么名字？
     答：
   注意 "答：" 后面换行要有；不要用聊天模板（ChatML/[INST] 等）。

2) 运行：
     llama-completion.exe -m Bode-35M-Q4_K_M.gguf -f prompt.txt -n 40 -t 4 --temp 0.3 --top-k 40 --no-display-prompt
   输出：我叫Bode。

故事：
   prompt.txt 写 "从前，有一个小女孩"，-n 120 --temp 0.8 --top-k 50

五、模型信息
------------
架构   Llama 同构：RMSNorm + RoPE + SwiGLU + tied embeddings
规格   12 层 / 8 头 / d_model 512 / FFN 1024 / 上下文 1024 / 词表 8192
参数   35.66M
训练   41.97M tokens，5000 步预训练 + 3 轮 Bode 专项强化，纯 CPU
量化   Q4_K_M 21.7 MB（本包）；Q8_0 36.5 MB；f16 68.4 MB

GitHub:  https://github.com/BS-O/Bode_ai
GitCode: https://gitcode.com/blocksoft/Bode_ai
主页:    https://bs-o.github.io/Bode_ai/

MIT License (c) 2026 BS (Blocksoft)
