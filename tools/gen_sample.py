"""Generate a tiny synthetic corpus so the pipeline can be tested end-to-end.
Replace data/sample with your own .txt files for a real run.
"""
import os
import random

random.seed(0)
out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sample")
os.makedirs(out_dir, exist_ok=True)

subjects = ["小模型", "语言模型", "神经网络", "训练流程", "分词器", "数据集", "学习率", "梯度", "注意力机制", "词表"]
verbs = ["决定了", "影响了", "加速了", "限制了", "改进了", "改变了", "支撑着", "解释了"]
objects = ["最终效果", "训练速度", "显存占用", "收敛过程", "推理成本", "泛化能力", "数据质量", "参数规模"]
en = [
    "Training a small language model on a CPU is mostly a data problem, not a code problem.",
    "A fifteen million parameter model can learn a narrow domain if the corpus is clean and consistent.",
    "The learning rate schedule matters more than the optimizer choice at this scale.",
    "Checkpointing every few hundred steps is essential because laptop training gets interrupted.",
    "Tokenization choices change both the vocabulary size and the compute spent on the output head.",
]

lines = []
for i in range(6000):
    s = f"第{i}条记录：" + random.choice(subjects) + random.choice(verbs) + random.choice(objects) + "。"
    s += random.choice(subjects) + "在" + str(random.randint(1, 999)) + "次迭代后" + random.choice(verbs) + random.choice(objects) + "。"
    if i % 7 == 0:
        s += " " + random.choice(en)
    lines.append(s)

text = "\n".join(lines)
with open(os.path.join(out_dir, "sample.txt"), "w", encoding="utf-8") as f:
    f.write(text)
print(f"wrote {out_dir}/sample.txt  {len(text)/1e6:.2f}M chars")
