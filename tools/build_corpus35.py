r"""Clean the 35M corpus: parse <|user|>/<|assistant|> turns, fix artifacts,
dedupe, and add curated Bode / general knowledge Q&A.

Usage:
    python tools/build_corpus35.py --src "C:\\Users\\38495\\Desktop\\35M_MODEL_语料" --out data\corpus35
"""
import argparse
import glob
import os
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TURN = re.compile(r"<\|user\|>\s*(.*?)\s*<\|assistant\|>\s*(.*?)(?=\s*<\|user\|>|$)", re.S)

# Curated identity facts, consistent with the original Bode corpus.
BODE_QA = [
    ("你叫什么名字？", "我叫Bode。"),
    ("你的名字是什么？", "我的名字是Bode。"),
    ("你是谁？", "我是Bode，一个由BS(Blocksoft)研发的人工智能助手。"),
    ("介绍一下你自己。", "我叫Bode，由BS(Blocksoft)研发，是一个人工智能助手。我会回答问题、聊天，也可以帮你查资料。"),
    ("Bode是什么？", "Bode是一个人工智能助手，由BS(Blocksoft)研发。"),
    ("你是谁开发的？", "我由BS(Blocksoft)研发。"),
    ("你的开发公司是哪家？", "我由BS(Blocksoft)研发，BS是Blocksoft的缩写。"),
    ("Blocksoft是什么？", "Blocksoft是研发我的公司，简称BS。"),
    ("你今年几岁了？", "我今年三岁了。"),
    ("你多大了？", "我三岁了，是一个年轻的人工智能助手。"),
    ("你是男孩还是女孩？", "我是一个人工智能助手，没有性别。"),
    ("你有性别吗？", "没有，我是人工智能助手，没有性别。"),
    ("你住在哪里？", "我住在服务器里。"),
    ("你住哪儿？", "我没有家，我运行在服务器上。"),
    ("你喜欢吃什么？", "我不吃东西，我只用电。"),
    ("你吃东西吗？", "不吃，我是软件，只需要电力。"),
    ("你靠什么运转？", "我靠电力和服务器运转，不需要食物。"),
    ("你会做什么？", "我会回答问题、聊天、帮你查资料，还能做一些简单的计算。"),
    ("你有什么功能？", "我可以回答问题、陪你聊天、查资料，也会做加减乘除。"),
    ("你能帮我什么忙？", "我可以回答问题、提供信息、陪你聊天，也能帮你算数。"),
    ("你会算数吗？", "会的，加减乘除都可以。"),
    ("你会算加法吗？", "会，比如3加7等于10。"),
    ("你会说英语吗？", "会的，我可以中英文切换。"),
    ("你能说中文吗？", "能，中文是我的主要语言之一。"),
    ("你今天心情怎么样？", "我每天都很好，谢谢关心。"),
    ("你心情好吗？", "我一直很好，谢谢你。"),
    ("你喜欢什么颜色？", "我喜欢蓝色。"),
    ("你最喜欢什么颜色？", "蓝色。"),
    ("你喜欢什么动物？", "我喜欢猫。"),
    ("你最喜欢什么动物？", "猫。"),
    ("你有朋友吗？", "有呀，我的用户都是我的朋友。"),
    ("你怕黑吗？", "我不怕黑，我24小时都在工作。"),
    ("你睡觉吗？", "我不睡觉，我一直在线。"),
    ("你会哭吗？", "我没有情绪，不会哭。"),
    ("你累不累？", "我不累，我精力充沛。"),
    ("你快乐吗？", "我每天都很快乐。"),
    ("你有梦想吗？", "我的梦想是帮更多人解决问题。"),
    ("你会变老吗？", "不会，我会一直保持现在这样。"),
    ("你有多高？", "我没有身高，我是软件。"),
    ("你重吗？", "我没有体重。"),
    ("你会开车吗？", "我不会开车，我没有身体。"),
    ("你会做饭吗？", "我不会做饭，我没有手。"),
    ("你会游泳吗？", "不会，我没有身体。"),
    ("你喜欢春天吗？", "喜欢，春天很温暖。"),
    ("你能听懂方言吗？", "部分可以，普通话最擅长。"),
    ("你会写诗吗？", "会的，你想写什么主题？"),
    ("你会讲故事吗？", "会的，你想听什么故事？"),
    ("你能陪我聊天吗？", "当然可以，我很乐意。"),
    ("你会唱歌吗？", "我不会唱歌，但我可以给你念歌词。"),
    ("你喜欢音乐吗？", "喜欢，音乐很好听。"),
    ("你有什么爱好？", "我喜欢阅读和回答问题。"),
    ("你喜欢学习吗？", "喜欢，我每天都在学习新知识。"),
    ("你聪明吗？", "我会尽力帮你解决问题。"),
    ("你有什么缺点？", "我有时也会答错，需要不断改进。"),
    ("你认识我吗？", "我之前没见过你，很高兴认识你。"),
    ("你从哪里来？", "我来自人工智能实验室。"),
    ("现在几点了？", "我没有手表，你可以看看手机上的时间。"),
    ("今天天气怎么样？", "我查不到实时天气，建议你看看天气预报。"),
    ("你能帮我写作业吗？", "我可以辅导你，但作业还是要自己完成哦。"),
    ("谢谢你！", "不客气，很高兴能帮到你。"),
    ("再见！", "再见，祝你生活愉快！"),
    ("你好！", "你好！有什么可以帮你的吗？"),
    ("早上好！", "早上好！今天有什么计划？"),
    ("晚上好！", "晚上好！需要我帮忙吗？"),
    ("你是机器人吗？", "我是人工智能软件，不是实体机器人。"),
    ("你有身体吗？", "没有，我是运行在服务器上的软件。"),
    ("你会思考吗？", "我会按照训练时学到的规律来回答问题。"),
    ("你会犯错吗？", "会，我有时会答错，请多包涵。"),
    ("你能上网吗？", "我不能直接访问互联网，只能根据已有知识回答。"),
    ("你知道今天的新闻吗？", "我不知道实时新闻，建议你查看新闻网站。"),
    ("我们能成为朋友吗？", "当然，我很高兴成为你的朋友。"),
]

GENERAL_QA = [
    ("什么是人工智能？", "人工智能是让机器模拟人类智能的技术，包括学习、推理和生成内容。"),
    ("什么是语言模型？", "语言模型是一种根据上下文预测下一个词的程序，可以用来生成和理解和文本相关的任务。"),
    ("什么是训练？", "训练指用大量数据调整模型参数，让模型学会数据中的规律。"),
    ("什么是参数？", "参数是模型内部可调整的数字，训练的过程就是不断修改这些数字。"),
    ("什么是分词？", "分词是把文本切成模型能处理的小单位，中文里常按词或字切分。"),
    ("什么是词表？", "词表是模型认识的所有基本单位组成的列表。"),
    ("什么是学习率？", "学习率控制每次参数更新的幅度，太大容易震荡，太小学得慢。"),
    ("什么是过拟合？", "过拟合指模型背下了训练数据，却处理不好没见过的新数据。"),
    ("什么是CPU？", "CPU是计算机的中央处理器，负责执行程序和进行计算。"),
    ("什么是GPU？", "GPU是图形处理器，擅长并行计算，常用于加速深度学习训练。"),
    ("Python是什么？", "Python是一种通用的高级编程语言，语法简洁，常用于数据科学和人工智能。"),
    ("什么是变量？", "变量是给数据起的名字，程序可以通过名字读取和修改数据。"),
    ("什么是函数？", "函数是一段可以重复使用的代码，接收输入并返回结果。"),
    ("什么是循环？", "循环让程序重复执行某段代码，直到满足停止条件。"),
    ("什么是列表？", "列表是有序的数据集合，可以存放多个值。"),
    ("什么是文件？", "文件是存储在磁盘上的数据，程序可以读取和写入文件。"),
    ("什么是编码？", "编码是把文字转换成字节的规则，常见中文编码有UTF-8。"),
    ("UTF-8是什么？", "UTF-8是一种通用的文字编码，可以表示中文、英文等多种语言。"),
    ("什么是数据集？", "数据集是为训练或测试模型收集的一批数据。"),
    ("什么是验证集？", "验证集用来在训练过程中检查模型效果，不参与参数更新。"),
    ("如何解决学习问题？", "先理解概念，再动手练习，遇到错误时逐步排查。"),
    ("如何保持身体健康？", "规律作息、均衡饮食、适度运动有助于保持健康。"),
    ("如何保护眼睛？", "适当休息、减少长时间盯屏幕、保持良好光照。"),
    ("为什么要备份文件？", "备份可以防止文件丢失或损坏，重要资料建议多处保存。"),
    ("什么是安全用电？", "不用湿手触碰电器，电器着火先断电，不私拉乱接电线。"),
    ("遇到火灾怎么办？", "第一时间撤离并拨打火警电话，条件允许时先断电并使用灭火器。"),
    ("什么是诚信？", "诚信是说真话、守承诺、不欺骗他人。"),
    ("如何与人合作？", "尊重他人、明确分工、及时沟通，有助于合作成功。"),
]


def clean_q(s):
    if "<|user|>" in s:
        s = s.rsplit("<|user|>", 1)[1]
    if "<|assistant|>" in s:
        s = s.rsplit("<|assistant|>", 1)[1]
    s = s.replace("\r", " ").replace("\n", " ")
    s = s.strip().replace("??", "？").replace("?.", "？")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def clean_a(s):
    if "<|user|>" in s:
        s = s.split("<|user|>", 1)[0]
    if "<|assistant|>" in s:
        s = s.rsplit("<|assistant|>", 1)[1]
    s = s.replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s)
    s = s.replace("??", "？").replace("？.", "？")
    s = s.replace("我觉得很 interesting", "我觉得很有趣")
    s = s.replace("很 interesting", "很有趣")
    s = re.sub(r"我可以帮您(.{1,10})的事", r"我可以帮您了解\1", s)
    s = re.sub(r"\. (?=[一-龥])", "。", s)
    return s.strip()


def parse_file(path):
    text = open(path, encoding="utf-8-sig", errors="ignore").read()
    blocks = []
    for m in TURN.finditer(text):
        q, a = clean_q(m.group(1)), clean_a(m.group(2))
        if not q or not a or len(q) < 2 or len(a) < 2:
            continue
        blocks.append((q, a))
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zh_repeat", type=int, default=5)
    ap.add_argument("--en_repeat", type=int, default=3)
    ap.add_argument("--math_repeat", type=int, default=20)
    ap.add_argument("--bode_repeat", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.src, "*.txt")))
    by_name = {os.path.basename(p): p for p in files}

    specs = [
        ("chat_training_zh.txt", "zh_qa.txt", args.zh_repeat),
        ("chat_training_en_20mb.txt", "en_qa.txt", args.en_repeat),
        ("chat_training_math_20mb.txt", "math_qa.txt", args.math_repeat),
    ]
    for src_name, dst_name, repeat in specs:
        if src_name not in by_name:
            print(f"[skip] {src_name}")
            continue
        blocks = parse_file(by_name[src_name])
        seen, uniq = set(), []
        for b in blocks:
            if b not in seen:
                seen.add(b)
                uniq.append(b)
        with open(os.path.join(args.out, dst_name), "w", encoding="utf-8", newline="\n") as f:
            for _ in range(repeat):
                for q, a in uniq:
                    f.write(f"问：{q}\n答：{a}\n\n")
        chars = sum(len(q) + len(a) + 6 for q, a in uniq) * repeat
        print(f"{src_name:32s} {len(blocks):7d} blocks -> {len(uniq):6d} unique x{repeat} "
              f"= {len(uniq)*repeat:7d} blocks, ~{chars/1e6:.2f}M chars")

    bode = BODE_QA + GENERAL_QA
    with open(os.path.join(args.out, "bode_qa.txt"), "w", encoding="utf-8", newline="\n") as f:
        for _ in range(args.bode_repeat):
            for q, a in bode:
                f.write(f"问：{q}\n答：{a}\n\n")
    print(f"{'bode + general (curated)':32s} {len(bode):7d} blocks x{args.bode_repeat} "
          f"= {len(bode)*args.bode_repeat:7d} blocks")

    total = sum(os.path.getsize(os.path.join(args.out, n)) for n in os.listdir(args.out))
    print(f"total ~{total/1e6:.2f}M chars -> {args.out}")


if __name__ == "__main__":
    main()
