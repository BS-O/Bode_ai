"""Bode chat with a retrieval shell in front of the 35M model.

Exact (normalized) match against the Q&A library -> return the standard
answer. Near match (typo / rephrasing) -> also answer from the library.
Everything else -> fall back to the model, which is only good at
continuation-style text (stories, short chat).

    python tools\\bode_chat.py --ckpt runs\\bode_ft2\\best.pt \\
        --tokenizer data\\bode_ft2_bin\\tokenizer.json

Commands inside the loop: quit | /model on | /model off | /help
"""
import argparse
import difflib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

PUNCT = re.compile(r"[\s？?！!。.，,；;：:、~～" r"''\"“”‘’（）()【】\[\]…—\-]+")
PREFIX = re.compile(r"^(问|q|Q)\s*[:：]")


def normalize(text):
    text = text.strip()
    text = PREFIX.sub("", text)
    return PUNCT.sub("", text).lower()


def load_library():
    """Question -> answer pairs from the corpus plus the extras."""
    from build_ft2 import EXTRA, load_pairs

    pairs = load_pairs(os.path.join(ROOT, "data", "corpus35", "bode_qa.txt"))
    seen = {q for q, _ in pairs}
    for q, a in EXTRA:
        if q not in seen:
            pairs.append((q, a))
            seen.add(q)
    return [(q.split("：", 1)[-1], a.split("：", 1)[-1]) for q, a in pairs]


class Retriever:
    def __init__(self, pairs, threshold=0.6):
        self.threshold = threshold
        self.index = [(normalize(q), a, q) for q, a in pairs]

    def lookup(self, question):
        key = normalize(question)
        if not key:
            return None
        for nq, ans, raw in self.index:
            if key == nq:
                return raw, ans
        # one side contains the other (short follow-ups like "名字呢")
        for nq, ans, raw in self.index:
            if len(nq) >= 3 and (nq in key or key in nq):
                return raw, ans
        # typo / rephrasing
        cands = difflib.get_close_matches(
            key, [nq for nq, _, _ in self.index], n=1, cutoff=self.threshold
        )
        if cands:
            for nq, ans, raw in self.index:
                if nq == cands[0]:
                    return raw, ans
        return None


def clean_answer(text):
    text = text.strip()
    if text.startswith("答："):
        text = text[2:]
    for marker in ("问：", "\n问：", "答："):
        if marker in text:
            text = text.split(marker, 1)[0]
    return re.sub(r"\s+", " ", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "bode_ft3", "best.pt"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "data", "bode_ft3_bin", "tokenizer.json"))
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--tokens", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--no_model", action="store_true", help="retrieval only")
    ap.add_argument("--model_chat", action="store_true",
                    help="also let the model answer open-domain questions (noisy)")
    ap.add_argument("--ask", help="answer one question and exit")
    ap.add_argument("--debug", action="store_true", help="show which question matched")
    args = ap.parse_args()

    retriever = Retriever(load_library(), args.threshold)
    print(f"[library] {len(retriever.index)} Q&A pairs")

    model, tok, eos_id = None, None, None
    if not args.no_model:
        import torch
        from model import GPT, GPTConfig
        from tokenizers import Tokenizer

        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model = GPT(GPTConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        model.eval()
        tok = Tokenizer.from_file(args.tokenizer)
        eos_id = ckpt["meta"].get("eos_id", 0)
        print(f"[model] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, "
              f"ckpt step {ckpt['step']}")

    def answer(question):
        hit = retriever.lookup(question)
        if hit:
            raw, ans = hit
            if args.debug:
                print(f"[match] {raw}")
            return ans, "检索"
        key = normalize(question)
        wants_story = "故事" in key or key.startswith("从前")
        if model is None:
            return "这个问题超出了我的知识库。", "无"
        if not wants_story and not args.model_chat:
            return ("这个我暂时答不上来。你可以问我关于我自己的问题，"
                    "或者让我讲个故事。"), "兜底"
        import torch
        from model import generate

        if "故事" in key:
            # The model is much better at continuing a story than at replying
            # to an instruction, so give it a story opening instead.
            prompt = "从前，有一个小女孩"
            source = "故事"
        elif key.startswith("从前"):
            prompt = question
            source = "故事"
        else:
            prompt = question if question.startswith("问：") else f"问：{question}"
            source = "模型"
        ids = tok.encode(prompt).ids
        if not ids:
            return "这个问题超出了我的知识库。", "无"
        x = torch.tensor([ids], dtype=torch.long)
        out = generate(model, x, args.tokens, args.temperature, args.top_k, eos_id)
        text = tok.decode(out[0].tolist())
        body = text[len(prompt):] if text.startswith(prompt) else text
        body = clean_answer(body)
        if source == "故事":
            body = prompt + body
        body = body.lstrip("！!。.，,；;：:、~ ")
        if source == "模型":
            # A 35M model has no real open-domain knowledge; when it starts
            # reciting wiki prose or produces a stub, admit it instead.
            bad = ("市镇", "参考文献", "参见", "人口", "面积", "答：", "问：", "答",
                   "函数", "变量", "参数", "循环", "列表", "条件", "代码", "算法",
                   "GPU", "人工智能", "训练", "模型", "维基", "百科", "山谷村")
            if len(body) < 8 or any(m in body for m in bad):
                return "这个我暂时答不上来，换个问题问我吧。", "模型"
        return (body or "……"), source

    if args.ask:
        reply, src = answer(args.ask)
        print(f"你: {args.ask}")
        print(f"Bode[{src}]: {reply}")
        return

    print("输入问题，quit 退出。")
    print("-" * 50)
    while True:
        try:
            q = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            break
        if q == "/help":
            print("命令: quit | /model on | /model off | /debug")
            continue
        if q == "/model off":
            model = None
            print("[模型] 已关闭，仅用检索")
            continue
        if q.startswith("/model on") and not args.no_model:
            import torch
            from model import GPT, GPTConfig
            from tokenizers import Tokenizer

            ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
            model = GPT(GPTConfig(**ckpt["config"]))
            model.load_state_dict(ckpt["model"])
            model.eval()
            tok = Tokenizer.from_file(args.tokenizer)
            eos_id = ckpt["meta"].get("eos_id", 0)
            print("[模型] 已开启")
            continue
        reply, src = answer(q)
        print(f"Bode[{src}]: {reply}")
        print("-" * 50)


if __name__ == "__main__":
    main()
