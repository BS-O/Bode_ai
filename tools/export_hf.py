"""Export a Bode training checkpoint to a HuggingFace Llama-format folder.

Bode's architecture is RMSNorm + RoPE + SwiGLU + tied embeddings, which is
exactly Llama (no biases, no GQA). This script maps the weights to the
LlamaForCausalLM layout so the model can be loaded by transformers or
converted to GGUF with llama.cpp's convert_hf_to_gguf.py.

    python tools/export_hf.py --ckpt runs\\bode_ft3\\best.pt ^
        --tokenizer data\\bode_ft3_bin\\tokenizer.json --out C:\\Users\\38495\\bode_work\\Bode-35M-hf
"""
import argparse
import json
import os
import shutil
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Bode-35M")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    w = ckpt["model"]
    os.makedirs(args.out, exist_ok=True)

    from safetensors.torch import save_file

    sd = {}
    sd["model.embed_tokens.weight"] = w["tok_emb.weight"].contiguous()
    for i in range(cfg["n_layer"]):
        p = f"blocks.{i}."
        qkv = w[p + "attn.qkv.weight"]  # (3*C, C)
        c = cfg["n_embd"]
        q, k, v = qkv.split(c, dim=0)
        o = f"model.layers.{i}."
        sd[o + "input_layernorm.weight"] = w[p + "norm1.weight"].contiguous()
        sd[o + "self_attn.q_proj.weight"] = q.contiguous()
        sd[o + "self_attn.k_proj.weight"] = k.contiguous()
        sd[o + "self_attn.v_proj.weight"] = v.contiguous()
        sd[o + "self_attn.o_proj.weight"] = w[p + "attn.proj.weight"].contiguous()
        sd[o + "post_attention_layernorm.weight"] = w[p + "norm2.weight"].contiguous()
        sd[o + "mlp.gate_proj.weight"] = w[p + "mlp.w1.weight"].contiguous()
        sd[o + "mlp.up_proj.weight"] = w[p + "mlp.w3.weight"].contiguous()
        sd[o + "mlp.down_proj.weight"] = w[p + "mlp.w2.weight"].contiguous()
    sd["model.norm.weight"] = w["norm.weight"].contiguous()
    # lm_head.weight is tied to embed_tokens, so it is not stored separately.

    save_file(sd, os.path.join(args.out, "model.safetensors"),
              metadata={"format": "pt"})

    config = {
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "hidden_act": "silu",
        "hidden_size": cfg["n_embd"],
        "initializer_range": 0.02,
        "intermediate_size": cfg["hidden"],
        "max_position_embeddings": cfg["block_size"],
        "mlp_bias": False,
        "model_type": "llama",
        "num_attention_heads": cfg["n_head"],
        "num_hidden_layers": cfg["n_layer"],
        "num_key_value_heads": cfg["n_head"],
        "rms_norm_eps": 1e-6,
        "rope_scaling": None,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "torch_dtype": "float32",
        "use_cache": True,
        "vocab_size": cfg["vocab_size"],
    }
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    shutil.copyfile(args.tokenizer, os.path.join(args.out, "tokenizer.json"))
    tok_cfg = {
        "add_bos_token": False,
        "add_eos_token": False,
        "bos_token": None,
        "eos_token": "<|endoftext|>",
        "model_max_length": cfg["block_size"],
        "tokenizer_class": "GPT2TokenizerFast",
        "unk_token": "<|endoftext|>",
    }
    with open(os.path.join(args.out, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(tok_cfg, f, indent=2)
    special = {"bos_token": None, "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>"}
    with open(os.path.join(args.out, "special_tokens_map.json"), "w", encoding="utf-8") as f:
        json.dump(special, f, indent=2)

    n = sum(v.numel() for v in sd.values())
    print(f"exported {n/1e6:.2f}M params (tied embeddings counted once) -> {args.out}")


if __name__ == "__main__":
    main()
