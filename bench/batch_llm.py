#!/usr/bin/env python3
"""Language-model batching, in isolation: N sessions' steps one after another
versus in one batched call, and the two attention options.

  python bench/batch_llm.py --checkpoint <dir> [--bits 8] [--sessions 1 2 4 8] [--context 2000]

For each N: one-token decode steps (speaking) and 12-token steps (a listening
second), sequential vs forward_many: time per round, speed-up, and how close
the batched results are (relative difference of hidden states, same top token).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.llm import MATRICES, LanguageModel, LLMConfig  # noqa: E402
from sage_realtime.weights import Checkpoint  # noqa: E402


def load(checkpoint: str, bits: int) -> LanguageModel:
    ckpt = Checkpoint(checkpoint)
    cfg = LLMConfig.from_checkpoint(ckpt.config)
    if bits == 16:
        return LanguageModel(ckpt.load("llm.", device="cuda"), cfg)
    from sage_realtime.qkernels import quantize_rows

    names = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj",
                 gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj")
    weights = ckpt.load("llm.", device="cpu")
    pre = {}
    with torch.inference_mode():
        for i in range(cfg.layers):
            for m in MATRICES:
                pre[(i, m)] = quantize_rows(weights.pop(f"model.layers.{i}.{names[m]}.weight").to("cuda"))
    return LanguageModel({k: v.to("cuda") for k, v in weights.items()}, cfg, prequantized=pre)


def timed(fn, repeat=5):
    fn()
    torch.cuda.synchronize()
    t = time.monotonic()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    return (time.monotonic() - t) / repeat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--sessions", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--context", type=int, default=2000)
    args = ap.parse_args()
    llm = load(args.checkpoint, args.bits)
    H = llm.embed.shape[1]
    g = torch.Generator(device="cuda").manual_seed(0)
    report = dict(bits=args.bits, context=args.context, rows=[])
    with torch.inference_mode():
        for attention in ("expand", "gqa"):
            llm.attention = attention
            for n in args.sessions:
                caches = []
                for s in range(n):
                    c = llm.new_cache(args.context + 256)
                    for _ in range((args.context - 50 * s) // 250):          # prefill in pieces: small activations
                        llm.forward(torch.randn(250, H, device="cuda", dtype=llm.dtype, generator=g) * 0.02, c)
                    caches.append(c)
                for L, label in ((1, "decode"), (12, "listen")):
                    xs = [torch.randn(L, H, device="cuda", dtype=llm.dtype, generator=g) * 0.02 for _ in range(n)]
                    marks = [c.length for c in caches]

                    def rewind():
                        for c, m in zip(caches, marks):
                            c.length, c.position = m, m

                    def seq():
                        rewind()
                        return [llm.forward(x, c) for x, c in zip(xs, caches)]

                    def bat():
                        rewind()
                        return llm.forward_many(list(zip(xs, caches)))

                    t_seq, t_bat = timed(seq), timed(bat)
                    a, b = seq(), bat()
                    rel = max(float((x - y).float().norm() / y.float().norm()) for x, y in zip(a, b))
                    top = all(int(llm.logits(x).argmax()) == int(llm.logits(y).argmax()) for x, y in zip(a, b))
                    row = dict(attention=attention, sessions=n, step=label, sequential_ms=round(t_seq * 1000, 2), batched_ms=round(t_bat * 1000, 2),
                               speedup=round(t_seq / t_bat, 2), max_rel_diff=round(rel, 5), same_top_token=top)
                    report["rows"].append(row)
                    print(json.dumps(row), flush=True)
                del caches
                torch.cuda.empty_cache()
    print(json.dumps(report))


if __name__ == "__main__":
    main()
