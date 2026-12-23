#!/usr/bin/env python3
"""Check the position arithmetic behind "forgetting": moving EVERY cached key
back by the same number of positions (and the position counter with them)
must leave the model's next outputs unchanged, because only relative positions
matter. (Dropping context itself changes outputs by design; that is judged on
behaviour, not here.)"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.llm import LanguageModel, LLMConfig
from sage_realtime.weights import Checkpoint
from tokenizers import Tokenizer

def main():
    ckpt = Checkpoint(sys.argv[1])
    llm = LanguageModel(ckpt.load("llm.", device="cuda"), LLMConfig.from_checkpoint(ckpt.config))
    tok = Tokenizer.from_file(str(Path(sys.argv[1]) / "tokenizer.json"))
    ids = tok.encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>The quick brown fox jumps over the lazy dog, and then explains to the dog " * 6, add_special_tokens=False).ids
    head, tail = ids[:-8], ids[-8:]
    out = []
    for delta in (0, 37, 5000):
        cache = llm.new_cache(1024)
        llm.forward(llm.embed_tokens(head), cache)
        if delta:
            cache.position += delta                      # pretend these tokens sat `delta` positions later...
            k = cache.k[:, :, : cache.length]
            angles = torch.cat((llm.inv_freq, llm.inv_freq)) * float(delta)
            cache.k[:, :, : cache.length] = k * angles.cos().to(llm.dtype) + torch.cat((-k[..., 64:], k[..., :64]), dim=-1) * angles.sin().to(llm.dtype)
            llm.shift_positions(cache, 0, delta)         # ...and move them back
        hidden = llm.forward(llm.embed_tokens(tail), cache)
        out.append(llm.logits(hidden).float())
    for delta, o in zip((37, 5000), out[1:]):
        rel = float((o - out[0]).norm() / out[0].norm())
        print(f"shift there and back by {delta}: relative logit difference {rel:.5f}, same top choice {int(o.argmax()) == int(out[0].argmax())}")
    # Second check: drop a block and close the gap -> the cache holds exactly the other entries.
    cache = llm.new_cache(1024)
    llm.forward(llm.embed_tokens(head), cache)
    before_k = cache.k[:, :, : cache.length].clone()
    n = cache.length
    cache.drop(40, 90)
    ok = torch.equal(cache.k[:, :, :40], before_k[:, :, :40]) and torch.equal(cache.k[:, :, 40 : n - 50], before_k[:, :, 90:n]) and cache.length == n - 50
    print("drop keeps the right entries:", ok)


if __name__ == "__main__":
    with torch.inference_mode():      # the cache is only ever touched in inference mode
        main()
