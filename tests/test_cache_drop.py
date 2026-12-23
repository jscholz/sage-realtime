#!/usr/bin/env python3
"""KVCache.drop on the CPU, no model needed: forgetting a range must leave
exactly the other entries, in order — also when the tail that moves down is
many blocks long and the dropped range is shorter or longer than one block
(the block-wise move copies overlapping ranges front to back)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.llm import KVCache


def main():
    cfg = SimpleNamespace(layers=3, kv_heads=2, head_dim=8)
    failures = 0
    cases = [(40, 90, 200), (40, 90, 3000), (100, 1500, 6000), (7, 8, 5000), (0, 513, 1025), (300, 2348, 2348), (512, 1024, 1536), (10, 10, 100)]
    for start, end, length in cases:
        cache = KVCache(cfg, 64, "cpu", torch.float32)
        cache.ensure(length)
        with torch.inference_mode():
            cache.k[:, :, :length] = torch.randn(3, 2, length, 8)
            cache.v[:, :, :length] = torch.randn(3, 2, length, 8)
        cache.length = length
        want_k = torch.cat((cache.k[:, :, :start], cache.k[:, :, end:length]), dim=2).clone()
        want_v = torch.cat((cache.v[:, :, :start], cache.v[:, :, end:length]), dim=2).clone()
        cache.drop(start, end)
        n = length - max(0, end - start)
        ok = cache.length == n and torch.equal(cache.k[:, :, :n], want_k) and torch.equal(cache.v[:, :, :n], want_v)
        failures += not ok
        print(f"drop [{start}, {end}) of {length}: {'ok' if ok else 'WRONG'}")
    print("PASS" if not failures else "FAIL")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
