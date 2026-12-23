#!/usr/bin/env python3
"""Batched forward passes agree with one-at-a-time ones (both models).

  python tests/test_batched_forward.py --weights <dir>

For the language model and the speech-token model: three sessions with
different cache lengths take a step together (forward_many) and one after
another (forward), for one-token and multi-token steps. Passes when the hidden
states agree to bf16 rounding (relative difference < 2e-2) and every session's
cache ends up the same length and position; prints the differences.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.engine import Runtime  # noqa: E402


def check(model, new_cache, width, dtype, label, lengths=(37, 410, 1200)) -> bool:
    g = torch.Generator(device="cuda").manual_seed(1)

    def fresh():
        caches = []
        torch.manual_seed(0)
        for n in lengths:
            c = new_cache()
            gen = torch.Generator(device="cuda").manual_seed(n)
            for k in range(0, n, 200):
                model.forward(torch.randn(min(200, n - k), width, device="cuda", dtype=dtype, generator=gen) * 0.05, c)
            caches.append(c)
        return caches

    ok = True
    for L in (1, 5):
        xs = [torch.randn(L, width, device="cuda", dtype=dtype, generator=g) * 0.05 for _ in lengths]
        a_caches, b_caches = fresh(), fresh()
        a = [model.forward(x, c) for x, c in zip(xs, a_caches)]
        b = model.forward_many(list(zip(xs, b_caches)))
        for i, (x, y) in enumerate(zip(a, b)):
            rel = float((x.float() - y.float()).norm() / x.float().norm())
            same_cache = (a_caches[i].length, a_caches[i].position) == (b_caches[i].length, b_caches[i].position)
            kdiff = float((a_caches[i].k[:, :, : a_caches[i].length].float() - b_caches[i].k[:, :, : b_caches[i].length].float()).abs().max())
            good = rel < 2e-2 and same_cache
            ok &= good
            print(f"{label} step of {L} token(s), session {i} (context {lengths[i]}): relative difference {rel:.2e}, cache keys max diff {kdiff:.2e}, "
                  f"cache counters {'same' if same_cache else 'DIFFERENT'} -> {'ok' if good else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    args = ap.parse_args()
    w = Path(args.weights)
    rt = Runtime.load(str(w / "checkpoint"), voice_wav=str(sorted((w / "voices").glob("*.safetensors"))[0]), vad_model=str(w / "vad/silero_vad.onnx"))
    with torch.inference_mode():
        ok = check(rt.llm, lambda: rt.llm.new_cache(2048), rt.llm.embed.shape[1], rt.llm.dtype, "language model")
        sp = rt.speaker
        ok &= check(sp, lambda: sp.new_cache(2048), sp.emb_code.shape[1], sp.dtype, "speech tokens")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
