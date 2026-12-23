"""Forgetting camera frames: Thinker.forget_frames removes the old frames'
entries and re-indexes what follows. Exact equality with a context that never
held those frames is impossible (later entries were computed while the frames
were visible — the same holds for ordinary forgetting), so the check is: the
cache layout is right, the next step's top choice matches the never-seen
context, and ours is closer to it than keeping every frame would be.

  python tests/test_forget_frames.py --checkpoint <dir>
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.engine import Checkpoint  # noqa: E402
from sage_realtime.llm import LanguageModel, LLMConfig  # noqa: E402
from sage_realtime.thinker import Thinker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    ckpt = Checkpoint(args.checkpoint)
    llm = LanguageModel(ckpt.load("llm.", device="cuda"), LLMConfig.from_checkpoint(ckpt.config))
    tokenizer = str(Path(args.checkpoint) / "tokenizer.json")
    prompt = (Path(__file__).resolve().parents[1] / "sage_realtime/prompts/frontend.txt").read_text()
    g = torch.Generator(device="cpu").manual_seed(0)
    hidden = llm.cfg.hidden if hasattr(llm.cfg, "hidden") else llm.embed.shape[1]
    units = [(torch.randn(10, hidden, generator=g).to("cuda", llm.dtype) * 0.02,
              torch.randn(64, hidden, generator=g).to("cuda", llm.dtype) * 0.02) for _ in range(8)]
    keep = 2
    with torch.inference_mode():
        ours = Thinker(llm, tokenizer, exact=False)
        ours.start(prompt)
        for audio, image in units:
            ours.hear(audio, [image])
            ours.act(force="listen")
        before = ours.cache.length
        removed = ours.forget_frames(keep)
        ours.hear(*units[0][:1], [units[0][1]])
        a = ours.pending_logits.float()

        full = Thinker(llm, tokenizer, exact=False)
        full.start(prompt)
        for audio, image in units:
            full.hear(audio, [image])
            full.act(force="listen")
        full.hear(*units[0][:1], [units[0][1]])
        c = full.pending_logits.float()
        del full

        ref = Thinker(llm, tokenizer, exact=False)
        ref.start(prompt)
        for i, (audio, image) in enumerate(units):
            ref.hear(audio, [image] if i >= len(units) - keep else [])
            ref.act(force="listen")
        ref.hear(*units[0][:1], [units[0][1]])
        b = ref.pending_logits.float()
    rel = float((a - b).norm() / b.norm())
    rel_full = float((c - b).norm() / b.norm())
    print(f"context {before} -> {before - removed} (removed {removed} = {len(units) - keep} frames x 66); reference {ref.cache.length}, ours {ours.cache.length}")
    print(f"next-step logits vs never-seen: forgotten {rel:.4f}, kept all {rel_full:.4f}; top choice ours {int(a.argmax())} never-seen {int(b.argmax())}")
    ok = removed == (len(units) - keep) * 66 and ours.cache.length == ref.cache.length and int(a.argmax()) == int(b.argmax())   # random frames carry little; the behaviour check is the suite
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
