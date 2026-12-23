#!/usr/bin/env python3
"""Check the closing speech guard without a GPU or model weights.

  python tests/test_strong_boundary_eos.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.engine import Session, punctuation_only  # noqa: E402
from sage_realtime.speech_tokens import SpeechTokenConfig, SpeechTokenModel, eos_allowed  # noqa: E402


def allowed(p, t, *, offset=0, closing=True, strong=0.99):
    return eos_allowed(p, t=t, offset=offset, closing=closing, end_floor=0.15, strong=strong)


assert not allowed(0.14, 24)
assert not allowed(0.14, 25, strong=0.1)
assert allowed(0.15, 24)
assert allowed(0.15, 28)
for t in (25, 26, 27):
    assert not allowed(1.0, t, strong=0)
    assert not allowed(0.9899, t)
    assert allowed(0.99, t)
    assert allowed(0.991, t)
    assert allowed(0.15, t, closing=False)
    assert not allowed(0.14, t, closing=False)
assert not allowed(0.98, 1, offset=26)
assert allowed(0.15, 2, offset=26)

for piece in (".", "!", "?", "...", " … ", '."', "?)", "?!”"):
    assert punctuation_only(piece)
for piece in ("", "  ", "done.", "2?", "£", "🙂"):
    assert not punctuation_only(piece)

# Force the first step to continue and the second to end. Both are in the
# boundary window of a resumed chunk, but only the second clears the threshold.
model = object.__new__(SpeechTokenModel)
model.cfg = SpeechTokenConfig(audio_tokens=2)
model.device = "cpu"
model.emb_code = torch.zeros(2, 1)
scores = iter((torch.tensor([[0.0101, 0.9899]]), torch.tensor([[0.0, 1.0]])))
model.forward = lambda inputs, cache: next(scores)
model.scores = lambda hidden, previous, **kwargs: hidden
chunk = model.generate(None, None, max_new=2, min_new=0, closing=True, carry=[0], offset=26,
                       allow_strong_boundary_eos=0.99)
assert chunk.reached_eos and chunk.tokens == [0]
assert chunk.extra["boundary_p"] == [0.99, 1.0]
assert chunk.extra["boundary_eos_allowed"] == 1

session = object.__new__(Session)
session.reply_text = "Hello."
session.chunk_log = [{}]
for reason, tokens in (("continue", 26), ("legacy_limit", 25), ("final_max", 27), ("ceiling", 28), ("eos", 28)):
    session.reply_tokens = tokens
    finished = session._log_stop(reason == "eos", legacy=reason == "legacy_limit", final_max=reason == "final_max")
    assert finished == (reason != "continue")
    assert session.chunk_log[-1] == dict(reply_tokens=tokens, ceiling=28, stop_reason=reason)

print("PASS")
