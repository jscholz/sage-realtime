"""Our token-to-waveform stage (sage_realtime.sound) against the original
(stepaudio2 via original_vocoder.OriginalVocoder), call by call, in one process.
Runs in the no-network sandbox (imports the original).

  verify_sound.py --token2wav <ckpt>/assets/token2wav --converted <models/sage-converted> \
                  --voice voice.wav --pack voice.safetensors [--tokens-from other.safetensors ...]

Utterances are real speech tokens (those of voice packs), fed the way
SpeechRenderer feeds them: 3 silence tokens first, pieces of 25 + 3 look-ahead,
the rest as the last piece. Before each call the CUDA random state is saved
and restored, so both sides draw the same random numbers.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.sound import SILENCE_TOKEN, OwnVocoder  # noqa: E402
from sage_realtime.original_vocoder import OriginalVocoder  # noqa: E402


def pieces(tokens: list[int]):
    buf = [SILENCE_TOKEN] * 3 + tokens
    out = []
    while len(buf) >= 28:
        out.append((buf[:28], False))
        buf = buf[25:]
    out.append((buf, True))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token2wav", required=True)
    ap.add_argument("--converted", required=True)
    ap.add_argument("--voice", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--tokens-from", nargs="*", default=[])
    ap.add_argument("--save")
    args = ap.parse_args()
    torch.manual_seed(0)
    ref = OriginalVocoder(args.token2wav, noise_seed=0)
    ref.set_voice(args.voice)
    ours = OwnVocoder(args.converted, noise_seed=0)
    ours.set_voice(args.pack)
    # identical starting state
    for k in ("conformer_cnn_cache", "conformer_att_cache", "estimator_cnn_cache", "estimator_att_cache"):
        a, b = ref._t2w.stream_cache[k], ours.cache[k]
        a = a[: b.shape[0]] if k.startswith("estimator") else a
        if k == "estimator_att_cache":
            a = a[..., : b.shape[4], :]
        same = a.shape == b.shape and torch.equal(a, b)
        print(f"voice cache {k}: {'identical' if same else 'DIFFERENT'} {tuple(a.shape)} vs {tuple(b.shape)}"
              + ("" if same or a.shape != b.shape else f" max diff {float((a - b).abs().max()):.3g}"))
    utterances = [load_file(p)["prompt_tokens"][0].tolist() for p in [args.pack, *args.tokens_from]]
    total, equal, worst, t_ref, t_ours = 0, 0, 0.0, 0.0, 0.0
    waves = []
    for u, tokens in enumerate(utterances):
        ref.reset()
        ours.reset()
        for i, (piece, last) in enumerate(pieces(tokens)):
            state = torch.cuda.get_rng_state()
            torch.cuda.synchronize(); t0 = time.monotonic()
            a = ref.stream(piece, last=last)
            torch.cuda.synchronize(); t_ref += time.monotonic() - t0
            torch.cuda.set_rng_state(state)
            t0 = time.monotonic()
            b = ours.stream(piece, last=last)
            torch.cuda.synchronize(); t_ours += time.monotonic() - t0
            total += 1
            same = a.shape == b.shape and np.array_equal(a, b)
            equal += same
            diff = float(np.abs(a - b).max()) if a.shape == b.shape else float("inf")
            worst = max(worst, diff)
            if not same:
                print(f"utterance {u} piece {i} ({len(piece)} tokens, last={last}): shapes {a.shape} {b.shape}, max diff {diff:.3g}")
                for k in ("conformer_att_cache", "estimator_att_cache", "estimator_cnn_cache"):
                    x, y = ref._t2w.stream_cache[k], ours.cache[k]
                    x = x[: y.shape[0]] if k.startswith("estimator") else x
                    if k == "estimator_att_cache":
                        x = x[..., : y.shape[4], :]
                    print(f"    cache {k}: {'identical' if x.shape == y.shape and torch.equal(x, y) else 'different'}")
                for k in ("mel", "source"):
                    x, y = ref._t2w.hift_cache_dict[k], ours.hift[k]
                    print(f"    vocoder cache {k}: {'identical' if x.shape == y.shape and torch.equal(x, y) else 'different'} {tuple(x.shape)}")
            waves.append(b)
    print(f"{equal}/{total} pieces bit-identical; worst difference {worst:.3g}; time original {t_ref:.2f} s, ours {t_ours:.2f} s")
    if args.save:
        import soundfile as sf
        sf.write(args.save, np.concatenate(waves), 24000)
    sys.exit(0 if equal == total else 1)


if __name__ == "__main__":
    main()
