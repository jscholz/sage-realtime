#!/usr/bin/env python3
"""How much does keeping the sound stage's caches at half precision change the sound?

  python bench/sound_precision.py --weights <dir> --out <dir> [--dtypes float16 bfloat16]

Renders the same speech tokens (those of every voice pack in the weights, as
utterances) with the full-precision stage and with each half-precision
variant, drawing the same random numbers, piece by piece as in a conversation.
Reports per variant: signal-to-difference ratio of the waveform (dB; higher =
closer), log-mel distance, and cache memory per conversation. Writes the wavs
(reference + variants) for listening.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.sound import SILENCE_TOKEN, OwnVocoder  # noqa: E402


def pieces(tokens):
    buf = [SILENCE_TOKEN] * 3 + tokens
    while len(buf) >= 28:
        yield buf[:28], False
        buf = buf[25:]
    yield buf, True


def logmel(x: np.ndarray) -> np.ndarray:
    """Log power spectrogram (enough for a distance between two renderings)."""
    t = torch.from_numpy(x).float()
    spec = torch.stft(t, 1024, 256, window=torch.hann_window(1024), return_complex=True).abs() ** 2
    return torch.log(spec.clamp_min(1e-10)).numpy()


def cache_bytes(v: OwnVocoder) -> int:
    return sum(t.numel() * t.element_size() for t in v.cache.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtypes", nargs="+", default=["float16", "bfloat16"])
    args = ap.parse_args()
    w, out = Path(args.weights), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    packs = sorted((w / "voices").glob("*.safetensors"))
    voice = str(packs[0])
    variants = {"float32": torch.float32, **{d: getattr(torch, d) for d in args.dtypes}}
    # For scale: the same full-precision stage started from different noise — a different
    # "take" of the same words, which nobody would call a change in quality.
    variants["float32-other-take"] = torch.float32
    vocoders = {}
    for name, dtype in variants.items():
        v = OwnVocoder(str(w / "sound"), cache_dtype=dtype, noise_seed=1 if name.endswith("other-take") else 0)
        v.set_voice(voice)
        vocoders[name] = v
    utterances = [load_file(str(p))["prompt_tokens"][0].tolist() for p in packs]
    report = dict(voice=Path(voice).stem, variants={})
    waves = {name: [] for name in variants}
    for tokens in utterances:
        for v in vocoders.values():
            v.reset()
        for piece, last in pieces(tokens):
            state = torch.cuda.get_rng_state()
            for name, v in vocoders.items():
                torch.cuda.set_rng_state(state)
                waves[name].append(v.stream(piece, last=last))
        report.setdefault("cache_mib", {n: round(cache_bytes(v) / 2**20) for n, v in vocoders.items()})
    ref = np.concatenate(waves["float32"])
    sf.write(out / "float32.wav", ref, 24000)
    ref_mel = logmel(ref)
    for name in [*args.dtypes, "float32-other-take"]:
        x = np.concatenate(waves[name])
        sf.write(out / f"{name}.wav", x, 24000)
        diff = x - ref
        snr = 10 * np.log10(np.sum(ref**2) / max(np.sum(diff**2), 1e-20))
        mel = float(np.mean(np.abs(logmel(x) - ref_mel)))
        report["variants"][name] = dict(snr_db=round(float(snr), 1), logmel_l1=round(mel, 4), identical=bool(np.array_equal(x, ref)))
    print(json.dumps(report, indent=1))
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
