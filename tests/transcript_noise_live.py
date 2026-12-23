#!/usr/bin/env python3
"""Live check: noise and silence do not come back as words ("You", "Thank you.",
or the name hint), while short real phrases still do.

  python tests/transcript_noise_live.py ws://127.0.0.1:18080/ws <folder of .wav clips> [--names Robin]

Plays every clip in one conversation (held to listening), 3 s of silence after
each, and prints what the service transcribed for it and how much clear voice
its speech detector heard. Clips named noise_* should produce nothing; others
should be transcribed.
"""
import asyncio
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.client import DuplexClient  # noqa: E402


def load(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        if w.getnchannels() == 2:
            a = a.reshape(-1, 2).mean(axis=1)
        r = w.getframerate()
    return np.interp(np.arange(0, len(a), r / 16000), np.arange(len(a)), a).astype(np.float32) if r != 16000 else a


async def main():
    url, folder = sys.argv[1], Path(sys.argv[2])
    names = [a for a in sys.argv[sys.argv.index("--names") + 1:] if not a.startswith("--")] if "--names" in sys.argv else []
    clips = sorted(folder.glob("*.wav"))
    program, spans = [np.zeros(32000, np.float32)], []
    at = 2.0
    for c in clips:
        a = load(c)
        spans.append((c.stem, at, at + len(a) / 16000))
        program += [a, np.zeros(48000, np.float32)]
        at += len(a) / 16000 + 3.0
    audio = np.concatenate(program)
    audio = np.concatenate([audio, np.zeros(-len(audio) % 16000 + 16000 * 4, np.float32)])
    heard = []
    async with DuplexClient(url, record="--record" in sys.argv, options=dict(speak="never", names=names, supervisor=False)) as call:
        start = time.monotonic()
        for k in range(len(audio) // 16000):
            await asyncio.sleep(max(0.0, start + k / 2 - time.monotonic()))     # twice real time
            await call.send_audio(audio[k * 16000:(k + 1) * 16000])
            heard += [e for e in call.poll() if e["type"] == "heard"]
        await asyncio.sleep(8)
        heard += [e for e in call.poll() if e["type"] == "heard"]
    bad = 0
    for name, a, b in spans:
        got = [f"{h['text']!r} ({h.get('voice_ms')} ms voice)" for h in heard if (h["n"] - 1) - 0.5 < b and h["to"] + 0.5 > a]
        wrong = bool(got) if name.startswith("noise") else not got
        bad += wrong
        print(f"{'FAIL' if wrong else 'ok  '} {name:36s} -> {', '.join(got) or 'nothing'}", flush=True)
    print("PASS" if not bad else f"{bad} wrong")


if __name__ == "__main__":
    asyncio.run(main())
