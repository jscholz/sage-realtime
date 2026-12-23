#!/usr/bin/env python3
"""Example: play a wav file into the service as if spoken, save the reply audio.

  python examples/talk_to_file.py ws://127.0.0.1:18080/ws question.wav reply.wav [--voice default]
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.client import DuplexClient  # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("wav")
    ap.add_argument("out")
    ap.add_argument("--voice")
    ap.add_argument("--tail-seconds", type=int, default=8, help="silence sent after the file, to hear the reply")
    args = ap.parse_args()
    audio, rate = sf.read(args.wav, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != 16000:
        audio = np.interp(np.arange(0, len(audio), rate / 16000), np.arange(len(audio)), audio).astype(np.float32)
    seconds = -(-len(audio) // 16000) + args.tail_seconds
    audio = np.pad(audio, (0, seconds * 16000 - len(audio)))
    reply, words = [], []
    async with DuplexClient(args.url, voice=args.voice) as call:
        start = time.monotonic()
        for i in range(seconds):
            await asyncio.sleep(max(0.0, start + i + 1 - time.monotonic()))
            await call.send_audio(audio[i * 16000 : (i + 1) * 16000])
            for e in call.poll():
                if e["type"] == "audio":
                    reply.append(e["samples"])
                elif e["type"] == "unit" and e["action"] == "speak":
                    words.append(e["text"])
                elif e["type"] in ("request", "answer", "heard", "interrupt"):
                    print(e["type"], {k: e[k] for k in ("query", "content", "text", "reason") if k in e})
    print("said:", "".join(words).strip())
    if reply:
        sf.write(args.out, np.concatenate(reply), 24000)


if __name__ == "__main__":
    asyncio.run(main())
