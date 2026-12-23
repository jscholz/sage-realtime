#!/usr/bin/env python3
"""Capacity test: N simultaneous callers talking to the service at real time.

  python bench/load.py --url ws://127.0.0.1:18080/ws --callers 3 --wav q1.wav q2.wav ... [--seconds 90] [--camera frame.jpg]

Each caller plays the wav files in turn (each followed by --gap seconds of
silence, so the model answers), starting a little after the previous caller.
Reports per caller: seconds sent, replies, worst compute per second, worst wait
(how long a second of audio queued for the GPU — above ~0.3 s the
conversation lags), and the service's own load figure sampled during the run.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.client import DuplexClient  # noqa: E402


def program(wavs: list[str], gap: float, seconds: int) -> np.ndarray:
    parts = []
    for w in wavs:
        a, r = sf.read(w, dtype="float32", always_2d=True)
        a = a.mean(axis=1)
        if r != 16000:
            a = np.interp(np.arange(0, len(a), r / 16000), np.arange(len(a)), a).astype(np.float32)
        parts += [a, np.zeros(int(gap * 16000), np.float32)]
    one = np.concatenate(parts)
    total = seconds * 16000
    return np.resize(one, total)


async def caller(i: int, url: str, audio: np.ndarray, frame: bytes | None, delay: float, results: dict) -> None:
    await asyncio.sleep(delay)
    stats = dict(sent=0, units=0, replies=0, compute=[], waited=[], latency=[], phases={}, refused=None)

    def take(e):
        if e["type"] in ("error", "bye"):
            stats["ended"] = e.get("message") or e.get("reason")
        if e["type"] == "unit":
            stats["units"] += 1
            stats["compute"].append(e["compute"]["total"])
            stats["waited"].append(e["waited"])
            stats["latency"].append(e.get("latency", 0.0))
            for k in ("think", "tokens", "render", "listen", "gate", "see"):
                if k in e["compute"]:
                    stats["phases"].setdefault(k, []).append(e["compute"][k])
            stats["replies"] += bool(e["action"] == "speak" and e["end_of_turn"])
            if e["action"] == "speak":
                stats.setdefault("said", []).append(e["text"])
    try:
        async with DuplexClient(url, camera=frame is not None) as call:
            start = time.monotonic()
            for k in range(len(audio) // 16000):
                await asyncio.sleep(max(0.0, start + k + 1 - time.monotonic()))
                await call.send_audio(audio[k * 16000 : (k + 1) * 16000], frame_jpeg=frame)
                stats["sent"] += 1
                for e in call.poll():
                    take(e)
            deadline = time.monotonic() + 8                 # drain: every second sent must come back
            while stats["units"] < stats["sent"] and time.monotonic() < deadline:
                await asyncio.sleep(0.2)
                for e in call.poll():
                    take(e)
    except ConnectionError as error:
        stats["refused"] = str(error)[:80]
    except Exception as error:                          # the service ended the conversation
        stats["ended"] = stats.get("ended") or f"{type(error).__name__}"
    results[i] = stats


async def sample_load(health_url: str, stop: asyncio.Event, out: list) -> None:
    while not stop.is_set():
        try:
            h = json.loads(urllib.request.urlopen(health_url, timeout=3).read())
            out.append(dict(t=time.monotonic(), conversations=h.get("conversations"), **(h.get("load") or {})))
        except Exception:
            pass
        await asyncio.sleep(2)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--callers", type=int, default=2)
    ap.add_argument("--wav", nargs="+", required=True)
    ap.add_argument("--gap", type=float, default=6.0)
    ap.add_argument("--seconds", type=int, default=90)
    ap.add_argument("--stagger", type=float, default=3.0)
    ap.add_argument("--camera", help="a JPEG sent as the camera frame every second")
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args()
    audio = program(args.wav, args.gap, args.seconds)
    frame = Path(args.camera).read_bytes() if args.camera else None
    health = args.url.replace("ws://", "http://").replace("wss://", "https://").rsplit("/", 1)[0] + "/api/health"
    results, samples, stop = {}, [], asyncio.Event()
    sampler = asyncio.create_task(sample_load(health, stop, samples))
    await asyncio.gather(*[caller(i, args.url, audio, frame, i * args.stagger, results) for i in range(args.callers)])
    stop.set()
    await sampler
    report = dict(callers=args.callers, seconds=args.seconds, camera=bool(frame), per_caller={}, load=dict(
        busy_max=max((s.get("busy", 0) for s in samples), default=None),
        busy_mean=round(statistics.mean(s.get("busy", 0) for s in samples), 3) if samples else None,
        reserved_gib_max=max((s.get("reserved_gib", 0) for s in samples), default=None)))
    for i, s in sorted(results.items()):
        c, w = sorted(s["compute"]) or [0], sorted(s["waited"]) or [0]
        lat = sorted(s["latency"]) or [0]
        report["per_caller"][i] = dict(refused=s["refused"], ended=s.get("ended"), sent=s["sent"], missing=s["sent"] - s["units"], replies=s["replies"],
                                       compute_p50=c[len(c) // 2], compute_max=c[-1], waited_p95=w[int(0.95 * (len(w) - 1))], waited_max=w[-1],
                                       latency_p95=lat[int(0.95 * (len(lat) - 1))], latency_max=lat[-1],
                                       phase_mean={k: round(statistics.mean(v), 4) for k, v in s["phases"].items()},
                                       said="".join(s.get("said", []))[:300])
    ok = all(v["refused"] is None and not v.get("ended", None) and v["missing"] == 0 for v in report["per_caller"].values())
    report["all_completed"] = ok
    print(json.dumps(report, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
