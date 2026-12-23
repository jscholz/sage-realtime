"""Replay the raw echo path. A star marks near-end audio. plain_ms is recorded VAD."""
import argparse
import asyncio
import json
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.conditioning import ServerEchoConditioner
from sage_realtime.config import Policy
from sage_realtime.interruption import InterruptionPolicy


def audio(path):
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError(f"Expected mono PCM16 in {path}")
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
        return pcm.astype(np.float32) / 32768, stream.getframerate()


async def replay(directory):
    def records(name):
        with (directory / name).open() as file:
            yield from map(json.loads, file)

    mic, rate = audio(directory / "mic-as-sent.wav")
    ref, ref_rate = audio(directory / "reference.wav")
    if rate != ref_rate or len(mic) != len(ref):
        raise ValueError("Expected microphone and reference on the same sample clock")

    # Schedule at receipt (our proxy for server send), using only the part
    # actually rendered. In particular, do not feed silence between replies.
    feeds = defaultdict(list)
    playing = set()
    for chunk in records("replies.jsonl"):
        if chunk["played_samples"]:
            start = chunk["start_sample"]
            stop = start + chunk["played_samples"]
            feeds[chunk["at_sample"]].append((chunk["reply_id"], ref[start:stop]))
            playing.update(range(start // rate, (stop - 1) // rate + 1))
    reports = defaultdict(list)
    for report in records("playout.jsonl"):
        # at_sample has simulated jitter. Preserve actual send order instead.
        reports[report["sent_sample"]].append(report)
    units = {}
    clears = set()
    for event in records("events.jsonl"):
        if event["type"] == "sage.unit" and event.get("client_samples"):
            units[event["client_samples"][0]] = event["evidence"]
        elif event["type"] in ("output_audio_buffer.cleared", "cleared"):
            clears.add(event["at_sample"])

    policy = Policy()
    conditioner = ServerEchoConditioner(rate, policy=policy)
    interruption = InterruptionPolicy(policy)
    step = rate // 10
    for i in range(0, len(mic), step):
        if i in clears:
            await conditioner.flush()
        for rid, samples in feeds[i]:
            await conditioner.feed_reply(rid, samples, rate)
        for report in reports[i]:
            await conditioner.note_playback(report)
        await conditioner.append(mic[i:i + step])
        async for samples, resolve in conditioner.seconds():
            start = i + step - rate
            recorded = units.get(start, {})
            playback = await conditioner.snapshot()
            active = start // rate in playing or recorded.get("playing", playback.playing is True)
            _, evidence, near = interruption.prepare(samples, resolve, active)
            if active:
                evidence.update(playback.offsets, plain_ms=recorded.get("plain_ms"),
                                recorded_near_end=recorded.get("near_end"),
                                recorded_playing=recorded.get("playing"))
                print("*" if near else " ", f"{start / rate:.0f}-{start / rate + 1:.0f}s",
                      json.dumps(evidence))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    asyncio.run(replay(parser.parse_args().directory))
