"""Replay capture timing. A star marks near-end audio. With --vad, test barge eligibility assuming generation continues."""
import argparse
import asyncio
import json
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.conditioning import ServerEchoConditioner, VerifyingConditioner
from sage_realtime.config import Policy
from sage_realtime.interruption import InterruptionPolicy


def audio(path):
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError(f"Expected mono PCM16 in {path}")
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
        return pcm.astype(np.float32) / 32768, stream.getframerate()


async def replay(directory, echo="raw", vad=False):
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
    factory = VerifyingConditioner if echo == "cancelled" else ServerEchoConditioner
    conditioner = factory(rate, policy=policy)
    if vad:
        from importlib.util import find_spec
        from sage_realtime.gate import InputGate

        path = Path("weights/vad/silero_vad.onnx")
        if not path.exists():
            path = Path(find_spec("silero_vad").origin).parent / "data/silero_vad.onnx"
        gate = InputGate(str(path))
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
            rendered = start // rate in playing
            active = recorded.get("playing", playback.playing)
            # Raw diagnostics also score partial seconds at playback boundaries.
            if active is None or (echo == "raw" and rendered):
                active = rendered
            prepared, evidence, near = interruption.prepare(samples, resolve, active)
            changes = conditioner.take_events()
            if vad:
                _, scores, _, cut = interruption.gate(
                    prepared, gate(prepared), playing=active, near_end=near,
                    generating=True, barge_in=True, echo_guard_rms=policy.echo_guard_rms)
                evidence.update(would_barge=cut, replay_plain_ms=scores["plain_ms"])
            if active or rendered or (vad and scores["speech"]) or changes:
                evidence.update(playing=active, veto=near is False)
                for change in changes:
                    print(json.dumps(change))
                evidence.update(playback.offsets, plain_ms=recorded.get("plain_ms"),
                                recorded_near_end=recorded.get("near_end"),
                                recorded_playing=recorded.get("playing"))
                print("*" if near else " ", f"{start / rate:.0f}-{start / rate + 1:.0f}s",
                      json.dumps(evidence))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--echo", choices=("raw", "cancelled"), default="raw")
    parser.add_argument("--vad", action="store_true", help="run the CPU speech gate")
    asyncio.run(replay(**vars(parser.parse_args())))
