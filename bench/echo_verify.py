"""CPU replay of residual echo during speech. Run python bench/echo_verify.py."""
import asyncio
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from acoustics import microphone, rms, speech
from sage_realtime import echo
from sage_realtime.conditioning import input_conditioner
from sage_realtime.config import Policy
from sage_realtime.gate import InputGate
from sage_realtime.interruption import InterruptionPolicy


async def echo_only(db, gate, policy, rate):
    barges = [0, 0]
    changes = 0
    delays = (.1, .3, .5)
    for seed, delay in enumerate(delays):
        ref = speech("charcoal", 12, rate, offset=delay)
        mic = microphone(ref, np.zeros_like(ref), rate, delay=delay, db=db, seed=seed)
        for index, verify in enumerate((False, True)):
            c = input_conditioner(rate, "cancelled", echo_verify=verify)
            await c.feed_reply("first", ref, rate)
            for part in np.split(mic, 12):
                await c.append(part)
                x, levels = await anext(c.seconds())
                audio, _, near = policy.prepare(x, levels, True)
                _, _, _, cut = policy.gate(audio, gate(audio), playing=True, near_end=near,
                                           generating=True, barge_in=True,
                                           echo_guard_rms=policy.policy.echo_guard_rms)
                barges[index] += cut
                assert not c.take_events()

        # Separate two-reply trial so escalation cannot affect barge counts.
        c = input_conditioner(rate, "cancelled")
        events = []
        for i, part in enumerate(np.split(mic, 12)):
            if i in (0, 6):
                await c.feed_reply(str(i), ref[i*rate:(i+6)*rate], rate)
            await c.append(part)
            x, levels = await anext(c.seconds())
            policy.prepare(x, levels, True)
            events.extend(c.take_events())
        assert len(events) <= 1
        changes += len(events)
    return barges, len(delays) * 12, changes, len(delays)


async def measure(db, gate):
    rate = 24000
    policy = InterruptionPolicy(Policy())
    silenced = [0, 0]
    total = 0
    # One reply per independent trial keeps the entire comparison pre-escalation.
    for seed, delay in enumerate((.1, .3, .5)):
        for level in (.016, .02, .03, .04, .06):
            ref = speech("charcoal", 12, rate, offset=delay)
            near = speech("bread", 12, rate, offset=2*delay) * (level / .06)
            near[:2*rate] = 0  # allow delay acquisition on echo alone
            mic = microphone(ref, near, rate, delay=delay, db=db, seed=seed)
            active = [rms(x) >= .015 for x in np.split(near, 12)]
            total += sum(active)
            for index, verify in enumerate((False, True)):
                c = input_conditioner(rate, "cancelled", echo_verify=verify)
                await c.feed_reply("first", ref, rate)
                for user, part in zip(active, np.split(mic, 12)):
                    await c.append(part)
                    x, levels = await anext(c.seconds())
                    audio, _, _ = policy.prepare(x, levels, True)
                    assert not c.take_events()
                    if user and not audio.any():
                        silenced[index] += 1
    cuts, seconds, changes, trials = await echo_only(db, gate, policy, rate)
    print(f"{db} dB | {silenced[0]}/{total} | {silenced[1]}/{total} | "
          f"{cuts[0]}/{seconds} | {cuts[1]}/{seconds} | {changes}/{trials}")


if __name__ == "__main__":
    if not echo.available():
        raise SystemExit("Install the AEC extra to measure verification.")
    path = Path("weights/vad/silero_vad.onnx")
    if not path.exists():
        path = Path(find_spec("silero_vad").origin).parent / "data/silero_vad.onnx"
    gate = InputGate(str(path))
    print("Gain | Speech silenced (main) | Verified | Echo barges (main) | Verified | Escalations")
    for db in (-20, -14, -10, -6):
        asyncio.run(measure(db, gate))
