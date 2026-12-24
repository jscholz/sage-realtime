"""CPU replay of residual echo during speech. Run python tests/measure_echo_verify.py."""
import asyncio

import numpy as np

from acoustics import microphone, rms, speech
from sage_realtime.conditioning import input_conditioner
from sage_realtime.config import Policy
from sage_realtime.interruption import InterruptionPolicy


async def measure(db):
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
    print(f"{db} dB: main {silenced[0]}/{total}, verifying {silenced[1]}/{total}")


if __name__ == "__main__":
    for db in (-20, -14, -10, -6):
        asyncio.run(measure(db))
