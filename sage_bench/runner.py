"""One device clock for microphone, speaker and playback acknowledgements."""
import asyncio
import os
import random
from collections import Counter, deque

import numpy as np

from .acoustics import Microphone
from .metrics import summarize
from .scenario import ScriptedDecider
from .speech import RATE, read
from .tts import PiperCommand, TTS
from .transport import SageRealtimeTransport, Transport

BLOCK = RATE // 10


async def run(case, transport: Transport, *, tts: TTS | None = None, voice=None):
    cfg = case["acoustics"]
    mic = Microphone(**{k: v for k, v in cfg.items() if k != "jitter_ms"})
    jitter = random.Random(42)
    width = round(cfg.get("jitter_ms", 0)*RATE/1000)
    near = np.zeros(round(case["seconds"]*RATE), np.float32)
    tts = tts or PiperCommand()
    voice = voice or os.getenv("SAGE_BENCH_TTS_VOICE")
    pending = []
    for line in case["lines"]:
        pcm = read(line["wav"]) if "wav" in line else tts.synthesize(line["text"], line.get("voice", voice))
        if "level" in line:          # optional loudness at the mic, as RMS over the voiced part (e.g. 0.02 = soft)
            voiced = pcm[np.abs(pcm) > 1e-3]
            pcm = pcm * (line["level"] / max(1e-8, float(np.sqrt(np.mean(voiced ** 2))) if len(voiced) else 1.0))
        pending.append((line, pcm))
    queue = deque()
    played, queued = Counter(), Counter()
    events, lines, finished = [], [], {}
    starts, ends = [], []
    inject = case.get("inject")
    sage = isinstance(transport, SageRealtimeTransport)
    if sage and transport.decider is None:
        transport.decider = ScriptedDecider(case["lines"])

    def elapsed():
        return loop.time() - start

    submitted = set()
    last_report = Counter()

    async def report(rid, pos):
        at = max(last_report[rid], pos + jitter.randint(-width, width))
        last_report[rid] = at
        await transport.send_playback(rid, played[rid]*1000/RATE, at, queued[rid]*1000/RATE)

    async def answer(cid):
        agent = case["agent"]
        await asyncio.sleep(agent["delay"])
        events.append((elapsed(), dict(type="answered", call_id=cid)))
        await transport.answer_call(cid, agent["answer"])

    async def submit(e, matched):
        deadline = max(l["end"] for l in matched) + case.get("transcript_delay", .25)
        await asyncio.sleep(max(0, deadline - elapsed()))
        text = " ".join(l["text"] for l in matched)
        uid = e["utterance_id"]
        events.append((elapsed(), dict(type="submitted", utterance_id=uid, text=text)))
        transport.submit(uid, text)

    async def receive():
        async for e in transport.events():
            kind = e["type"]
            if kind == "audio":
                rid, pcm = e["reply_id"], e["pcm"]
                queue.append((rid, pcm))
                queued[rid] += len(pcm)
                e = dict(type=kind, reply_id=rid, samples=len(pcm))
            events.append((elapsed(), e))
            if kind == "error":
                raise RuntimeError(e)
            if kind == "call":
                workers.append(group.create_task(answer(e["call_id"])))
            elif kind in ("utterance_start", "utterance_end") and sage and case["settings"]["speak"] != "always":
                until = e.get("ended_seq", e["started_seq"])
                matched = [l for l in lines if l["start"] < until and l["end"] > e["started_seq"]-1
                           and l["end"] <= len(near)/RATE and l["start"] not in submitted]
                if matched:
                    submitted.update(l["start"] for l in matched)
                    workers.append(group.create_task(submit(e, matched)))
            elif kind == "cleared":
                queue.clear()
                active = [r for r in queued if queued[r]]
                queued.clear()
                for rid in active:
                    await report(rid, position)
            elif kind == "done":
                finished[e["reply_id"]] = None
        raise ConnectionError("Session closed before scenario ended")

    def schedule(i, end, playing_until):
        for line, pcm in pending.copy():
            index = line.get("reply", 1)-1
            if "at" in line:
                at = round(line["at"]*RATE)
            else:
                key, times = ("after_start", starts) if "after_start" in line else ("after_reply", ends)
                if index >= len(times):
                    continue
                at = times[index] + round(line[key]*RATE)
            if at >= end:
                continue
            at = max(i, at)
            stop = min(len(near), at+len(pcm))
            near[at:stop] += pcm[:stop-at]
            lines.append(dict(start=at/RATE, end=(at+len(pcm))/RATE, text=line["text"],
                              barge=at < playing_until))
            pending.remove((line, pcm))

    await transport.connect(case["settings"])
    try:
        loop = asyncio.get_running_loop()
        start = loop.time()
        position = 0
        workers = []
        begun, drained = set(), set()
        async with asyncio.TaskGroup() as group:
            workers.append(group.create_task(receive()))
            for i in range(0, len(near), BLOCK):
                end = min(len(near), i+BLOCK)
                if inject and i >= round(inject["at"]*RATE):
                    await transport.send_control(dict(type="sage.inject", query=inject["query"], content=inject["content"]))
                    inject = None
                for rid in finished:
                    if rid not in drained and not queued[rid]:
                        ends.append(i)
                        drained.add(rid)
                rendered = np.zeros(end-i, np.float32)
                j, active = i, set()
                while queue and j < end:
                    rid, pcm = queue.popleft()
                    if rid not in begun:
                        starts.append(j)
                        events.append((j/RATE, dict(type="played", reply_id=rid)))
                        begun.add(rid)
                    n = min(end-j, len(pcm))
                    rendered[j-i:j-i+n] = pcm[:n] / 32768
                    queued[rid] -= n
                    played[rid] += n
                    active.add(rid)
                    j += n
                    if n < len(pcm):
                        queue.appendleft((rid, pcm[n:]))
                schedule(i, end, j)
                block = mic.mix(rendered, near[i:end])
                await asyncio.sleep(max(0, end/RATE-elapsed()))
                position = end
                for rid in active:
                    await report(rid, end)
                await transport.send_audio((block.clip(-1, 1)*32767).astype("<i2"), RATE)
            await asyncio.sleep(.1)
            for worker in workers:
                worker.cancel()
    finally:
        await transport.close()
    return summarize(events, lines, played)
