"""One device clock for microphone, speaker and playback acknowledgements."""
import asyncio
import os
import random
from collections import Counter, deque

import numpy as np

from sage_assist.observations import TranscriptMatcher
from sage_assist.playback import playback_samples

from .acoustics import Microphone
from .capture import Capture
from .metrics import summarize
from .scenario import ScriptedDecider
from .speech import RATE, read
from .tts import PiperCommand, TTS
from .transport import DeciderSink, SageRealtimeTransport, TranscriptSink, Transport

BLOCK = RATE // 10



def scripted_answer(agent, query):
    """A scenario can script one answer per request. A query can mention earlier questions too (a
    follow-up resolved against them), so the entry whose text occurs last in it is the one asked about."""
    text = (query or "").lower()
    found = [(text.rfind(a["match"].lower()), a["answer"]) for a in agent.get("answers", ())]
    return max(found, default=(-1, None))[1] if any(at >= 0 for at, _ in found) else agent["answer"]

async def run(case, transport: Transport, *, tts: TTS | None = None, voice=None, save_capture=None,
              capture=None, stop_after_reply=False, uplink=None):
    cfg = case["acoustics"]
    mic = Microphone(**{k: v for k, v in cfg.items() if k != "jitter_ms"})
    restart = case.get("restart_at")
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
    if save_capture is not None:
        capture = Capture(save_capture)
    wire = isinstance(transport, SageRealtimeTransport)
    if wire:
        transport.capture = capture
    queue = deque()
    played, queued = Counter(), Counter()
    events, lines, finished = [], [], {}
    starts, ends = [], []
    inject = case.get("inject")
    matcher = TranscriptMatcher(RATE, overlap=True) if isinstance(transport, TranscriptSink) else None
    if isinstance(transport, DeciderSink):
        transport.default_decider(ScriptedDecider(case["lines"]))

    def elapsed():
        return loop.time() - start

    scheduled = []
    last_report = Counter()

    async def report(rid, pos):
        at = max(last_report[rid], pos + jitter.randint(-width, width))
        last_report[rid] = at
        args = playback_samples(rid, played[rid], at, queued[rid], RATE)
        await transport.send_playback(*args)
        if capture:
            capture.report(args)

    async def answer(cid, query=""):
        # A model may delegate in a scenario with no scripted backend.
        agent = case.get("agent") or dict(delay=1, answer="No backend is available for that request.")
        await asyncio.sleep(agent["delay"])
        events.append((elapsed(), dict(type="answered", call_id=cid)))
        said = scripted_answer(agent, query)
        if await transport.answer_call(cid, said) is False:
            events.append((elapsed(), dict(type="withheld", call_id=cid)))  # the voice had already said it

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
            if capture and not wire:
                capture.receive(e)
            if kind == "audio":
                rid, pcm = e["reply_id"], e["pcm"]
                queue.append((rid, pcm, capture.pending.popleft() if capture else None))
                queued[rid] += len(pcm)
                e = dict(type=kind, reply_id=rid, samples=len(pcm))
            events.append((elapsed(), e))
            if kind == "error":
                raise RuntimeError(e)
            if kind == "call":
                workers.append(group.create_task(answer(e["call_id"], e.get("query", ""))))
            elif matcher and (matched := matcher.observe(e, scheduled)):
                for line in matched:
                    scheduled.remove(line)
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
            if at + len(pcm) <= len(near):
                scheduled.append(lines[-1])
            pending.remove((line, pcm))

    # A separate FIFO keeps delayed microphone packets off the speaker clock.
    delayed = asyncio.Queue() if uplink and uplink.kind == "jitter" else None

    async def send_delayed():
        while True:
            due, pcm = await delayed.get()
            await asyncio.sleep(max(0, due - elapsed()))
            await transport.send_audio(pcm, RATE)
            delayed.task_done()

    await transport.connect(case["settings"])
    try:
        loop = asyncio.get_running_loop()
        start = loop.time()
        position = 0
        workers = []
        begun, drained = set(), set()
        async with asyncio.TaskGroup() as group:
            workers.append(group.create_task(receive()))
            if delayed is not None:
                workers.append(group.create_task(send_delayed()))
            for i in range(0, len(near), BLOCK):
                end = min(len(near), i+BLOCK)
                if restart is not None and i >= round(restart * RATE):
                    mic.restart()
                    await transport.send_control(dict(type="sage.input.reset", reason="restart"))
                    restart = None
                if inject and i >= round(inject["at"]*RATE):
                    await transport.send_control(dict(type="sage.inject", query=inject["query"], content=inject["content"]))
                    inject = None
                for rid in finished:
                    if rid not in drained and not queued[rid]:
                        ends.append(i)
                        drained.add(rid)
                if stop_after_reply and drained and not queue:
                    break
                rendered = np.zeros(end-i, np.float32)
                j, active = i, set()
                while queue and j < end:
                    rid, pcm, chunk = queue.popleft()
                    if rid not in begun:
                        starts.append(j)
                        events.append((j/RATE, dict(type="played", reply_id=rid)))
                        begun.add(rid)
                    n = min(end-j, len(pcm))
                    rendered[j-i:j-i+n] = pcm[:n] / 32768
                    queued[rid] -= n
                    played[rid] += n
                    active.add(rid)
                    if capture:
                        capture.played(chunk, j, n)
                    j += n
                    if n < len(pcm):
                        queue.appendleft((rid, pcm[n:], chunk))
                schedule(i, end, j)
                block = mic.mix(rendered, near[i:end], played_samples=j-i)
                await asyncio.sleep(max(0, end/RATE-elapsed()))
                position = end
                for rid in active:
                    await report(rid, end)
                if uplink:
                    block, due = uplink.process(block, j-i, end/RATE)
                pcm = (block.clip(-1, 1)*32767).astype("<i2")
                if delayed is None:
                    await transport.send_audio(pcm, RATE)
                else:
                    delayed.put_nowait((due, pcm))
                if capture:
                    capture.append(pcm, rendered)
            if delayed is not None:
                await delayed.join()
            await asyncio.sleep(.1)
            for worker in workers:
                worker.cancel()
    finally:
        await transport.close()
    result = summarize(events, lines, played)
    if save_capture is not None:
        capture.save(result)
    return result
