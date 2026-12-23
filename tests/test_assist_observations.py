"""CPU playback parity across client adapters, with an in-memory ordered link."""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_assist import Assist, ExternalTranscripts, Profile, RealtimeLink, Transcript
from sage_assist.observations import TranscriptMatcher, project_events
from sage_bench.metrics import summarize
from sage_bench.runner import run
from sage_bench.transport import SageRealtimeTransport

RATE = 24000
ECHO = "Check the weather tomorrow morning"
QUESTION = "Hey assistant, what is next?"


class Link:
    def __init__(self):
        self.settings = dict(speak="never", input=dict(echo="raw"))
        self.sent = []
        self.inbox = asyncio.Queue()

    async def events(self):
        while (event := await self.inbox.get()) is not None:
            yield event
            self.inbox.task_done()

    async def emit(self, **event):
        self.inbox.put_nowait(event)
        await self.inbox.join()

    async def send(self, event):
        self.sent.append(event)

    async def aclose(self):
        self.inbox.put_nowait(None)


async def remote(link, log, names):
    assist = Assist(link, ExternalTranscripts(), names=names, log=log)
    return (assist.run(), assist.append, assist.playback,
            lambda uid, text: assist.observe_transcript(Transcript(uid, text)), assist.aclose)


async def bench(link, log, names):
    transport = SageRealtimeTransport(log=log)
    with patch.object(RealtimeLink, "connect", return_value=link):
        await transport.connect(dict(link.settings, names=names))

    async def read():
        async for event in transport.events():
            if event["type"] == "error":
                raise AssertionError(event)

    return (read(), lambda pcm: transport.send_audio(np.frombuffer(pcm, "<i2"), RATE),
            transport.send_playback, transport.submit, transport.close)


async def replay(adapter, reports, speak="never"):
    link = Link()
    link.settings["speak"] = speak
    logs = []
    ready = asyncio.Event()

    def log(event):
        logs.append(event)
        if event["type"] in ("assist.transcript", "assist.dropped", "assist.error"):
            ready.set()

    read, append, playback, submit, close = await adapter(link, log, ["assistant"] if speak == "never" else [])
    reader = asyncio.create_task(read)
    try:
        async with asyncio.timeout(2):
            await link.emit(type="session.updated", session=dict(sage=link.settings))
            await link.emit(type="sage.unit", input_seq=1, action="speak", reply_id="r",
                            text=ECHO, client_samples=[0, RATE])
            cursor = 0
            for played, at, queued in reports:
                await append(bytes(2 * (at - cursor)))
                cursor = at
                await playback("r", played, at, queued)
            edge = dict(type="sage.utterance", utterance_id="u", started_seq=12)
            await link.emit(**edge, client_samples=[9*RATE, 10*RATE])
            await link.emit(type="sage.unit", input_seq=12, client_samples=[9*RATE, 10*RATE])
            await link.emit(**edge, ended_seq=13, client_samples=[10*RATE, 11*RATE])
            await link.emit(type="sage.unit", input_seq=13, client_samples=[10*RATE, 11*RATE])
            if speak == "never":
                await link.emit(type="sage.reply_held", utterance_id="u", held_id="offer")
            submit("u", ECHO + " " + QUESTION)
            await ready.wait()
    finally:
        await close()
        await reader
    assert not [e for e in logs if e["type"] == "assist.error"], logs
    assert len([e for e in link.sent if e["type"] == "sage.playback"]) == len(reports)
    return ([e["text"] for e in logs if e["type"] == "assist.transcript"],
            [e["sage"] for e in link.sent if e["type"] == "response.create"])


class Observations(unittest.IsolatedAsyncioTestCase):
    async def test_playback(self):
        grant = [dict(held_id="offer")]
        for label, reports, expected, grants in [
            ("delayed", [(1000, 228000, 200)], QUESTION, grant),
            ("corrected", [(1000, 168000, 500), (500, 228000, 200)], QUESTION, grant),
            ("flushed", [(0, 228000, 200), (0, 228000, 0)], ECHO + " " + QUESTION, []),
        ]:
            for adapter in (remote, bench):
                with self.subTest(case=label, adapter=adapter.__name__):
                    self.assertEqual(await replay(adapter, reports), ([expected], grants))

    async def test_always(self):
        self.assertEqual(await replay(bench, [(1000, 228000, 200)], "always"), ([QUESTION], []))

    async def test_runner_uses_sample_edges_in_always_mode(self):
        class Bridge:
            connect = send_audio = close = AsyncMock()
            submit = Mock()

            async def events(self):
                yield dict(type="utterance_start", utterance_id="u", started_seq=9, client_samples=[0, RATE])
                yield dict(type="utterance_end", utterance_id="u", started_seq=9, ended_seq=10,
                           client_samples=[RATE, RATE*2])
                await asyncio.Event().wait()

        bridge = Bridge()
        case = dict(settings=dict(speak="always"), acoustics=dict(mode="none"), seconds=.2,
                    lines=[dict(at=0, text=QUESTION)], transcript_delay=0)
        tts = Mock()
        tts.synthesize.return_value = np.ones(RATE//10, np.float32)
        await run(case, bridge, tts=tts)
        bridge.submit.assert_called_once_with("u", QUESTION)

    async def test_local_observations(self):
        link = Link()
        assist = Assist(link, ExternalTranscripts())
        report = dict(reply_id="r", played_ms=900, at_sample=RATE)
        for invalid in (dict(played_ms=float("nan")), dict(at_sample=True), dict(queued_ms=-1)):
            self.assertFalse(assist.observe_playback(dict(report, **invalid)))
        self.assertTrue(assist.observe_playback(report))
        self.assertFalse(assist.observe_playback(dict(report, at_sample=1)))
        correction = dict(report, played_ms=400, at_sample=RATE+1)
        self.assertFalse(assist.observe_playback(correction))
        assist.observe_audio(bytes(RATE*6))
        self.assertTrue(assist.observe_playback(correction))
        await assist.observe_settings(dict(mute=True), profile=Profile(agent=dict(name="Guide")),
                                      wake_enabled=False)
        self.assertTrue(assist.muted)
        self.assertFalse(assist.wake_enabled)
        self.assertEqual(assist.names, ("Guide",))
        self.assertEqual(link.sent, [])

    def test_capture_clock(self):
        lines = [dict(start=i, end=i+1, text=str(i)) for i in range(3)]
        events = [
            dict(type="sage.unit", input_seq=5, client_samples=[0, RATE], reply_id="r",
                 admitted=[dict(kind="result", id=c) for c in ("a", "b")]),
            dict(type="sage.unit", input_seq=6, source="filler", client_samples=None),
            dict(type="sage.utterance", started_seq=7, client_samples=[RATE, 2*RATE]),
            dict(type="sage.utterance", started_seq=7, ended_seq=8, client_samples=None),
        ]
        projected = [e for event in events for e in project_events(event)]
        self.assertEqual([e["call_id"] for e in projected if e["type"] == "result"], ["a", "b"])
        records = [(0, dict(type="answered", call_id=c)) for c in ("a", "b")]
        records.extend((1, e) for e in projected)
        records.append((1, dict(type="audio", reply_id="r", samples=RATE)))
        records.append((2, dict(type="played", reply_id="r")))
        self.assertEqual(summarize(records, [], {})["handover_to_spoken"], {"a": 2, "b": 2})
        for stream in (events, projected):
            matcher = TranscriptMatcher()
            self.assertEqual([line for e in stream for line in matcher.observe(e, lines)], lines[1:2])


if __name__ == "__main__":
    unittest.main()
