"""CPU playback parity across client adapters, with an in-memory ordered link."""
import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_assist import Assist, ExternalTranscripts, Profile, RealtimeLink, Transcript
from sage_assist.observations import TranscriptMatcher, project_events
from sage_assist.replay import timed_transcripts
from sage_bench.scenario import ScriptedDecider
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
            ("regression", [(1000, 168000, 500), (500, 228000, 200)], ECHO + " " + QUESTION, []),
            ("flushed", [(0, 228000, 200), (0, 228000, 0)], ECHO + " " + QUESTION, []),
        ]:
            for adapter in (remote, bench):
                with self.subTest(case=label, adapter=adapter.__name__):
                    self.assertEqual(await replay(adapter, reports), ([expected], grants))

    async def test_device_numbers(self):
        link = Link()
        assist = Assist(link)
        await assist.playback("r", np.float32(3.5), 5.0, None)
        await assist.playback("r", np.int64(4), np.int32(6), np.float32(1))
        self.assertEqual(json.loads(json.dumps(link.sent)), [
            dict(type="sage.playback", reply_id="r", played_ms=3.5, at_sample=5),
            dict(type="sage.playback", reply_id="r", played_ms=4, at_sample=6, queued_ms=1)])
        self.assertTrue(assist.observe_playback(dict(reply_id="r", played_ms=np.float32(5),
                                                     at_sample=np.int64(7), queued_ms=None)))
        stored = assist.self_speech.reports["r"]
        self.assertIsNone(stored["queued_ms"])
        self.assertIsInstance(stored["played_ms"], np.float32)
        self.assertIsInstance(stored["at_sample"], np.int64)

    async def test_wire_values_and_local_filter(self):
        link = Link()
        assist = Assist(link)
        for rid, played, at, queued in [
            ("", -1, -2, -3), (None, None, None, None), (42, True, False, True),
            ("nan", float("nan"), float("nan"), float("nan")),
            ("large", 10**100, 10**100, 0), ("fraction", 2, 5.75, None),
            ("device", np.float32(1), np.int32(2), np.int64(3)),
        ]:
            with self.subTest(reply_id=rid):
                await assist.playback(rid, played, at, queued)
                stored = assist.self_speech.reports[rid]
                self.assertIs(stored["reply_id"], rid)
                self.assertIs(stored["played_ms"], played)
                self.assertIs(stored["at_sample"], at)
                self.assertIs(stored.get("queued_ms"), queued)
                self.assertEqual(link.sent[-1], stored)
        self.assertFalse(assist.observe_playback(dict(reply_id="fraction", played_ms=3, at_sample=5.5)))
        self.assertEqual(assist.self_speech.reports["fraction"]["at_sample"], 5.75)

    def test_playback_independent_of_append_cursor(self):
        assist = Assist(Link())
        report = dict(reply_id="r", played_ms=1, at_sample=5)
        with patch.object(assist.self_speech, "note_playback") as note:
            assist.observe_playback(report)
            note.assert_called_once_with(report)

    async def test_settings_snapshot_and_patch(self):
        assist = Assist(Link())
        await assist.observe_settings(dict(mute=True, quiet=True))
        await assist.observe_settings(dict(input={}))
        self.assertTrue(assist.muted and assist.quiet and assist.raw)
        await assist.handle(dict(type="session.updated", session=dict(sage=dict(input={}))))
        self.assertEqual((assist.muted, assist.quiet, assist.raw), (False, False, False))

    async def test_hook_can_await_nested_tasks(self):
        seen = []

        async def hook(event):
            seen.append(event["seq"])
            if event["seq"] == 1:
                await asyncio.create_task(assist.handle(dict(type="session.updated", seq=2)))
                await asyncio.create_task(assist.observe_settings(dict(mute=True)))

        assist = Assist(Link(), on_event=hook)
        async with asyncio.timeout(2):
            await assist.handle(dict(type="session.updated", seq=1))
        self.assertEqual(seen, [1, 2])
        self.assertTrue(assist.muted)

    async def test_observations_during_hook(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def hook(event):
            entered.set()
            await release.wait()

        assist = Assist(Link(), on_event=hook)
        async with asyncio.timeout(2):
            handler = asyncio.create_task(assist.handle(dict(type="session.updated")))
            await entered.wait()
            try:
                await assist.append(b"ab")
                assist.observe_context([("user", "hello")])
                await assist.playback("r", 2, 1)
                self.assertEqual(assist.cutter.buffer, b"ab")
                self.assertEqual(assist.lines[-1], (None, "You: hello"))
                self.assertIn("r", assist.self_speech.reports)
                with self.assertRaises(TypeError):
                    assist.observe_transcript(Transcript("u", "hello"))
            finally:
                release.set()
                await handler

    def test_observe_audio_input_compatibility(self):
        external = Assist(Link(), ExternalTranscripts())
        for pcm in ("audio", [1, 2], None, np.arange(8)[::2]):
            external.observe_audio(pcm)
        assist = Assist(Link())
        assist.observe_audio([0, 255])
        self.assertEqual(assist.cutter.buffer, bytes([0, 255]))

    async def test_address_policy_and_transport_compatibility(self):
        link = Link()
        with patch.object(RealtimeLink, "connect", return_value=link) as connect:
            await Assist.connect("url", settings=dict(speak="when_addressed"))
            connect.assert_awaited_once_with("url", speak="when_addressed")
            transport = SageRealtimeTransport("url", decider=Mock())
            source = transport.transcripts
            await transport.connect(dict(speak="when_addressed", names=["Guide"]))
            connect.assert_awaited_with("url", speak="never")
        self.assertIs(transport.link, link)
        self.assertIs(transport.assist.transcriber, source)
        self.assertIs(transport.assist.decider, transport.decider)
        self.assertEqual(transport.names, ["Guide"])
        await transport.answer_call("c", "yes")
        self.assertEqual(link.sent[-1]["item"]["call_id"], "c")
        self.assertFalse(transport.assist.lines)

    async def test_always_opt_in(self):
        for active in (False, True):
            decider = Mock()
            transport = SageRealtimeTransport(decider=decider, active_assist=active)
            with patch.object(RealtimeLink, "connect", return_value=Link()):
                await transport.connect(dict(speak="always", names=["Guide"]))
            assist = transport.assist
            self.assertEqual((assist.supervisor, assist.promises, assist.checks), (active,) * 3)
            self.assertIs(assist.decider, decider if active else None)
            self.assertFalse(assist.names)
        check = dict(content=json.dumps(dict(task_id="check_r", query="Verify this")))
        result = await ScriptedDecider([]).complete([check])
        self.assertEqual(json.loads(result.text)["content"], "CONFIRMED")

    async def test_partial_settings_and_sample_width(self):
        for width in (2, 4):
            assist = Assist(Link(), float32=width == 4)
            await assist.observe_settings(dict(mute=True, quiet=True))
            await assist.observe_settings(dict(attention_s=3))
            self.assertTrue(assist.muted and assist.quiet)
            await assist.observe_settings(dict(mute=False))
            self.assertTrue(assist.quiet)
            self.assertFalse(assist.muted)
            await assist.append(bytes(width * 5))
            assist.observe_audio(memoryview(np.zeros(2, np.float32 if width == 4 else np.int16)))
            self.assertEqual(len(assist.cutter.buffer), width * 7)
            with self.assertRaises(ValueError):
                await assist.append(bytes(1))
            self.assertEqual(len(assist.cutter.buffer), width * 7)

    async def test_append_sequences(self):
        for sequence in (list, tuple):
            assist = Assist(Link())
            with self.assertRaises(ValueError):
                await assist.append(sequence([1]))
            with self.assertRaises(TypeError):
                await assist.append(sequence([2, 3]))
            self.assertEqual(assist.cutter.buffer, bytes([2, 3]))
            self.assertEqual(assist.link.sent, [])

    async def test_partial_audio(self):
        assist = Assist(Link(), float32=True)
        await assist.append(b"ab")
        self.assertEqual(len(assist.link.sent), 1)
        self.assertEqual(assist.cutter.buffer, b"ab")
        assist.observe_audio(b"c")
        assist.observe_audio(b"d")
        self.assertEqual(assist.cutter.buffer, b"abcd")
        pcm = Assist(Link())
        pcm.observe_audio(b"x")
        pcm.observe_audio(b"y")
        self.assertEqual(pcm.cutter.buffer, b"xy")

    def test_replay_equal_midpoints_sort_by_text(self):
        path = Mock()
        path.read_text.return_value = "\n".join(json.dumps(dict(start=0, end=1, text=t)) for t in ("z", "a"))
        submitted = []
        feed = timed_transcripts(path, submitted.append)
        feed(dict(type="sage.utterance", utterance_id="u", ended_seq=2, client_samples=[RATE, 2*RATE]))
        self.assertEqual(submitted, [Transcript("u", "a z")])

    def test_replay_capture_clock(self):
        path = Mock()
        path.read_text.return_value = json.dumps(dict(start=0, end=1, text="hello"))
        submitted = []
        feed = timed_transcripts(path, submitted.append)
        edge = dict(type="sage.utterance", started_seq=1, utterance_id="u")
        feed(edge)
        feed(dict(edge, ended_seq=2))
        self.assertEqual(submitted, [])
        feed(dict(edge, source="text", client_samples=[0, RATE]))
        feed(dict(edge, source="text", ended_seq=2))
        self.assertEqual(submitted, [Transcript("u", "hello")])
        rows = [dict(start=0, end=1)]
        self.assertEqual(TranscriptMatcher().observe(dict(edge, ended_seq=2), rows), rows)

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
        self.assertFalse(assist.observe_playback(correction))
        await assist.observe_settings(dict(mute=True), profile=Profile(agent=dict(name="Guide")),
                                      wake_enabled=False)
        self.assertTrue(assist.muted)
        self.assertFalse(assist.wake_enabled)
        self.assertEqual(assist.names, ("Guide",))
        self.assertEqual(link.sent, [])

    def test_overlap_at_both_boundaries(self):
        matcher = TranscriptMatcher(RATE, overlap=True)
        lines = [dict(start=0, end=1), dict(start=.5, end=1.1), dict(start=2, end=3)]
        start = dict(type="utterance_start", client_samples=[RATE, 2*RATE])
        end = dict(type="utterance_end", client_samples=[2*RATE, 3*RATE])
        self.assertEqual(matcher.observe(start, lines), lines[1:2])
        self.assertEqual(matcher.observe(end, lines[2:]), lines[2:])

    def test_warmup_lines(self):
        # Seconds 0-3 were reply playback while a client canceller warmed up.
        for overlap in (True, False):
            matcher = TranscriptMatcher(RATE, overlap=overlap)
            leak = dict(start=.2, end=2.6, text="the agent's own words")
            tail = dict(start=2.8, end=4.9, text="mostly the listener")
            user = dict(start=4.2, end=5.5, text="hello")
            lines = [leak, tail, user]
            units = [dict(type="sage.unit", client_samples=[i*RATE, (i+1)*RATE], evidence=dict(warmup=i < 3))
                     for i in range(4)]
            for unit in units:
                for projected in project_events(unit):
                    self.assertEqual(projected.get("warmup", False), unit["evidence"]["warmup"])
                self.assertEqual(matcher.observe(unit, lines), [])
            self.assertEqual([matcher.warm(line) for line in lines], [True, False, False])
            start = dict(type="utterance_start", client_samples=[4*RATE, 5*RATE])
            end = dict(type="utterance_end", client_samples=[6*RATE, 7*RATE])
            matched = matcher.observe(start, lines) + matcher.observe(end, lines)
            self.assertNotIn(leak, matched)
            self.assertIn(user, matched)
            if overlap:
                self.assertEqual(matcher.dropped, [leak])
        # A session with no warm-up marks never drops anything.
        plain = TranscriptMatcher(RATE, overlap=True)
        plain.observe(dict(type="sage.unit", client_samples=[0, RATE], evidence=dict(warmup=False)), [])
        self.assertFalse(plain.warm(dict(start=0, end=1)))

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
