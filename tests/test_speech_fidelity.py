import asyncio
import base64
import json
import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import speech_fidelity as bench
from bench.speech_score import RATE, normalize, score, transcribe, windows
from sage_bench.tts import TestTone as Tone
from test_sage_bench import Second, session, engine, Session


def heard(text):
    return [(word, i) for i, word in enumerate(normalize(text))]


class Scoring(unittest.TestCase):
    def test_normalization(self):
        for a, b in [
            ("Twenty-one, 1,234 and 3.05 kg!", "21 one thousand two hundred thirty four and three point zero five kilograms"),
            ("the well-lit emeral ds glowed", "The well lit emeralds glowed."),
            ("45% of 88", "forty five percent of eighty-eight"),
            ("In 2024, 107", "in twenty twenty four one hundred and seven"),
        ]:
            self.assertEqual(score(a, heard(b), 8)["wer"], 0)
        self.assertEqual(score("go up go up go down", heard("go up go down"), 5)["errors"], 2)
        self.assertEqual(score("go up go down", heard("go up go up go down"), 6)["errors"], 2)

    def test_spans(self):
        timed = [("a", 0), ("x", 2), ("c", 3), ("y", 10), ("e", 21), ("z", 22)]
        r = score("a b c d e f", timed, 24, [(0, 5), (10, 100)])
        self.assertEqual([s["kind"] for s in r["spans"]], ["slip", "derail", "derail"])
        self.assertEqual(r["spans"][1]["speech_position"], 100)
        self.assertEqual([b["errors"] for b in r["buckets"]], [1, 1, 1])
        self.assertEqual(score("hello world", [], 15)["wer"], 1)

    def test_windows(self):
        audio = np.full(32*RATE, 1000, dtype="<i2")
        audio[14*RATE:14*RATE+RATE//4] = 0
        cuts = list(windows(audio))
        self.assertTrue(14*RATE < cuts[0][1] < 14.25*RATE)
        self.assertEqual(sum(b-a for a, b in cuts), len(audio))
        model = Mock()
        model.transcribe.return_value = ([SimpleNamespace(words=[SimpleNamespace(word="a", start=.25)])], None)
        result = transcribe(audio, "a a a", model)
        self.assertEqual([t for w, t in result["heard"]], [a/RATE+.25 for a, b in cuts])
        for call in model.transcribe.call_args_list:
            self.assertFalse(call.kwargs["condition_on_previous_text"])
            self.assertTrue(call.kwargs["vad_filter"])

    def test_wire_tail(self):
        cap = bench.ReplyCapture()
        for i in range(2):
            cap.receive(dict(type="sage.unit", reply_id="r", end_of_turn=i == 0,
                             speech=[dict(speech_position=i*5, speech_dropped=False)]))
            cap.receive(dict(type="response.output_audio.delta", item_id="r", delta="AQACAA=="))
            cap.played(cap.pending.popleft(), i*4, 2)
        _, replies = cap.collect()
        r = replies["r"]
        audio, positions = bench.timeline(r)
        self.assertEqual(audio.tolist(), [1, 2, 0, 0, 1, 2])
        self.assertEqual(positions, [(0, 0), (4/RATE, 5)])
        self.assertEqual(r["audio_after_text_ended"], 1)

    def test_prompt(self):
        case = dict(kind="prompt", text="Tell a story.", min_seconds=30, id="story")
        tts = Mock(wraps=Tone())

        async def client(url):
            args = bench.parse(["--url", url, "--timeout", "4"])
            session_id, replies = await bench.capture(case, args, tts)
            reply, = replies.values()
            model = Mock()
            model.transcribe.return_value = ([], None)
            bench.evaluate(reply, case, args, model, tts)
            return reply

        steps = [Second(user_speaking=True, plain_ms=700),
                 Second("speak", "A story.", end_of_turn=True, audio=np.full(4800, .1))]
        with patch.object(engine, "Session", Session):
            reply = asyncio.run(session(steps, client))
        tts.synthesize.assert_called_once()
        self.assertEqual(tts.synthesize.call_args.args[0], case["text"])
        self.assertTrue(reply["short"])
        self.assertEqual(reply["text"], "A story.")

    def test_run(self):
        async def client(url):
            args = bench.parse(["--url", url, "--cases", str(folder/"cases.local.json"),
                                "--output", str(folder/"run.json"), "--reference-tts", "--timeout", "3"])
            model = Mock()
            model.transcribe.return_value = ([SimpleNamespace(words=[SimpleNamespace(word="hello", start=0)])], None)
            data = await bench.benchmark(args, model, Tone())
            with patch.object(bench, "capture", side_effect=AssertionError):
                self.assertEqual(await bench.benchmark(args, model, Tone()), data)
            return data

        with TemporaryDirectory(dir=".") as tmp:
            folder = Path(tmp)
            (folder/"cases.local.json").write_text(json.dumps([dict(kind="result", text="Hello.", id="one")]))
            steps = [Second("result", end_of_turn=True, audio=np.full(4800, .1))]
            with patch.object(engine, "Session", Session):
                data = asyncio.run(session(steps, client))
        output = io.StringIO()
        with redirect_stdout(output):
            bench.table(data, dict(data, label="other"))
        for name in ("baseline", "other", "server result 0", "reference result 0"):
            self.assertIn(name, output.getvalue())
        run, = data["runs"]
        self.assertTrue(run["session_id"])
        reply, = run["replies"].values()
        self.assertEqual(reply["text"], "Hello.")
        self.assertEqual(reply["wer"], 0)
        self.assertEqual(reply["reference"]["wer"], 0)
        self.assertEqual(base64.b64decode(reply["pcm16le"]), np.full(4800, 3276, "<i2").tobytes())
