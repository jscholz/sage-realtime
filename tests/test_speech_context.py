"""Exercise the real engine and renderer with scripted CPU stand-ins."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.config import Policy
from sage_realtime.dialogue import Dialogue
from sage_realtime.engine import Session
from sage_realtime.results import ReadyResult
from sage_realtime.thinker import SpokenToken, UnitResult

SILENCE = np.zeros(16000, dtype=np.float32)


class Script:
    turn_ended = True
    forgotten_tokens = 0
    cache = SimpleNamespace(length=0)

    def __init__(self):
        self.events = []
        self.piece = None
        self.end = False

    def start(self, prompt):
        pass

    def hear_g(self, *args):
        yield from ()

    def close_interrupted_turn_g(self):
        self.events.append("close")
        self.turn_ended = True
        yield from ()

    def inject_g(self, text):
        self.events.append("inject")
        yield from ()

    def decode_text(self, ids):
        return self.piece

    def act_g(self, force, **kwargs):
        yield from ()
        if self.piece is None or force == "listen":
            self.turn_ended = self.end or force == "listen"
            return UnitResult("listen", is_listen=True)
        self.turn_ended = self.end
        return UnitResult("speak", self.piece, self.end, [SpokenToken(1, None, self.end)])


class Speaker:
    eos = True

    def __init__(self):
        self.starts = []

    def new_cache(self):
        return SimpleNamespace(length=0, position=0)

    def condition(self, ids, hidden):
        return np.zeros((4, 1))

    def generate_g(self, condition, cache, max_new, closing, **kwargs):
        yield from ()
        assert cache.length == cache.position
        self.starts.append(cache.position)
        tokens = [1] * min(25, max_new)
        cache.position += (0 if condition is None else len(condition)) + len(tokens)
        cache.length = cache.position
        return SimpleNamespace(tokens=tokens, reached_eos=closing and self.eos, extra={})


class SpeechContext(unittest.TestCase):
    def setUp(self):
        sync = patch("torch.cuda.synchronize")
        sync.start()
        self.addCleanup(sync.stop)
        self.model = Script()
        self.speaker = Speaker()
        self.last = []
        vocoder = SimpleNamespace(voice="fake", reset=lambda: None, look_ahead=3, stream=self.stream)
        listener = SimpleNamespace(hear=lambda samples: True)
        rt = SimpleNamespace(llm=SimpleNamespace(device="cpu"), tokenizer_file="", speaker=self.speaker,
                             vocoder=vocoder, listener=SimpleNamespace(fork=lambda: listener))
        with patch("sage_realtime.engine.Thinker", return_value=self.model):
            self.session = Session(rt, "", use_gate=False)

    def stream(self, tokens, last):
        self.last.append(last)
        return np.ones(len(tokens), dtype=np.float32)

    def step(self, piece=None, end=False, **kwargs):
        self.model.piece, self.model.end = piece, end
        return self.session.step(SILENCE, **kwargs)

    def test_hard_boundary(self):
        units = [self.step(" another word") for _ in range(120)]
        self.assertLessEqual(max(u.speech[0]["speech_position"] for u in units), 1400)
        self.assertEqual(self.speaker.starts.count(0), 3)
        self.assertEqual(sum(u.speech[0].get("speech_restart", False) for u in units), 2)
        self.assertEqual(self.last.count(True), 2)

    def test_sentence_same_reply(self):
        self.session.policy = Policy(speech_context_limit=30)
        dialogue = Dialogue(self.session)
        for i, piece in enumerate(("First.", " More", " words!", " Next.")):
            self.model.piece, self.model.end = piece, i == 3
            events = dialogue.step(SILENCE)
            unit = next(e for e in events if e["type"] == "unit")
            self.assertEqual(unit["reply_id"], "item_1")
            self.assertEqual(bool(unit["speech"][0].get("speech_restart")), i == 2)
            self.assertEqual(any(e["type"] == "sage.reply.done" for e in events), i == 3)
        self.assertEqual(self.speaker.starts, [0, 29, 58, 0])
        self.assertEqual(self.session.reply_tokens, 100)

    def test_disabled(self):
        self.session.policy = Policy(speech_context_limit=0)
        for i in range(120):
            unit = self.step(" Sentence.")
            self.assertNotIn("speech_restart", unit.speech[0])
            self.assertEqual(unit.speech[0]["speech_position"], 29 * (i + 1))

    def test_stop_without_eot(self):
        self.step("A")
        self.model.turn_ended = True
        pause = self.step(end=True, results=[ReadyResult("inject:x", "", "")])
        self.assertFalse(pause.released)
        self.assertTrue(pause.speech_done)
        self.assertEqual(self.step("B", reply_now=True).released, ["inject:x"])
        self.assertEqual(self.speaker.starts, [0, 0])

    def test_pause_and_tail(self):
        self.step("A long unfinished sentence")
        pause = self.step(results=[ReadyResult("result", "", "")])
        self.assertFalse(pause.speech_done)
        self.speaker.eos = False
        self.assertFalse(self.step(" ends here.", end=True).released)
        self.speaker.eos = True
        tail = self.step(end=True)
        self.assertEqual(tail.speech[0]["speech_position"], 83)
        self.assertFalse(tail.released)
        self.assertEqual(self.step("B").released, ["result"])
        self.assertEqual(self.speaker.starts, [0, 29, 58, 0])

    def test_forced_release(self):
        self.session._inbox.max_hold_units = 1
        self.step("A")
        self.assertFalse(self.step(results=[ReadyResult("inject:x", "", "")]).released)
        self.assertEqual(self.step("B").released, ["inject:x"])
        self.assertEqual(self.model.events, ["close", "inject"])
        self.assertEqual(self.speaker.starts, [0, 0])

    def test_forced_release_starts_new_wire_reply(self):
        dialogue = Dialogue(self.session)
        self.session._inbox.max_hold_units = 0
        self.model.piece = "A"
        dialogue.step(SILENCE)
        self.session._inbox.put(ReadyResult("result", "", ""))
        self.model.piece = "B"
        events = dialogue.step(SILENCE)
        done = next(e for e in events if e["type"] == "sage.reply.done")
        self.assertEqual((done["reply_id"], done["text"]), ("item_1", "A"))
        self.assertEqual(dialogue.reply["reply_id"], "item_2")
        self.assertEqual(dialogue.reply["source"]["call_id"], "result")

    def test_small_max_bounds_tail(self):
        self.session.policy = Policy(speech_context_limit=30, speech_context_max=50)
        self.speaker.eos = False
        self.step("A sufficiently long final sentence.", end=True)
        tail = self.step(end=True)
        self.assertEqual(tail.speech[0]["speech_position"], 50)
        self.assertTrue(tail.speech_done)

    def test_restart_does_not_open_admission(self):
        self.session.policy = Policy(speech_context_limit=20)
        self.step("Paragraph\n\n")
        self.assertEqual(self.session.speech_position, 0)
        self.assertTrue(self.session.generating)
        self.assertFalse(self.step("Next", results=[ReadyResult("inject:x", "", "")]).released)

    def test_barge(self):
        self.step("A")
        with patch.object(self.session, "gate_input", return_value=(SILENCE, {}, True, True)):
            self.assertTrue(self.step("B").interrupted)
        self.assertEqual(self.speaker.starts, [0, 0])

    def test_hold_and_cancel(self):
        self.step("A")
        self.assertEqual(self.step("ignored", hold=True).action, "listen")
        self.step("B", reply_now=True)
        self.step("C", interrupt=True)
        self.assertEqual(self.speaker.starts, [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
