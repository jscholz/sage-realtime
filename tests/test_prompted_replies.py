"""Script model decisions while running the real Session.step_g on CPU."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from trace_harness import Second, dialogue, engine
from sage_realtime.thinker import UnitResult


class PromptedReplies(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(engine.torch.cuda, "synchronize"))
        self.samples = np.zeros(16000, np.float32)
        self.second = Second(end_of_turn=True)
        thinker = Mock(turn_ended=True, forgotten_tokens=0, act_g=self.act_g)
        thinker.cache.length = 0
        thinker.decode_text.return_value = "answer"
        for method in (thinker.hear_g, thinker.inject_g, thinker.read_text_g):
            method.return_value = ()
        s = self.session = engine.Session.__new__(engine.Session)
        engine.SessionOperations.__init__(s, Mock(), thinker)
        s.index, s.since_user, s.awaiting = 0, 10**6, False
        s.assist_bias, s.assist_after, s.assist_units = 0, 1, 3
        s.heard_ms, s.assist_min_speech_ms = 0, 0
        s.frames_when, s.allow_interruption = "always", True
        s.listener, s.router = Mock(), None
        self.evidence = {}
        s.gate_input = lambda samples, *_: (samples, dict(self.evidence), self.second.user_speaking, False)
        s._speak = Mock(return_value=())
        s._continue_tail = Mock(return_value=())
        self.dialogue = dialogue.Dialogue(s)

    def act_g(self, *, force, **kwargs):
        yield from ()
        action = "speak" if force == "reply" else force or self.second.action
        self.session.thinker.turn_ended = action != "speak" or self.second.end_of_turn
        return UnitResult(action, text='{"query":"question"}' if action == "delegate" else "",
                          end_of_turn=self.second.end_of_turn, is_listen=action == "listen")

    def step(self, action="listen", *, speaking=False, end=True, **kwargs):
        self.second = Second(action, user_speaking=speaking, end_of_turn=end)
        return self.session.step(self.samples, **kwargs)

    def test_long_silence(self):
        for n in range(1, 121):
            unit = self.step({40: "speak", 80: "delegate"}.get(n, "listen"))
            self.assertEqual((unit.action, unit.forced), ("listen", "listen"))
            self.assertIsNone(unit.audio)
        self.session._speak.assert_not_called()

    def test_one_answer_including_continuation_and_tail(self):
        self.step(speaking=True)
        self.assertEqual(self.step("speak", end=False).action, "speak")
        self.assertEqual(self.step("speak").action, "speak")
        self.session._tail_open = True
        self.assertIsNone(self.step().forced)
        self.session._tail_open = False
        self.assertEqual(self.step("speak").action, "listen")

    def test_delayed_result(self):
        self.step(speaking=True)
        self.assertEqual(self.step("delegate").action, "delegate")
        for _ in range(4):
            self.assertEqual(self.step("speak").forced, "listen")
        result = engine.ReadyResult("call", "question", "answer")
        unit = self.step(results=[result])  # The model would rather listen. The admitted result is spoken anyway.
        self.session.thinker.inject_g.assert_called_once_with(result.text())
        self.assertEqual((unit.released, unit.action, unit.forced), (["call"], "speak", "reply"))
        self.assertEqual(self.step("speak").action, "listen")

    def test_admitted_result_is_spoken_in_its_own_second(self):
        result = engine.ReadyResult("inject:open", "greet", "Hey, what's up?")
        unit = self.step(results=[result])
        self.assertEqual((unit.released, unit.action, unit.forced), (["inject:open"], "speak", "reply"))
        self.assertEqual(self.step("speak").forced, "listen")  # Spoken once, then nothing is owed.

    def test_results_wait_for_the_first_real_input(self):
        # A client that is still connecting gets filler seconds. A result queued then (an opening
        # line sent at connect) is not admitted until real input has arrived.
        d = self.dialogue
        d.permit = "always"
        d.ready.append(engine.ReadyResult("inject:open", "greet", "Hey, what's up?"))
        for _ in range(2):
            d.step(self.samples, filler=True)
            self.session.thinker.inject_g.assert_not_called()
            self.assertEqual(len(d.ready), 1)
        d.step(self.samples)
        self.session.thinker.inject_g.assert_called_once()
        self.assertFalse(d.ready)
        # Later filler seconds, when a client pauses its stream, admit as usual.
        d.ready.append(engine.ReadyResult("call", "question", "answer"))
        d.step(self.samples, filler=True)
        self.assertEqual(self.session.thinker.inject_g.call_count, 2)

    def heard(self, plain_ms, rms, **kwargs):
        self.evidence = dict(plain_ms=plain_ms, rms=rms, longest_ms=plain_ms)
        unit = self.step(speaking=True, **kwargs)
        self.evidence = {}
        return unit

    def test_weak_sounds_are_not_owed_a_reply(self):
        # A blip, a click and a quiet breath open an utterance. The model may not answer them.
        for plain_ms, rms in ((224, .0024), (64, .0144), (64, .0029), (900, .003)):
            self.heard(plain_ms, rms)
            self.assertEqual(self.step("speak").forced, "listen", (plain_ms, rms))
            self.step()
            self.step()

    def test_real_speech_is_owed_a_reply(self):
        for plain_ms, rms in ((300, .03), (616, .0306), (968, .0815)):  # a quick "yes" and two real one-second utterances
            self.heard(plain_ms, rms)
            self.assertEqual(self.step("speak").action, "speak", (plain_ms, rms))
            self.step()
        # Speech that starts late in one second and carries on is counted together.
        self.heard(136, .0181)
        self.heard(200, .02)
        self.assertEqual(self.step("speak").action, "speak")

    def test_the_seconds_after_playback_need_an_interruption_level(self):
        # The tail of the model's own voice returns just after playback ends.
        self.step(playing=True)
        self.heard(416, .0142)
        self.assertEqual(self.step("speak").forced, "listen")
        self.step()
        # The listener answering at once is louder than that.
        self.step(playing=True)
        self.heard(616, .0306)
        self.assertEqual(self.step("speak").action, "speak")

    def test_model_may_decline_when_disabled(self):
        self.session.policy = self.session.policy.model_copy(update=dict(speak_admitted=False))
        result = engine.ReadyResult("call", "question", "answer")
        self.assertEqual(self.step(results=[result]).action, "listen")
        self.assertEqual(self.step().action, "listen")
        self.assertEqual(self.step("speak").action, "speak")

    def test_live_text_and_context(self):
        self.dialogue.step(self.samples, text="history", hold=True)
        self.assertEqual(self.step("speak").action, "listen")
        self.step(text="question")
        self.assertEqual(self.step("speak").action, "speak")

    def test_explicit_prompts(self):
        self.session.expect_reply()
        self.assertEqual(self.step("speak").action, "speak")
        self.assertEqual(self.step(ask="question").action, "delegate")
        self.assertEqual(self.step(reply_now=True).action, "speak")

    def test_grants(self):
        for mode in ("when_addressed", "never"):
            self.dialogue.set_permit(mode)
            self.dialogue.grant()
            events = self.dialogue.step(self.samples)
            unit, = [e for e in events if e["type"] == "unit"]
            self.assertEqual((unit["action"], unit["forced"]), ("speak", "reply"))

    def test_inject(self):
        d = self.dialogue
        status, events = d.enqueue_injection("note", "question", "answer", "ok", None, d.clock() + 10)
        self.assertEqual(status, "queued")
        self.assertEqual(list(events), [])
        self.second = Second("speak", end_of_turn=True)
        done, = [e for e in d.step(self.samples) if e["type"] == "sage.reply.done"]
        self.assertEqual(done["source"], dict(kind="inject", command_id="note"))

    def test_unprompted_replies(self):
        self.session.policy = engine.Policy(unprompted_replies=True)
        self.assertEqual(self.step("speak").action, "speak")
        self.assertEqual(self.step("delegate").action, "delegate")


if __name__ == "__main__":
    unittest.main()
