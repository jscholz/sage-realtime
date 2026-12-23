"""CPU regressions for result admission and sage.2 controls."""
import asyncio
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np

from trace_harness import Scenario, Second, Session, app, dialogue, realtime, replay

SILENCE = np.zeros(16000, np.float32)


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.now = 10
        self.steps = deque()
        self.session = Session(SimpleNamespace(steps=self.steps, llm=None), "")
        self.d = dialogue.Dialogue(self.session, clock=lambda: self.now)
        self.inbox = self.session.inbox
        self.driver = object.__new__(app.SessionDriver)
        self.driver.dialogue = self.d
        self.driver.owner = "client"
        self.driver.reference = self.driver.local_events = None
        self.driver.outcomes = {}
        self.driver.transport = SimpleNamespace(send=AsyncMock())
        self.driver.trace = Mock()

    def step(self, *args, **kwargs):
        self.steps.append(Second(*args, **kwargs))
        return self.d.step(SILENCE)

    def command(self, kind, key, **fields):
        message = dict(type=kind, event_id=key, received=self.now, **fields)
        asyncio.run(self.driver.control(message, self.session))
        return self.driver.outcomes[key]["status"]

    def test_one_correction_under_grant(self):
        self.d.set_permit("never")
        self.step(user_speaking=True)
        self.d.grant()
        self.step("speak", "London.", end_of_turn=True)
        self.assertFalse(self.d.granted)
        for key, rid in [("wrong", "item_1"), ("fix", "item_2"), ("again", "item_2")]:
            self.assertEqual(self.command("inject", key, query="Capital?", content="Paris.",
                                          utterance_id="utt_1", correction_of=rid), "queued")
        self.assertEqual(list(self.d.authorized), ["inject:fix"])
        events = self.step("result", end_of_turn=True)
        reply, = [e for e in events if e["type"] == "sage.reply.done"]
        self.assertEqual(reply["source"], dict(kind="inject", command_id="fix"))
        self.assertEqual(reply["text"], "Paris.")
        self.assertFalse(self.d.granted)

    def test_persistent_inbox_and_forced_release(self):
        self.step("speak", "Starting")
        self.inbox.max_hold_units = 3
        self.d.play_until = self.now + 1
        for key in ("one", "two"):
            self.d.offer(key, "query", key)
        self.step("speak", " more", user_speaking=True)
        self.assertFalse(self.inbox.ready)  # playback still queued
        # Even before step 4 (f6c00a8), both ready_unit values were 3.
        # Offered at unit 1, they wait through unit 2 for playback to drain.
        # Only admission to the engine inbox starts the hold timer.
        for _ in range(self.inbox.max_hold_units):
            self.now += 1
            self.step("speak", " more", user_speaking=True)
            self.assertEqual([(r.task_id, r.ready_unit) for r in self.inbox.ready], [("one", 3), ("two", 3)])
        self.step("result", user_speaking=True)
        self.assertTrue(self.inbox.log[0]["forced"])
        self.assertEqual(self.inbox.log[0]["held_units"], 3)
        self.step("result", user_speaking=True)
        self.assertFalse(self.inbox.ready)
        self.assertIsNone(self.d.next_source)

    def test_immediate_policy_and_listen_clear_provenance(self):
        self.inbox.policy = "immediate"
        self.d.inject("i", "q", "answer", "ok", None, 20)
        self.step("listen_result", user_speaking=True)
        self.assertFalse(self.d.injects)
        self.assertIsNone(self.d.next_source)

    def test_expiry_and_supersession_in_inbox(self):
        self.step(user_speaking=True)
        self.d.inject("a", "q", "a", "ok", None, 11)
        self.d.inject("b", "q", "b", "ok", "utt_1", 20)
        self.step(defer=True)
        self.assertEqual(len(self.inbox.ready), 2)
        self.now = 11
        self.inbox.max_hold_units = 1
        events = self.step(user_speaking=True)
        self.assertEqual([e["reason"] for e in events if e["type"] == "sage.command"], ["timeout", "superseded"])
        self.assertFalse(self.inbox.ready)

    def test_deadline_during_dispatch(self):
        self.command("handover", "a", query="a", ttl_ms=1)
        self.command("handover", "b", query="b")
        original = self.session.step_g

        def delayed(*args, **kwargs):
            self.now += 1
            return (yield from original(*args, **kwargs))

        self.session.step_g = delayed
        events = self.step()
        self.assertEqual([(e["id"], e["status"]) for e in events if e["type"] == "sage.command"], [("a", "applied")])
        self.assertEqual([w.id for w in self.d.wanted], ["b"])

    def test_handover_without_permission_and_unused_grant(self):
        self.d.set_permit("never")
        self.command("handover", "a", query="a")
        self.step()
        key, = self.d.pending
        self.d.offer(key, "a", "answer")
        self.assertTrue(any(e["type"] == "held" for e in self.step()))
        self.d.grant()
        self.step("result", end_of_turn=True)
        self.d.grant()
        self.command("handover", "b", query="b")
        self.step()
        self.assertTrue(self.d.granted)
        self.assertFalse(self.d.authorized)

    def test_granted_reply_covers_late_handover(self):
        self.d.set_permit("never")
        self.d.grant()
        self.step("speak", "Checking", user_speaking=True, end_of_turn=True)
        self.command("handover", "late", query="q", utterance_id="utt_1")
        self.step()
        key, = self.d.pending
        self.now += 75
        self.d.offer(key, "q", "answer")
        self.assertEqual(self.d.authorized[key], self.now + 60)
        self.now += 59
        self.step("result", end_of_turn=True)

    def test_result_offer_survives_model_grant(self):
        self.d.set_permit("never")
        self.step(user_speaking=True)
        self.command("handover", "ask", query="q", utterance_id="utt_1")
        self.step()
        key, = self.d.pending
        self.d.offer(key, "q", "answer")
        self.step()
        offer = self.d.result_holds[key]["id"]
        self.step(user_speaking=True)
        self.step("speak")
        self.command("grant", "model", held_id=self.d.held["id"])
        self.step("speak", "New answer", end_of_turn=True)
        self.assertEqual(self.command("grant", "answer", held_id=offer), "applied")
        events = self.step("result", end_of_turn=True)
        self.assertEqual(events[-1]["utterance_id"], "utt_1")

    def test_narrowing_revokes_ready_and_pending(self):
        self.d.set_permit("when_addressed")
        self.step(user_speaking=True)
        self.d.grant()
        self.command("handover", "ask", query="q", utterance_id="utt_1")
        self.step()
        key, = self.d.pending
        self.d.grant()
        self.step("delegate", query="other", user_speaking=True)
        other = next(k for k in self.d.pending if k != key)
        self.assertIn(other, self.d.authorized)
        self.d.set_permit("never")
        self.d.offer(key, "q", "answer")
        self.d.offer(other, "other", "second answer")
        self.assertFalse(self.d.granted_turns or self.d.authorized or self.d.granted)
        self.step()
        self.assertEqual(set(self.d.result_holds), {key, other})

    def test_handover_grant_bound(self):
        self.d.set_permit("never")
        self.step(user_speaking=True)
        self.d.grant()
        self.step()
        self.step(user_speaking=True)
        self.d.grant()
        self.now += 10
        for name, ttl, uid in [("short", 2000, "utt_1"), ("long", 12000, "utt_3")]:
            self.command("handover", name, query=name, ttl_ms=ttl, utterance_id=uid)
            self.step()
        self.now += 112
        for key, query in list(self.d.pending.items()):
            self.d.offer(key, query, "answer")
            self.assertEqual(key in self.d.authorized, query == "long")
        self.now += 60
        self.step()
        self.assertFalse(self.d.ready or self.d.authorized)

    def test_result_offer_absolute_expiry(self):
        self.d.set_permit("never")
        self.d.offer("answer", "q", "answer")
        self.now += 7
        held, = [e for e in self.step() if e["type"] == "held"]
        self.assertEqual((held["kind"], held["call_id"], held["expires_ms"]), ("result", "answer", 13000))
        self.now += 13
        events = self.step() + self.step()
        self.assertEqual([e for e in events if e["type"].startswith("held")],
                         [dict(type="held_dropped", id=held["id"], reason="stale")])
        self.assertFalse(self.d.ready or self.d.result_holds or self.d.ready_at)
        self.assertEqual(self.command("grant", "stale", held_id=held["id"]), "rejected")

    def test_plain_grant_skips_stale(self):
        self.d.set_permit("never")
        self.d.offer("old", "a", "a")
        self.step()
        self.now += 5
        self.d.offer("new", "b", "b")
        self.step()
        self.now += 15
        self.assertEqual(self.command("grant", "g"), "applied")
        self.assertEqual(list(self.d.authorized), ["new"])
        self.assertEqual([r.task_id for r in self.d.ready], ["new"])
        self.assertEqual(self.command("grant", "empty"), "rejected")
        self.assertEqual(self.driver.outcomes["empty"]["reason"], "not_needed")
        self.d.offer("last", "c", "c")
        self.step("result", end_of_turn=True)
        self.step()
        self.now += 20
        self.assertEqual(self.command("grant", "late"), "rejected")
        self.assertEqual(self.driver.outcomes["late"]["reason"], "stale_held")
        self.assertFalse(self.d.granted)

    def test_abandon_notifies_handover_owner(self):
        for i in range(2):
            name = f"ask{i}"
            self.command("handover", name, query=name)
            for event in self.step():
                if event["type"] == "sage.command":
                    asyncio.run(self.driver.send(event))
            call, = self.d.pending
            self.command("cancel", f"cancel{i}", target=call if i else name)
            self.assertEqual(self.driver.outcomes[name]["status"], "cancelled")
            self.assertEqual(self.driver.outcomes[name]["call_id"], call)

    def test_server_duplicates(self):
        self.step("speak", "Starting")
        for _ in range(2):
            self.d.supervise(delegate="q")
        self.assertEqual(len(self.d.wanted), 1)
        self.step("delegate", query="q")
        self.d.supervise(delegate="q")
        self.assertFalse(self.d.wanted)
        self.step("delegate", query="q")
        self.assertEqual(list(self.d.pending.values()), ["q"])

    def test_duplicate_across_utterances(self):
        self.step(user_speaking=True)
        self.d.supervise(delegate="q")
        self.step()
        self.step(user_speaking=True)
        self.step("delegate", query="q")
        self.assertEqual(list(self.d.pending.values()), ["q"])

    def test_pending_cleanup_and_late_output(self):
        self.d.max_pending = 1
        for action in ("timeout", "cancel", "inject"):
            self.step("delegate", query="q")
            key, = self.d.pending
            if action == "timeout":
                self.now += 120
                self.d.expire()
                self.assertEqual(self.d.ready[0].status, "error")
            elif action == "cancel":
                self.assertEqual(self.command(action, action, target=key), "applied")
            else:
                self.assertEqual(self.command(action, action, query="q", content="answer"), "queued")
            self.assertFalse(self.d.pending or self.d.calls or self.d.deadlines)
            asyncio.run(self.driver.control(dict(type="result", args=(key, "q", "late")), self.session))
            self.assertFalse(any(r.content == "late" for r in self.d.ready))
            if action == "timeout":
                self.step("error_result", end_of_turn=True)

    def test_all_outcomes_pending(self):
        limit = self.driver.session_config.policy.history_limit
        self.driver.outcomes = {str(i): dict(status="queued") for i in range(limit)}
        asyncio.run(self.driver.send(dict(type="sage.command", id="new", status="queued")))
        self.assertEqual(len(self.driver.outcomes), limit + 1)

    def test_bounds(self):
        for kind, ttl in (("inject", "expires_ms"), ("handover", "ttl_ms")):
            self.assertEqual(self.command(kind, kind, query="q", content="a", **{ttl: 600001}), "rejected")
            for i in range(17):
                status = self.command(kind, f"{kind}{i}", query="q", content="a")
                self.assertEqual(status, "queued" if i < 16 else "rejected")
        async def churn():
            for i in range(510):
                await self.driver.send(dict(type="sage.command", id=str(i), status="applied"))
        asyncio.run(churn())
        self.assertEqual(len(self.driver.outcomes), 500)
        self.assertIn("inject0", self.driver.outcomes)
        self.assertNotIn("0", self.driver.outcomes)
        self.now += 601
        self.d.expire()
        self.assertFalse(self.d.ready or self.d.wanted)
        for i in range(505):
            self.step("speak", "OK", user_speaking=True, end_of_turn=True)
            self.step("delegate", query=str(i))
            self.d.resolve(next(iter(self.d.pending)))
        for history in (self.d.native, self.d.latest, self.d.reply_order):
            self.assertEqual(len(history), 500)

    def test_coverage_precedes_expiry_while_blocked(self):
        self.step(user_speaking=True)
        self.step("speak", "answer", end_of_turn=True)
        self.d.quiet = self.d.mute = self.d.cancelled = True
        status = self.command("handover", "late", query="q", utterance_id="utt_1", unless_replied=True, ttl_ms=0)
        self.assertEqual(status, "covered")

    def test_cancel_preserves_grant_and_step_can_speak(self):
        self.d.set_permit("never")
        self.d.grant()
        self.step("speak", "start", audio=(0.1,))
        events = self.d.cancel()
        self.assertTrue(self.d.granted)
        self.assertEqual((events[0]["type"], self.d.epoch, self.d.play_until), ("interrupt", 1, 0))
        events = self.step("speak", "new")
        self.assertEqual([e["action"] for e in events if e["type"] == "unit"], ["speak"])
        self.assertEqual(self.d.epoch, 1)

    def test_closed_audio(self):
        adapter = object.__new__(realtime.RealtimeConversation)
        adapter.response = None
        adapter._out = AsyncMock()
        asyncio.run(adapter.send(dict(type="audio", samples=SILENCE)))
        adapter._out.assert_not_awaited()

    def test_optional_event_ids(self):
        controls = tuple(dict(type=k, omit_id=True) for k in ("frames.clear", "keepalive", "grant"))
        for path in ("/ws", "/v1/realtime"):
            for owner in ("server", "client"):
                events = replay(Scenario([Second("speak", "Held"), Second("speak", "OK", controls=controls)], speak="never", assists=owner), path)
                required = owner == "client" and path == "/v1/realtime"
                errors = [e for e in events if e["type"] == "error"]
                self.assertEqual(len(errors), int(required))
                self.assertTrue(any(e["type"] in ("frames_cleared", "sage.frames.cleared") for e in events))
                self.assertEqual(any(e.get("reason") == "granted" for e in events), not required)


if __name__ == "__main__":
    unittest.main()
