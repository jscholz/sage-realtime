"""In a call, a supervisor delegation always reaches the agent. Its answer is spoken unless the voice already gave it."""
import asyncio
import json
import random
import subprocess
from collections import Counter
from unittest.mock import patch

from test_assist import ROOT, QUESTION
from test_one_answer import PLAIN, Judge, Rig, cut_reply
from test_personal_handover import DENTIST, INVENTED, Slow
import replay_one_answer as replay
from sage_assist import Assist, Completion
from sage_realtime.config import Policy
from sage_assist.supervisor import COMPARE, adds_to_reply, classify_reply, substantive

BUTTONS = "What do these buttons do?"
FILLERS = ("I'm ready when you are.", "Okay, I'll wait.")
BASE = "258356a"  # the last commit before this rule


class Held(Judge):
    """A comparison that answers when the test releases it."""

    def __init__(self, decisions=(), speak=True):
        super().__init__(decisions, speak)
        self.gate = asyncio.Event()

    async def complete(self, messages, **kwargs):
        if "backend" in json.loads(messages[-1]["content"]):
            await self.gate.wait()
        return await super().complete(messages, **kwargs)


def hands(r):
    return r.link.of("sage.handover")


def model(r, uid="utt_1"):
    return [s[3] for s in r.spoken if s[:2] == (uid, "model")]


async def replied(r, *texts, question=QUESTION):
    """The voice completes its replies before the transcript, and so before the supervisor's verdict."""
    await r.step(user_speaking=True, dt=0)
    for text in texts:
        await r.step("speak", text, end_of_turn=True)
    await r.step()
    await r.hear("utt_1", question)


def withdrawn(r, first=("delegate", "supervisor")):
    """The agent was asked once and its answer was not spoken: the call is abandoned and the log says why."""
    call = r.requests[0].call_id
    assert [c["target"] for c in r.link.of("sage.cancel")] == [call] and not r.link.of("conversation.item.create")
    assert r.receipts == ["applied", "cancelled"] and len(r.requests) == 1
    assert not [s for s in r.spoken if s[1] != "model"], r.spoken
    assert not r.server.pending and not r.server.ready and not r.server.handovers and not r.server.calls
    confirmed, = [e for e in r.logs if e.get("decision") == "confirmed"]
    assert confirmed == dict(type="assist.decision", utterance_id="utt_1", decision="confirmed",
                             reason="backend_agrees", query=hands(r)[0]["query"], call_id=call)
    assert [d for d in r.decisions() if d[0] != "leave"] == [first, ("confirmed", "backend_agrees")]
    assert not [e for e in r.logs if e["type"] == "assist.error"] and not r.link.of("sage.inject")
    assert r.a.turns["utt_1"].pending_call is None and len(r.llm.compared) == 1


async def defect():
    # The call that prompted the rule: the voice finished a reply before each delegation arrived.
    # An empty reply, and an invented one that differs from the agent's, are followed by the agent's answer.
    for text in FILLERS + ("Play, volume up, and volume down.",):
        r = Rig(("delegate",))
        await replied(r, text, question=BUTTONS)
        hand, = hands(r)
        assert set(hand) == PLAIN and (hand["utterance_id"], hand["query"]) == ("utt_1", BUTTONS)
        await r.step()
        assert r.receipts == ["applied"] and len(r.requests) == 1
        r.result.set_result("The left one plays, the others change the volume.")
        await r.finish()
        result = ("utt_1", "result", "completed", "The left one plays, the others change the volume.")
        assert r.spoken == [("utt_1", "model", "completed", text), result]
        assert r.llm.compared == [dict(question=BUTTONS, voice=text, backend=result[3])]
        assert len(hands(r)) == len(r.requests) == len(r.link.of("conversation.item.create")) == 1
        assert r.decisions() == [("delegate", "supervisor")]
        r.quiet()

    # Several completed replies to the utterance are compared together, in one call.
    r = Rig(("delegate",))
    await replied(r, *FILLERS, question=BUTTONS)
    await r.step()
    await r.finish()
    r.answered()
    assert [c["voice"] for c in r.llm.compared] == [" ".join(FILLERS)]
    # The spoken result is not one of the voice's replies.
    assert r.a._said(r.a.turns["utt_1"]) == " ".join(FILLERS)


async def already_said():
    # The voice gave the agent's answer: nothing more is spoken, and nothing waits for the call.
    r = Rig(("delegate",), speak=False)
    await replied(r, "It is Lyon.")
    assert set(hands(r)[0]) == PLAIN
    await r.step()
    r.result.set_result("It is Lyon.")
    await r.finish()
    withdrawn(r)
    assert r.llm.compared == [dict(question=QUESTION, voice="It is Lyon.", backend="It is Lyon.")]
    assert r.spoken == [("utt_1", "model", "completed", "It is Lyon.")]
    assert "[backend confirmed the model's answer]" in [line for _, line in r.a.lines]
    # The server ignores a late output for the abandoned call.
    assert r.server.accept_output(r.requests[0].call_id, lambda: ("It is Lyon.", "ok")) == (None, [])

    # The same when the merged audit asks for the tool.
    r = Rig((), speak=False, audit="merged", auditor=replay.Auditor(["tool"]), promise_delay=0)
    await replied(r, "It is Lyon.")
    await r.step()
    await r.finish()
    withdrawn(r, ("tool", "audit"))


async def silent_voice():
    # Nothing to compare: the decider is not asked, and the result is not delayed.
    r = Rig(("delegate",), speak=False)
    await r.step(user_speaking=True, dt=0)
    await r.step()
    await r.hear("utt_1")
    await r.step()
    await r.finish()
    r.answered()
    assert not r.llm.compared and len(r.llm.contexts) == 1

    # A reply that was cut, or that is still being spoken when the answer is ready, is not a completed reply.
    r = Rig(("delegate", "leave"), speak=False)
    await cut_reply(r, "before")
    await r.step()
    await r.finish()
    r.answered()
    assert not r.llm.compared and len(hands(r)) == 1

    # Without a decider there is no comparison either. (A request about the user's data needs no supervisor.)
    r = Rig()
    r.a.decider = None
    await replied(r, INVENTED, question=DENTIST)
    await r.step()
    await r.finish()
    r.answered()
    assert not r.llm.compared and not r.llm.contexts and r.decisions() == [("delegate", "personal-request")]


async def fail_open():
    # A comparison that fails in any way lets the answer through.
    for verdict in (TimeoutError(), RuntimeError("down"), "", "not json", "[]", '{"talk":false}', '{"speak":"no"}',
                    '{"speak":null}', '{"speak":true}'):
        r = Rig(("delegate",), speak=verdict)
        await replied(r, "It is Lyon.")
        await r.step()
        await r.finish()
        r.answered()
        assert len(r.llm.compared) == 1, verdict
    # Only a literal false withholds it, also inside surrounding text.
    for verdict in ('{"speak":false}', 'Result:\n{"speak": false}\n'):
        r = Rig(("delegate",), speak=verdict)
        await replied(r, "It is Lyon.")
        await r.step()
        await r.finish()
        withdrawn(r)

    class Hangs:
        async def complete(self, messages, **kwargs):
            await asyncio.sleep(60)

    real = asyncio.timeout
    with patch.object(asyncio, "timeout", lambda seconds: real(.01)):
        assert await adds_to_reply(Hangs(), QUESTION, "It is Lyon.", "It is Lyon.") is True

    class Records:
        async def complete(self, messages, *, schema, options, timeout_s):
            self.call = messages, schema, options, timeout_s
            return Completion('{"speak":false}')

    llm = Records()
    assert await adds_to_reply(llm, QUESTION, "It is Lyon.", "B", {"reasoning_effort": "low"}) is False
    messages, schema, options, timeout_s = llm.call
    assert messages[0] == dict(role="system", content=COMPARE)
    assert json.loads(messages[1]["content"]) == dict(question=QUESTION, voice="It is Lyon.", backend="B")
    assert schema["properties"] == dict(speak=dict(type="boolean")) and timeout_s == 4
    assert options == {"temperature": 0, "max_tokens": 1000, "reasoning_effort": "low"}


async def one_handover():
    async def done(r, compared):
        await asyncio.sleep(.06)  # any promise timer
        await r.flush()
        await r.step()
        await r.finish()
        r.answered()
        hand, = hands(r)
        assert hand["utterance_id"] == "utt_1" and r.receipts == ["applied"]
        assert len(r.llm.compared) == compared and not [d for d in r.decisions() if d[0] in ("retry", "covered")]
        return hand

    # A promise, then the supervisor's delegation: the promise retry finds the request already sent.
    r = Rig(("delegate",), promise_delay=.02)
    await replied(r, "Let me check.")
    assert set(await done(r, 0)) == PLAIN  # a promise is not compared: the answer is simply spoken
    assert r.decisions() == [("delegate", "supervisor")]

    # The delegation first (the voice is silent), then a promise.
    r = Rig(("delegate",), promise_delay=.02)
    await r.step(user_speaking=True, dt=0)
    await r.step()
    await r.hear("utt_1")
    await r.step()  # the server applies the hand-over
    await r.step("speak", "Let me check.", end_of_turn=True)
    assert set(await done(r, 0)) == PLAIN

    # The supervisor leaves it, the promise retry hands over, and a revision that the supervisor
    # would delegate adds nothing.
    r = Rig(("leave", "leave", "delegate"), promise_delay=.02)
    await r.step(user_speaking=True, dt=0)
    await r.step()
    await r.hear("utt_1")
    await r.step("speak", "Let me check.", end_of_turn=True)
    await asyncio.sleep(.06)
    await r.flush()
    assert r.decisions() == [("leave", "supervisor"), ("delegate", "promise")]
    await r.hear("utt_1", QUESTION + " Please.")
    hand = await done(r, 0)
    assert set(hand) == PLAIN and len(r.llm.contexts) == 2  # the promise retry is unconditional too

    # Two promises in a row. The second finds the first call outstanding, or already answered.
    for answered in (False, True):
        r = Rig(("leave", "leave", "leave"), promise_delay=.02)
        await r.step(user_speaking=True, dt=0)
        await r.step()
        await r.hear("utt_1")
        await r.step("speak", "Let me check.", end_of_turn=True)
        await asyncio.sleep(.06)
        await r.flush()
        await r.step()
        assert len(r.requests) == 1 and r.receipts == ["applied"]
        if answered:
            await r.finish()
        await r.step("speak", "I'll check.", end_of_turn=True)
        assert model(r) == ["Let me check.", "I'll check."]
        hand = await done(r, 0)
        assert set(hand) == PLAIN and r.decisions() == [("leave", "supervisor"), ("delegate", "promise")]
        assert r.a._said(r.a.turns["utt_1"]) == "Let me check. I'll check."

    # A request about the user's data, then a promise.
    r = Rig(promise_delay=.02)
    await r.step(user_speaking=True, dt=0)
    await r.step()
    await r.hear("utt_1", DENTIST)
    await r.step()
    await r.step("speak", "Let me check.", end_of_turn=True)
    assert set(await done(r, 0)) == PLAIN and r.decisions() == [("delegate", "personal-request")]

    # A cut promise and a delegation, in either order.
    for first in ("delegate", "cut"):
        r = Rig(("delegate", "leave"), promise_delay=.02)
        await r.step(user_speaking=True, dt=0)
        await r.step("speak", "Let me check", dt=0)
        if first == "delegate":
            await r.hear("utt_1")
        await r.step("speak", " that")
        cut = await r.step("barge", user_speaking=True, dt=.05)
        assert any(e.get("cause") == "barge_in" for e in cut)
        if first == "cut":
            await r.hear("utt_1")
        await done(r, 0)

    # A request about the user's data, then the supervisor's delegation for the same utterance.
    r = Rig()
    r.llm = r.a.decider = Slow(("delegate",))
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", INVENTED[:16])
    await r.hear("utt_1", "What time is it there")
    assert not r.link.sent
    await r.step("speak", INVENTED[16:], end_of_turn=True)
    await r.hear("utt_1", DENTIST)
    r.llm.gate.set()
    await r.flush()
    assert r.llm.contexts and set(await done(r, 1)) == PLAIN
    assert [d for d in r.decisions() if d[0] != "leave"] == [("delegate", "personal-request")]


async def local_guard():
    # What the classifier says about the replies heard on the call. The first two are decided
    # locally. The others are not fillers to it, so the decider (and its prompt) judges them.
    kinds = {text: classify_reply(text, BUTTONS, covered=True) for text in (
        "Okay.", "Sure.", "Hello! Let me check the buttons for you", "I'm ready when you are", "Okay, I'll wait")}
    assert list(kinds.values()) == ["promise", "promise", "promise", "answer", "answer"], kinds
    for voice, compared in (("Okay.", False), ("Sure.", False), ("Yes.", False), ("It's Lyon.", True), ("Rome.", True),
                            ("Hello! Let me check the buttons for you", False), ("I can't see your screen.", False),
                            ("I'm ready when you are", True), ("Okay, I'll wait", True), ("It is Lyon.", True)):
        assert substantive(BUTTONS, voice) is compared, voice
    # Without a transcript there is no question to compare against.
    assert not substantive("", "It is Lyon indeed.") and not substantive(" ", "It is Lyon indeed.")

    # A decider that would withhold everything is not asked, and the answer is spoken.
    for voice in ("Okay.", "Sure.", "Hello! Let me check the buttons for you."):
        r = Rig(("delegate",), speak=False, promise_delay=60)
        await replied(r, voice)
        await r.step()
        await r.finish()
        r.answered()
        assert not r.llm.compared and model(r) == [voice]
    # The same without a transcript: the promise retry asks with the voice's own words.
    r = Rig(("leave",), speak=False, promise_delay=.02)
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", "Let me check.", end_of_turn=True)
    await asyncio.sleep(.06)
    await r.flush()
    await r.step()
    await r.step("speak", "It is Lyon, I think.", end_of_turn=True)
    assert hands(r)[0]["query"] == "Let me check." and not r.a.turns["utt_1"].text
    await r.finish()
    r.answered()
    assert not r.llm.compared

    # Muted: nothing is compared or withheld. The result is returned, and the server keeps it.
    r = Rig(("delegate",), speak=False)
    await replied(r, "It is Lyon.")
    await r.step()
    for e in r.server.set_mute(True):
        await r.handle(e)
    await r.a.observe_settings(dict(mute=True))
    await r.finish()
    assert not r.llm.compared and not r.link.of("sage.cancel") and len(r.link.of("conversation.item.create")) == 1
    assert r.server.kept == {r.requests[0].call_id}


async def expired():
    def failed(r):
        return [e["status"] for e in r.logs if e["type"] == "assist.handover_failed"]

    # The verdict arrives at the start of a 31-second reply. The agent is asked in the next second, while
    # the voice is still speaking. Nothing expires, nothing is sent again. The agent's answer is kept until
    # the reply has ended, compared with it once, and then follows it.
    r = Rig(("delegate",))
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", "Well,")
    await r.hear("utt_1")
    assert not r.requests
    for _ in range(30):
        await r.step("speak", " and")
        assert len(r.requests) == 1 and r.receipts == ["applied"]
    r.result.set_result("Paris.")  # the agent answers while the voice is still speaking
    await r.flush()
    await r.step("speak", " and")
    assert [s[1] for s in r.spoken] == [] and not r.link.of("conversation.item.create") and not r.llm.compared
    await r.step("speak", " done.", end_of_turn=True)
    assert [s[1] for s in r.spoken] == ["model"] and len(r.link.of("conversation.item.create")) == 1
    assert len(r.llm.compared) == 1 and r.llm.compared[0]["voice"].endswith("done.")
    await r.step("result", end_of_turn=True)
    await r.step()
    await r.finish()
    r.answered()
    assert len(hands(r)) == 1 and set(hands(r)[0]) == PLAIN and not failed(r)
    assert r.receipts == ["applied"] and [s[1] for s in r.spoken] == ["model", "result"]
    assert r.decisions() == [("delegate", "supervisor")]

    # The same, but the agent's answer adds nothing to what the voice is saying: it is withdrawn when the reply
    # has ended, not spoken after it (an answer compared mid-reply would find nothing complete to compare with).
    r = Rig(("delegate",), False)
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", "The capital of France")
    await r.hear("utt_1")
    await r.step("speak", " is")
    assert len(r.requests) == 1
    r.result.set_result("Paris.")
    await r.flush()
    await r.step("speak", " Paris,")
    assert not r.llm.compared and not r.link.of("sage.cancel") and not r.link.of("conversation.item.create")
    await r.step("speak", " of course.", end_of_turn=True)
    await r.step()
    await r.step()
    assert len(r.llm.compared) == 1 and [c["target"] for c in r.link.of("sage.cancel")] == [r.requests[0].call_id]
    assert not r.link.of("conversation.item.create") and [s[1] for s in r.spoken] == ["model"]

    # A late verdict for the previous utterance, during a 15-second reply to the next one.
    r = Rig(("delegate", "leave"))
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", "I'm ready when you are.", end_of_turn=True)
    await r.step()
    await r.step(user_speaking=True)
    new = r.server.utterance_id
    await r.step()
    await r.step("speak", "So,")
    await r.hear("utt_1")
    for _ in range(14):
        await r.step("speak", " and")
        assert len(r.requests) == 1 and r.receipts == ["applied"]
    await r.step("speak", " done.", end_of_turn=True)
    await r.step()
    await r.step()
    await r.finish()
    r.answered()
    assert new != "utt_1" and [h["utterance_id"] for h in hands(r)] == ["utt_1"] and not failed(r)
    assert [s[:2] for s in r.spoken] == [("utt_1", "model"), (new, "model"), ("utt_1", "result")]
    assert len(r.llm.compared) == 1

    # A server that does not hand over during a reply (handover_during_reply off) keeps the hand-over
    # until the reply ends. It expires twice there and is sent a third time. The agent is asked once,
    # and its answer follows the reply.
    waits = Policy(handover_during_reply=False)
    r = Rig(("delegate",), policy=waits)
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", "Well,")
    await r.hear("utt_1")
    for _ in range(30):
        await r.step("speak", " and")
        assert not r.requests
    await r.step("speak", " done.", end_of_turn=True)
    await r.step()
    await r.step()
    await r.finish()
    r.answered()
    assert len(hands(r)) == 3 and all(set(h) == PLAIN for h in hands(r)) and failed(r) == ["expired"] * 2
    assert r.receipts == ["expired", "expired", "applied"] and [s[1] for s in r.spoken] == ["model", "result"]
    assert r.decisions() == [("delegate", "supervisor"), ("retry", "expired"), ("retry", "expired")]

    # The same server, a late verdict for the previous utterance during a 15-second reply to the next one.
    r = Rig(("delegate", "leave"), policy=waits)
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", "I'm ready when you are.", end_of_turn=True)
    await r.step()
    await r.step(user_speaking=True)
    new = r.server.utterance_id
    await r.step()
    await r.step("speak", "So,")
    await r.hear("utt_1")
    for _ in range(14):
        await r.step("speak", " and")
        assert not r.requests
    await r.step("speak", " done.", end_of_turn=True)
    await r.step()
    await r.step()
    await r.finish()
    r.answered()
    assert new != "utt_1" and [h["utterance_id"] for h in hands(r)] == ["utt_1"] * 2 and failed(r) == ["expired"]
    assert [s[:2] for s in r.spoken] == [("utt_1", "model"), (new, "model"), ("utt_1", "result")]
    assert len(r.llm.compared) == 1

    # Three attempts, then it is given up.
    r = Rig(("delegate",), policy=waits)
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", "Well,")
    await r.hear("utt_1")
    for _ in range(40):
        await r.step("speak", " and")
    assert len(hands(r)) == 3 and failed(r) == ["expired"] * 3 and not r.requests


async def asked_again():
    # By design: the user asks, hears a filler, and asks again. Each utterance is delegated and compared
    # with the replies to that utterance only, so the agent is asked twice and its answer is spoken twice.
    r = Rig(("delegate", "delegate"))
    answers = []

    async def agent(request):
        r.requests.append(request)
        answers.append(asyncio.get_running_loop().create_future())
        return await answers[-1]

    r.a.agent = agent
    await replied(r, FILLERS[0], question=BUTTONS)
    await r.step()
    await r.step(user_speaking=True)
    new = r.server.utterance_id
    await r.step("speak", FILLERS[1], end_of_turn=True)
    await r.step()
    await r.hear(new, BUTTONS)
    await r.step()
    for answer in answers:
        answer.set_result("The left one plays, the others change the volume.")
        await r.flush()
        for _ in range(4):
            await r.step()
    assert [(q.utterance_id, q.query) for q in r.requests] == [("utt_1", BUTTONS), (new, BUTTONS)]
    assert [c["voice"] for c in r.llm.compared] == [FILLERS[0], FILLERS[1]]
    assert [s[:2] for s in r.spoken if s[1] == "result"] == [("utt_1", "result"), (new, "result")]
    assert len({s[3] for s in r.spoken if s[1] == "result"}) == 1 and not r.link.of("sage.cancel")


async def live_evaluation():
    # The live evaluation (bench/compare_eval.py) scores the library's own path, guard included. Offline, an
    # oracle scores everything, and a decider that withholds everything is dangerous exactly where the
    # guard does not step in. The guard never decides a case that should not be spoken.
    from bench import compare_eval
    cases = json.loads((ROOT / "bench/compare_cases.json").read_text())
    assert len(cases) >= 28 and all(set(c) == {"kind", "question", "voice", "backend", "speak"} for c in cases)

    class Oracle:
        def __init__(self, fixed=None):
            self.fixed = fixed

        async def complete(self, messages, **kwargs):
            note = json.loads(messages[-1]["content"])
            case, = [c for c in cases if all(c[k] == note[k] for k in note)]
            return Completion(json.dumps(dict(speak=case["speak"] if self.fixed is None else self.fixed)))

    dangerous, annoying, failures, guarded, seconds = await compare_eval.evaluate(Oracle(), cases)
    assert not dangerous and not failures and not annoying and guarded >= 4
    assert all(c["speak"] for c in cases if not substantive(c["question"], c["voice"]))
    assert [c for c in cases if c["voice"] == "Rome." and not c["speak"]]
    assert len(seconds) == len(cases) - guarded
    dangerous, annoying, failures, _, _ = await compare_eval.evaluate(Oracle(False), cases)
    assert len(dangerous) == sum(c["speak"] for c in cases) - guarded and not annoying

    class Down:
        async def complete(self, messages, **kwargs):
            raise TimeoutError()

    dangerous, annoying, failures, _, _ = await compare_eval.evaluate(Down(), cases)
    assert not dangerous and len(failures) == len(cases) - guarded and len(annoying) == sum(not c["speak"] for c in cases)


async def personal():
    # A request about the user's data that the voice answered correctly is not repeated.
    r = Rig(speak=False)
    await replied(r, INVENTED, question=DENTIST)
    await r.step()
    r.result.set_result(INVENTED)
    await r.finish()
    withdrawn(r, ("delegate", "personal-request"))
    assert r.spoken == [("utt_1", "model", "completed", INVENTED)] and not r.llm.contexts
    # A failed comparison lets it through, as for any other delegation.
    r = Rig(speak=TimeoutError())
    await replied(r, INVENTED, question=DENTIST)
    await r.step()
    await r.finish()
    r.answered()
    assert len(r.llm.compared) == 1


async def later_events():
    # A new utterance during the comparison changes nothing: the verdict still applies to the old one.
    for speak in (True, False):
        r = Rig(("delegate", "leave"))
        r.llm = r.a.decider = Held(("delegate", "leave"), speak)
        await replied(r, "It is Lyon.")
        await r.step()
        r.result.set_result("Paris.")
        await r.flush()
        assert len(r.llm.compared) == 0 and not r.link.of("conversation.item.create")
        await r.step(user_speaking=True)
        new = r.server.utterance_id
        await r.step()
        await r.hear(new, "Okay, thanks.")
        r.llm.gate.set()
        await r.flush()
        for _ in range(4):
            await r.step()
        assert len(r.llm.compared) == 1 and new != "utt_1"
        if speak:
            r.answered()
        else:
            withdrawn(r)

    # If the session stopped being a call meanwhile, the answer is delivered whatever the verdict.
    r = Rig(("delegate",))
    r.llm = r.a.decider = Held(("delegate",), False)
    await replied(r, "It is Lyon.")
    await r.step()
    r.result.set_result("Paris.")
    await r.flush()
    await r.a.observe_settings(dict(speak="never"))
    r.llm.gate.set()
    await r.flush()
    assert len(r.link.of("conversation.item.create")) == 1 and not r.link.of("sage.cancel")

    # An integrator that answers the call itself (answer_call) gets the same comparison.
    for speak in (False, True):
        r = Rig(("delegate",), speak=speak)
        r.a.agent = None
        await replied(r, "It is Lyon.")
        await r.step()
        call, = r.server.pending
        assert await r.a.answer_call(call, "It is Lyon.") is speak  # delivered, or withheld
        await r.flush()
        # A second answer for the same call compares nothing, sends nothing and returns the first outcome.
        sent = len(r.link.sent)
        assert await r.a.answer_call(call, "It is Lyon.") is speak and len(r.link.sent) == sent
        assert len(r.llm.compared) == 1 and not r.server.pending
        assert [c["target"] for c in r.link.of("sage.cancel")] == ([] if speak else [call])
        assert len(r.link.of("conversation.item.create")) == speak
    # A call it does not know is answered as before.
    assert await r.a.answer_call("other", "Yes.") is True
    assert r.link.sent[-1]["item"]["call_id"] == "other" and len(r.llm.compared) == 1
    # Two answers at once share one comparison.
    r = Rig(("delegate",))
    r.llm = r.a.decider = Held(("delegate",), False)
    r.a.agent = None
    await replied(r, "It is Lyon.")
    await r.step()
    call, = r.server.pending
    both = [asyncio.ensure_future(r.a.answer_call(call, "It is Lyon.")) for _ in range(2)]
    await r.flush()
    r.llm.gate.set()
    assert await asyncio.gather(*both) == [False, False] and len(r.llm.compared) == 1
    await r.flush()
    assert len(r.link.of("sage.cancel")) == 1 and not r.link.of("conversation.item.create")

    # The request wrapper is told what the voice has said so far, in a call only.
    seen = []

    def wrap(query, context):
        seen.append(context)
        return query

    r = Rig(("delegate",), request_wrapper=wrap)
    await replied(r, *FILLERS, question=BUTTONS)
    assert [c["voice_reply"] for c in seen] == [" ".join(FILLERS)]
    r = Rig(("delegate",), request_wrapper=wrap, checks=True)
    await replied(r, FILLERS[0], question=BUTTONS)
    assert "voice_reply" not in seen[-1] and len(seen) == 2


async def same_as_base():
    """Meetings, explicit checks and checks=False in a meeting send and log exactly what the base revision does."""
    if subprocess.run(["git", "rev-parse", "-q", "--verify", BASE + "^{commit}"], cwd=ROOT,
                      capture_output=True).returncode:
        print("SKIP comparison: no", BASE)
        return
    base, rng = replay.baseline(BASE), random.Random(731)
    cases = [replay.generate(rng) for _ in range(256)]
    on, off = dict(checks=True), dict(checks=False)
    seen = Counter()
    for modes, options in [(("never",), {}), (("when_addressed",), {}), (("never", "when_addressed"), {}),
                           (("always",), on), (("always", "never"), on), (("always", "when_addressed"), on),
                           (("never",), off), (("when_addressed",), off), (("never", "when_addressed"), off)]:
        for i, case in enumerate(cases):
            order = modes if i % 2 else modes[::-1]
            before = await replay.replay(base, order, options, case, Counter())
            # The base does not hold a request at a pause: compare with the continuation window off.
            after = await replay.replay(Assist, order, dict(options, continuation_s=0, personal_interrupts=False), case, seen)
            assert before == after, (modes, options, i, case)
    assert seen["sage.handover"] and seen["conversation.item.create"] and not seen["compared"] and not seen["sage.cancel"]
    # A call is what differs. Every comparison there follows a completed reply, at most one per agent call
    # (replay() asserts both), and a call is withdrawn only on its verdict.
    seen = Counter()
    for case in cases:
        sent, logs, _ = await replay.replay(Assist, ("always",), dict(personal_interrupts=False), case, seen)
        agreed = [e["call_id"] for e in logs if e.get("reason") == "backend_agrees"]
        assert agreed == [c["target"] for c in sent if c["type"] == "sage.cancel"], case
        assert not agreed or case.verdict == "CONFIRMED"
        assert not [e for e in logs if e.get("decision") == "covered"]
    assert seen["compared"] and seen["sage.cancel"] and seen["compared"] > seen["sage.cancel"]


def test_delegate_always():
    asyncio.run(defect())
    asyncio.run(already_said())
    asyncio.run(silent_voice())
    asyncio.run(fail_open())
    asyncio.run(one_handover())
    asyncio.run(local_guard())
    asyncio.run(expired())
    asyncio.run(asked_again())
    asyncio.run(live_evaluation())
    asyncio.run(personal())
    asyncio.run(later_events())
    asyncio.run(same_as_base())


if __name__ == "__main__":
    test_delegate_always()
    print("PASS")
