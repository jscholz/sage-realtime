"""Offline call incidents, including Dialogue coverage and speech admission."""
import asyncio
import json
from collections import deque
from math import ceil
from types import SimpleNamespace

import numpy as np

from test_assist import Link, LLM, QUESTION, STT, settle
from test_assist_v2 import ASK, CLAIM, reply
from test_audit import Script, session, hear, tool
from trace_harness import Second, Session, dialogue
from sage_assist import Assist, Transcript


class BargeSession(Session):
    voice_results = False

    def step_g(self, *args, **kwargs):
        step = self.rt.steps[0]
        if (self.voice_results and kwargs.get("results") and not kwargs.get("hold")
                and step.action == "listen" and not step.user_speaking):
            self.rt.steps[0] = Second("result", end_of_turn=True)
        unit = yield from super().step_g(*args, **kwargs)
        if unit.action == "barge":
            unit.action, unit.forced, unit.interrupted = "listen", "barge-in", True
        return unit


async def incident(words, age=3, onset_first=False, dispatched=False, ready=False):
    start = now = 37.147
    steps, logs, requests = deque(), [], []
    server = dialogue.Dialogue(BargeSession(SimpleNamespace(steps=steps, llm=None), ""), clock=lambda: now)
    result = asyncio.get_running_loop().create_future()

    async def agent(request):
        requests.append(request)
        return await result

    link, llm = Link(), LLM(["delegate", "leave"])
    a = Assist(link, decider=llm, agent=agent, voice_filter=False, clock=lambda: now, log=logs.append,
               check_options={"temperature": 0})
    cursor = 0

    async def flush():
        nonlocal cursor
        await settle()
        while cursor < len(link.sent):
            cmd = link.sent[cursor]
            cursor += 1
            if cmd["type"] == "sage.handover":
                _, events = server.enqueue_handover(cmd["event_id"], cmd["query"], cmd["utterance_id"], now + 12,
                                                     unless_replied=cmd.get("unless_replied", False),
                                                     after=cmd.get("unless_replied_after"))
            else:
                assert cmd["type"] == "conversation.item.create"
                item = cmd["item"]
                assert item["call_id"] == requests[0].call_id
                _, events = server.accept_output(item["call_id"], lambda: (json.loads(item["output"])["reply"], "ok"))
            for e in events:
                await a.handle(e)
            await settle()

    async def step(*args, **kwargs):
        steps.append(Second(*args, **kwargs))
        events = server.step(np.zeros(16000, np.float32))
        for e in events:
            if e["type"] == "unit":
                e = dict(e, type="sage.unit")
            elif e["type"] == "request":
                e = dict(type="response.function_call_arguments.done", name="ask_agent", call_id=e["task_id"],
                         arguments=json.dumps(dict(request=e["query"])), sage=e["sage"])
            await a.handle(e)
        await flush()
        return events

    await step(user_speaking=True)
    if dispatched:
        await step()
        await a.transcript(Transcript("utt_1", QUESTION))
        await flush()
        await step()
        assert len(requests) == 1
    await step("speak", "Let me look" if dispatched else "The answer")
    for second in range(1, ceil(age)):
        now = start + second
        await step("speak", " into that" if dispatched else " is")
        if not dispatched and second == min(2, ceil(age) - 1):
            now = start + min(2, age - .1)
            await a.transcript(Transcript("utt_1", QUESTION))
            await flush()
            assert len(a.covered) == 1, logs
    now = start + age
    cut = await step("barge", user_speaking=onset_first)
    assert any(e.get("cause") == "barge_in" for e in cut)
    if not onset_first:
        now += 1
        await step()
        assert len(requests) == 1
        if ready:
            result.set_result("Paris.")
            await flush()
        now = start + age + 2.2
        await step(user_speaking=True)
    new = server.utterance_id
    events = await step("result", end_of_turn=True) if ready else await step()
    if words:
        await a.transcript(Transcript(new, words))
        await flush()
    now = start + age + 10.8
    if not ready:
        result.set_result("Paris.")
    await flush()
    assert len(requests) == len(link.of("conversation.item.create")) == 1
    assert requests[0].utterance_id == "utt_1"
    assert a.turns["utt_1"].text == QUESTION and a.current == new != "utt_1"
    assert [c["latest"] for c in llm.contexts] == [QUESTION] + ([words] if words else [])
    if not dispatched:
        assert link.of("sage.handover")[-1]["unless_replied_after"] == next(
            e["reply_id"] for e in cut if e["type"] == "sage.reply.done")
    if not ready:
        events = await step("result", end_of_turn=True)
    events.extend(await step())
    done, = [e for e in events if e["type"] == "sage.reply.done"]
    assert done["text"] == "Paris." and done["reason"] == "completed"
    assert done["source"] == dict(kind="result", call_id=requests[0].call_id)
    assert [item for e in events if e["type"] == "unit" for item in e.get("admitted", ())] == [
        dict(kind="result", id=requests[0].call_id)]
    assert not server.pending and not server.ready and not link.of("sage.cancel")
    assert not llm.checks and not link.of("sage.inject")
    assert not [e for e in logs if e["type"] in ("assist.check_started", "assist.error")], logs


class Rig:
    """Assist wired to the server Dialogue. Commands keep their own time to live."""

    def __init__(self, decisions=("delegate", "leave"), **options):
        self.now = 37.147
        self.steps, self.logs, self.requests, self.spoken, self.receipts = deque(), [], [], [], []
        session = BargeSession(SimpleNamespace(steps=self.steps, llm=None), "")
        session.voice_results = True
        self.server = dialogue.Dialogue(session, clock=lambda: self.now)
        self.result = asyncio.get_running_loop().create_future()
        self.link, self.llm, self.cursor = Link(), LLM(list(decisions)), 0
        self.a = Assist(self.link, decider=self.llm, agent=self.agent, voice_filter=False,
                        clock=lambda: self.now, log=self.logs.append, **options)

    async def agent(self, request):
        self.requests.append(request)
        return await self.result

    async def flush(self):
        await settle()
        while self.cursor < len(self.link.sent):
            cmd = self.link.sent[self.cursor]
            self.cursor += 1
            if cmd["type"] == "sage.handover":
                _, events = self.server.enqueue_handover(
                    cmd["event_id"], cmd["query"], cmd["utterance_id"], self.now + cmd.get("ttl_ms", 12000) / 1000,
                    unless_replied=cmd.get("unless_replied", False), after=cmd.get("unless_replied_after"))
            else:
                assert cmd["type"] == "conversation.item.create", cmd
                item = cmd["item"]
                _, events = self.server.accept_output(item["call_id"], lambda: (json.loads(item["output"])["reply"], "ok"))
            for e in list(events):
                await self.handle(e)
            await settle()

    async def handle(self, e):
        if e["type"] == "sage.command":
            self.receipts.append(e["status"])
        await self.a.handle(e)

    async def step(self, *args, dt=1., **kwargs):
        self.now += dt
        self.steps.append(Second(*args, **kwargs))
        events = self.server.step(np.zeros(16000, np.float32))
        for e in events:
            if e["type"] == "unit":
                e = dict(e, type="sage.unit")
            elif e["type"] == "request":
                e = dict(type="response.function_call_arguments.done", name="ask_agent", call_id=e["task_id"],
                         arguments=json.dumps(dict(request=e["query"])), sage=e["sage"])
            elif e["type"] == "sage.reply.done":
                self.spoken.append((e["utterance_id"], e["source"]["kind"], e["reason"], e["text"]))
            await self.handle(e)
        await self.flush()
        return events

    async def hear(self, uid, words=QUESTION):
        await self.a.transcript(Transcript(uid, words))
        await self.flush()

    async def finish(self, seconds=4):
        self.now += 5
        if not self.result.done():
            self.result.set_result("Paris.")
        await self.flush()
        for _ in range(seconds):
            await self.step()

    def decisions(self):
        return [(e["decision"], e["reason"]) for e in self.logs if e["type"] == "assist.decision"]

    def answered(self, uid="utt_1"):
        """Exactly one agent call, voiced once. No check, correction, cancellation or error."""
        assert [r.utterance_id for r in self.requests] == [uid], self.requests
        assert [s for s in self.spoken if s[1] != "model"] == [(uid, "result", "completed", "Paris.")], self.spoken
        assert len(self.link.of("conversation.item.create")) == 1
        self.quiet()

    def quiet(self):
        assert not self.llm.checks and not self.link.of("sage.inject") and not self.link.of("sage.cancel")
        assert not [e for e in self.logs if e["type"] in ("assist.check_started", "assist.error")], self.logs


async def cut_reply(r, decide):
    """A reply to utt_1 is cut after three seconds by the next utterance."""
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", "The answer", dt=0)
    await r.step("speak", " is")
    if decide == "before":
        await r.hear("utt_1")
    await r.step("speak", " is")
    cut = await r.step("barge", user_speaking=True, dt=.05)
    assert any(e.get("cause") == "barge_in" for e in cut)
    if decide == "after_cut":
        await r.hear("utt_1")
    return r.server.utterance_id


async def late_decisions():
    # The supervisor decides after the cut, before or after the server reports the new utterance.
    for decide in ("after_cut", "after_new"):
        r = Rig()
        new = await cut_reply(r, decide)
        await r.step(user_speaking=True)
        if decide == "after_new":
            await r.hear("utt_1")
        hand, = r.link.of("sage.handover")
        assert hand["unless_replied_after"] and "ttl_ms" not in hand and "unless_replied" not in hand
        await r.step()
        await r.hear(new, "I can try to do that.")
        await r.finish()
        r.answered()
        assert r.decisions() == [("delegate", "supervisor"), ("retry", "interrupted"), ("leave", "supervisor")]

    # The model answers the new utterance for three seconds while the decision arrives.
    # The retry must outlive that reply. Two seconds did not.
    r = Rig()
    new = await cut_reply(r, None)
    await r.step("speak", "Sure, I")
    await r.hear("utt_1")
    retry, = r.link.of("sage.handover")
    assert retry["unless_replied_after"] and "ttl_ms" not in retry
    for _ in range(2):
        await r.step("speak", " can")
        assert not r.requests and r.receipts == []
    await r.step("speak", " do.", end_of_turn=True)
    await r.hear(new, "I can try to do that.")
    await r.step()
    assert len(r.requests) == 1 and r.receipts == ["applied"]
    await r.finish()
    r.answered()
    assert (new, "model", "completed", "Sure, I can can do.") in r.spoken

    # An empty cut fragment covers the conditional command without answering.
    r = Rig()
    await r.step(user_speaking=True, dt=0)
    await r.step(dt=.4)
    await r.step("speak", "", dt=.3)
    await r.step("barge", user_speaking=True, dt=.35)
    await r.hear("utt_1")
    assert r.receipts == ["covered"] and r.spoken == [("utt_1", "model", "interrupted", "")]
    await r.step()
    await r.finish()
    r.answered()
    assert r.decisions() == [("delegate", "supervisor"), ("retry", "interrupted")]


async def coverage():
    # A completed answer after the question covers the delegation, and the log says so.
    r = Rig()
    await r.step(user_speaking=True, dt=0)
    done = await r.step("speak", "It is Lyon.", end_of_turn=True)
    rid, = [e["reply_id"] for e in done if e["type"] == "sage.reply.done"]
    await r.step()
    await r.hear("utt_1")
    await r.finish()
    assert not r.link.sent and not r.requests
    covered, = [e for e in r.logs if e.get("decision") == "covered"]
    assert covered == dict(type="assist.decision", utterance_id="utt_1", decision="covered",
                           reason="model_replied", query=QUESTION, reply_id=rid)
    r.quiet()

    # A short answer can finish before the server closes the utterance, about a
    # second after the speech stops. It still covers: the user had stopped talking.
    r = Rig()
    await r.step(user_speaking=True, dt=0)
    await r.step(user_speaking=True)
    done = await r.step("speak", "Rome.", end_of_turn=True)
    quick, = [e for e in done if e["type"] == "sage.reply.done"]
    await r.step()
    await r.step()
    turn = r.a.turns["utt_1"]
    assert turn.end is None or quick["last_seq"] <= turn.end
    await r.hear("utt_1")
    await r.finish()
    assert not r.link.of("sage.handover") and not r.requests
    assert [e["reply_id"] for e in r.logs if e.get("decision") == "covered"] == [quick["reply_id"]]
    r.quiet()

    # A backchannel that ended while the user was still asking is not an answer.
    for text in ("Mm-hm, go on.", "Okay."):
        r = Rig()
        await r.step(user_speaking=True, dt=0)
        done = await r.step("speak", text, end_of_turn=True, user_speaking=True)
        early, = [e for e in done if e["type"] == "sage.reply.done"]
        for _ in range(4):
            await r.step(user_speaking=True)
        await r.step()
        assert early["last_seq"] < r.a.turns["utt_1"].spoke
        await r.hear("utt_1", "So I was thinking about the trip. " + QUESTION)
        hand, = r.link.of("sage.handover")
        assert hand["unless_replied_after"] == early["reply_id"] and "unless_replied" not in hand
        await r.step()
        await r.finish()
        r.answered()
        assert not [e for e in r.logs if e.get("decision") == "covered"]


async def merged_calls():
    def rig(*steps, **options):
        return Rig(audit="merged", auditor=Script(*steps), promise_delay=0, **options)

    def drops(r):
        return [(e["reply_id"], e["reason"]) for e in r.logs if e["type"] == "assist.dropped"]

    # The auditor may not answer in place of the voice, before or after a reply.
    filtered = []
    r = rig("say short\nParis.", result_filter=filtered.append)
    await r.step(user_speaking=True, dt=0)
    await r.step()
    await r.hear("utt_1")
    await r.finish()
    assert not r.link.sent and not r.spoken and drops(r) == [(None, "call_mode")] and not filtered
    assert not r.decisions()

    r = rig("say short\nActually, Paris.", result_filter=filtered.append)
    await r.step(user_speaking=True, dt=0)
    done = await r.step("speak", "It is Lyon.", end_of_turn=True)
    rid, = [e["reply_id"] for e in done if e["type"] == "sage.reply.done"]
    await r.step()
    await r.hear("utt_1")
    await r.finish()
    assert not r.link.sent and drops(r) == [(rid, "call_mode")] and not filtered
    assert r.spoken == [("utt_1", "model", "completed", "It is Lyon.")]

    # A tool decision after a completed reply is covered.
    r = rig(tool(QUESTION))
    await r.step(user_speaking=True, dt=0)
    done = await r.step("speak", "It is Lyon.", end_of_turn=True)
    rid, = [e["reply_id"] for e in done if e["type"] == "sage.reply.done"]
    await r.step()
    await r.hear("utt_1")
    await r.finish()
    assert not r.link.sent and not r.requests
    assert r.decisions() == [("tool", "audit"), ("covered", "model_replied")]
    assert [e["reply_id"] for e in r.logs if e.get("decision") == "covered"] == [rid]

    # A tool decision during a reply waits for its end. A cut reply hands over once.
    r = rig(tool(QUESTION), "leave")
    new = await cut_reply(r, "before")
    await r.step()
    await r.hear(new, "I can try to do that.")
    await r.finish()
    r.answered()
    first, retry = r.link.of("sage.handover")
    assert first["unless_replied"] and retry["unless_replied_after"] and "ttl_ms" not in retry
    assert r.receipts[:2] == ["covered", "applied"]
    assert r.decisions() == [("tool", "audit"), ("retry", "interrupted"), ("leave", "audit")]

    # A saved meeting answer is dropped, unfiltered, when the session becomes a call.
    a, logs = await session("say short\nParis.", result_filter=filtered.append)
    await a.observe_settings(dict(speak="never"))
    await hear(a)
    assert a.turns["u"].waiting_say and not a.link.sent
    await a.observe_settings(dict(speak="always"))
    assert not a.link.sent and not filtered and not a.turns["u"].waiting_say
    assert [e["reason"] for e in logs if e["type"] == "assist.dropped"] == ["call_mode"]


async def policy():
    # Each completed claim is still playing out when a checker could have intervened.
    for text in (CLAIM, "Your next appointment starts at noon."):
        link, llm = Link(), LLM(["delegate"], "Actually, tomorrow.")
        a = Assist(link, decider=llm, personal_handover=False)
        await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))
        await a.handle(dict(type="sage.unit", input_seq=2, action="speak", utterance_id="u", reply_id="r"))
        await a.handle(reply(text))
        await hear(a, ASK)
        assert not link.sent and not llm.checks
    a, _ = await session("say short\nParis.")
    await hear(a)
    assert not a.link.sent

    # Changing modes must preserve the current utterance and its chunk prefix.
    a = Assist(Link(), transcriber=STT("please"), supervisor=False)
    await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))
    await a.handle(dict(reply("Partial"), reason="interrupted"))
    await a.handle(dict(type="sage.utterance", utterance_id="v", started_seq=3))
    await a.observe_settings(dict(speak="never"))
    assert a.current == "v"
    await a.transcript(Transcript("v", "In French"))
    await a.observe_settings(dict(speak="always"))
    await a._listen(a.turns["v"], b"", None)
    assert a.turns["v"].text == "In French please"

    for mode in ("always", "never", "when_addressed"):
        llm = LLM(answer="Actually, tomorrow.")
        a = Assist(Link(), decider=llm, checks=True if mode == "always" else None)
        await a.handle(dict(type="session.updated", session=dict(sage=dict(speak=mode))))
        await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))
        await a.handle(reply(CLAIM))
        await settle()
        assert llm.checks and a.link.of("sage.inject")[0]["correction_of"] == "r"
        await a.handle(dict(type="session.updated", session=dict(sage=dict(speak="always"))))
        assert a.checks == (mode == "always")
    # An in-flight meeting check must not inject after a switch to free speech.
    a = Assist(Link(), decider=LLM(answer="Actually, tomorrow."))
    await a.observe_settings(dict(speak="never"))
    await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))
    await a.handle(reply(CLAIM))
    await a.handle(dict(type="session.updated", session=dict(sage=dict(speak="always"))))
    await settle()
    assert not a.link.sent and not a.checks

    for mode in ("merged", "shadow"):
        a, logs = await session("leave", "say short\nActually, tomorrow.", mode=mode, personal_handover=False)
        await hear(a, ASK)
        await a.handle(reply(CLAIM))
        await settle()
        assert not a.link.sent and not a.decider.checks
        if mode == "shadow":
            assert any(e["type"] == "assist.audit_shadow" for e in logs)
    a, _ = await session(tool("lookup"))
    await a.handle(dict(type="sage.unit", input_seq=2, action="speak", utterance_id="u", reply_id="r"))
    await hear(a)
    hand, = a.link.sent
    await a.handle(dict(type="sage.command", status="covered", reason="model_replied",
                        id=hand["event_id"], reply_id="r"))
    await a.handle(dict(reply("Partial"), reason="cancelled"))
    assert a.link.sent[-1]["unless_replied_after"] == "r"


def test_one_answer():
    asyncio.run(policy())
    asyncio.run(late_decisions())
    asyncio.run(coverage())
    asyncio.run(merged_calls())
    for age in (2., 2.9, 3., 3.05, 3.1, 6., 12.):
        for onset_first in (True, False):
            for words in ("", "I can try to do that."):
                asyncio.run(incident(words, age, onset_first))
    asyncio.run(incident("Okay, thanks.", 4, onset_first=True, dispatched=True))
    asyncio.run(incident("What time is it?", 6, ready=True))


if __name__ == "__main__":
    test_one_answer()
    print("PASS")
