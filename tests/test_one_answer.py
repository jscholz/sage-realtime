"""Offline call incidents, including Dialogue coverage and speech admission."""
import asyncio
import json
from collections import deque
from types import SimpleNamespace

import numpy as np

from test_assist import Link, LLM, QUESTION, settle
from test_assist_v2 import ASK, CLAIM, reply
from test_audit import session, hear, tool
from trace_harness import Second, Session, dialogue
from sage_assist import Assist, Transcript


class BargeSession(Session):
    def step_g(self, *args, **kwargs):
        unit = yield from super().step_g(*args, **kwargs)
        if unit.action == "barge":
            unit.action, unit.forced, unit.interrupted = "listen", "barge-in", True
        return unit


async def incident(words, age=3, onset_first=False, early_cut_s=3, ready=False):
    now = 0
    steps, logs, requests = deque(), [], []
    server = dialogue.Dialogue(BargeSession(SimpleNamespace(steps=steps, llm=None), ""), clock=lambda: now)
    result = asyncio.get_running_loop().create_future()

    async def agent(request):
        requests.append(request)
        return await result

    link, llm = Link(), LLM(["delegate", "leave"])
    a = Assist(link, decider=llm, agent=agent, voice_filter=False, clock=lambda: now, log=logs.append,
               check_options={"temperature": 0}, early_cut_s=early_cut_s)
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
            elif cmd["type"] == "sage.cancel":
                status, events = server.cancel_target(cmd["target"])
                assert status == "applied"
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
    await step("speak", "The answer")
    for now in range(1, age):
        await step("speak", " is")
        if now == 2:
            await a.transcript(Transcript("utt_1", QUESTION))
            await flush()
            assert len(a.covered) == 1, logs
    now = age
    cut = await step("barge", user_speaking=onset_first)
    assert any(e.get("cause") == "barge_in" for e in cut)
    if not onset_first:
        now += 1
        await step()
        assert len(requests) == 1
        if ready:
            result.set_result("Paris.")
            await flush()
        now = age + 2.2
        await step(user_speaking=True)
    new = server.utterance_id
    await step()
    if words:
        await a.transcript(Transcript(new, words))
        await flush()
    now = age + 10.8
    if not ready:
        result.set_result("Paris.")
    await flush()
    if age <= early_cut_s:
        assert len(requests) == len(link.of("conversation.item.create")) == 1
        assert requests[0].utterance_id == "utt_1"
        assert a.turns["utt_1"].text == " ".join(filter(None, [QUESTION, words]))
        events = await step("result", end_of_turn=True)
        done, = [e for e in events if e["type"] == "sage.reply.done"]
        assert done["text"] == "Paris." and done["reason"] == "completed"
        assert done["source"] == dict(kind="result", call_id=requests[0].call_id)
        assert next(e for e in events if e["type"] == "unit")["admitted"] == [
            dict(kind="result", id=requests[0].call_id)]
    else:
        assert llm.contexts[-1]["latest"] == words and a.current == new
        assert not server.pending and not server.ready
    await step()
    assert not llm.checks and not link.of("sage.inject")
    assert not [e for e in logs if e["type"] in ("assist.check_started", "assist.error")], logs


async def policy():
    # Each completed claim is still playing out when a checker could have intervened.
    for text in (CLAIM, "Your next appointment starts at noon."):
        link, llm = Link(), LLM(["delegate"], "Actually, tomorrow.")
        a = Assist(link, decider=llm)
        await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))
        await a.handle(dict(type="sage.unit", input_seq=2, action="speak", utterance_id="u", reply_id="r"))
        await a.handle(reply(text))
        await hear(a, ASK)
        assert not link.sent and not llm.checks
    # The cut can race an open consultation. The next supervisor sees both parts,
    # including a revision, and only the combined question gets handed over.
    a = Assist(Link(), decider=LLM(["leave", "leave", "delegate"]), clock=lambda: 0)
    await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))
    await hear(a)
    await a.handle(dict(type="sage.unit", input_seq=2, action="speak", utterance_id="u", reply_id="r"))
    await a.handle(dict(reply("The capital"), reason="interrupted"))
    await a.handle(dict(type="sage.utterance", utterance_id="v", started_seq=3))
    for words in ("In English.", "In French."):
        await a.transcript(Transcript("v", words))
        await settle()
        assert a.decider.contexts[-1]["latest"] == QUESTION + " " + words
    hand, = a.link.sent
    assert hand["query"] == QUESTION + " In French." and hand["unless_replied_after"] == "r"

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
        a, logs = await session("leave", "say short\nActually, tomorrow.", mode=mode)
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
    for words in ("", "I can try to do that."):
        asyncio.run(incident(words))
    asyncio.run(incident("In the afternoon.", onset_first=True))
    asyncio.run(incident("What time is it?", age=6))
    asyncio.run(incident("What time is it?", age=6, ready=True))
    asyncio.run(incident("What time is it?", age=6, onset_first=True))
    asyncio.run(incident("What time is it?", early_cut_s=2))


if __name__ == "__main__":
    test_one_answer()
    print("PASS")
