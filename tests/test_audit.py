"""Offline merged and shadow protocol replays."""
import asyncio
import json
from unittest.mock import AsyncMock, patch

from test_assist import Link, LLM, QUESTION, settle
from test_assist_v2 import ASK, CLAIM, reply
from sage_assist import Assist, Completion, Transcript
from sage_assist.assist import AuditResult, Consultation
from sage_assist.supervisor import Decision
from sage_assist.audit import PROMPT, TOOL, configure, evaluate, parse


def tool(query):
    return Completion("", tool_calls=(dict(type="function", function=dict(
        name="ask_agent", arguments=json.dumps(dict(query=query)))),))


class Script:
    def __init__(self, *steps):
        self.steps = list(steps)
        self.snapshots = []

    async def complete(self, messages, *, options, timeout_s):
        assert options["tools"] == [TOOL] and options["tool_choice"] == "auto"
        self.snapshots.append(json.loads(messages[-1]["content"]))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, asyncio.Future):
            return await step
        return Completion(step) if isinstance(step, str) else step


async def session(*steps, mode="merged", current=None, **kwargs):
    events = []
    a = Assist(Link(), decider=current or LLM(), audit=mode, auditor=Script(*steps),
               promise_delay=0, on_decision=events.append, log=events.append, **kwargs)
    await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))
    return a, events


async def hear(a, words=QUESTION):
    await a.transcript(Transcript("u", words))
    await settle()


async def actions():
    a, _ = await session("say short\nParis.", checks=True, result_filter=str.upper)
    await hear(a)
    inject, = a.link.of("sage.inject")
    assert inject["content"] == "PARIS." and "correction_of" not in inject
    assert not a.decider.contexts and not a.decider.checks

    a, _ = await session("leave", "say short\nActually, Paris.", checks=True)
    await hear(a)
    assert not a.link.sent
    await a.handle(reply("London."))
    await settle()
    assert a.link.of("sage.inject")[0]["correction_of"] == "r"
    assert [x["reply"] for x in a.auditor.snapshots] == ["", "London."]
    for action in ("quiet", "resume"):
        a, _ = await session(action)
        a.quiet = action == "resume"
        await hear(a)
        assert a.link.of("sage.quiet")[0]["on"] == (action == "quiet")

    agent = AsyncMock(return_value="done")
    a, _ = await session(tool("verify"), checks=True, request_wrapper=lambda q, ctx: "wrapped " + q,
                         agent=agent, result_filter=str.upper)
    await a.handle(reply("Your meeting is tomorrow."))
    await hear(a, ASK)
    cmd, = a.link.of("sage.handover")
    assert cmd["unless_replied_after"] == "r" and cmd["query"] == "wrapped verify"
    for cid in ("1", "1", "2"):
        await a.handle(dict(type="response.function_call_arguments.done", name="ask_agent",
                            call_id=cid, arguments=json.dumps(dict(request=cmd["query"])),
                            sage=dict(utterance_id="u", origin="handover")))
    await settle()
    agent.assert_awaited_once()
    assert agent.await_args.args[0].query == cmd["query"]
    assert any("DONE" in e["item"]["output"] for e in a.link.of("conversation.item.create"))
    await a.handle(dict(reply("Done.", "result"), source=dict(kind="result", call_id="1")))
    await settle()
    assert len(a.auditor.snapshots) == 1 and not a.decider.checks


async def guards():
    a, _ = await session("quiet", supervisor=False)
    await hear(a)
    assert not a.link.sent and not a.decider.contexts
    a, _ = await session(TimeoutError(), names=["Helper"])
    a.speak = "never"
    await a.handle(dict(type="sage.reply_held", held_id="h", utterance_id="u"))
    await hear(a, "Helper, " + QUESTION)
    assert [c["type"] for c in a.link.sent] == ["response.create"]
    a, events = await session(TimeoutError(), checks=True)
    await hear(a, ASK)
    assert a.link.of("sage.handover")[0]["query"] == ASK
    assert any(e.get("error") == "TimeoutError" for e in events)
    a, _ = await session("ask_agent(bad)")
    await hear(a)
    assert not a.link.sent
    a, _ = await session("say short\nIncorrect.", names=["Helper"])
    a.speak = "never"
    await a.handle(dict(type="sage.reply_held", held_id="h", utterance_id="u"))
    await hear(a, "Helper, " + ASK)
    assert [c["type"] for c in a.link.sent] == ["sage.handover", "response.create"]
    assert not a.auditor.snapshots

    a, _ = await session(tool("lookup"), "leave", personal_handover=False)
    await hear(a, ASK)
    hand, = a.link.of("sage.handover")
    await a.handle(dict(type="sage.command", id=hand["event_id"], status="covered",
                        reason="model_replied", reply_id="r"))
    await a.handle(reply("Sure,"))
    await settle()
    retry = a.link.of("sage.handover")[1]
    assert set(retry) == {"type", "event_id", "utterance_id", "query"} and retry["query"] == "lookup"

    # Inside the attention window the audit's judgment decides: "leave" (people talking to each other) grants nothing.
    a, _ = await session("leave", names=["Helper"])
    a.speak = "never"
    a._attention_turn = "previous"
    a._attention_overlap = a._attention_end = 0
    await a.handle(dict(type="sage.reply_held", held_id="h", utterance_id="u"))
    await hear(a, "The slides are ready.")
    assert not a.link.sent
    a, _ = await session("quiet", self_speech_filter=True)
    with patch.object(a.self_speech, "clean", return_value=""):
        await hear(a)
    assert not a.auditor.snapshots


async def races():
    a, _ = await session("say short\nParis.", tool("Verify the claimed appointment."), checks=True)
    await hear(a)
    await a.handle(reply("Paris. Your appointment is at noon."))
    await settle()
    assert a.link.of("sage.handover")[0]["unless_replied_after"] == "r"
    assert len(a.auditor.snapshots) == 2

    # In a call the audit's hand-over is unconditional.
    a, _ = await session("leave", "leave")
    await hear(a)
    await a.handle(reply("Sure,"))
    await settle()
    hand, = a.link.of("sage.handover")
    assert set(hand) == {"type", "event_id", "utterance_id", "query"}

    for change in ("revision", "reply", "mute"):
        pending = asyncio.get_running_loop().create_future()
        a, _ = await session(pending, "leave")
        await hear(a)
        if change == "revision":
            await hear(a, "Something else.")
        elif change == "reply":
            await a.handle(reply("Paris."))
        else:
            await a.mute(True)
        pending.set_result(tool("stale"))
        await settle()
        assert not a.link.of("sage.handover")
    a, _ = await session("say short\nParis.", "leave")
    await a.handle(dict(type="sage.unit", input_seq=2, utterance_id="u", action="speak", text="The"))
    await hear(a)
    await a.handle(reply("The answer is Paris."))
    await settle()
    assert not a.link.sent and len(a.auditor.snapshots) == 2


async def shadow():
    pending = asyncio.get_running_loop().create_future()
    a, events = await session(pending, mode="shadow", current=LLM(["delegate"]))
    await hear(a)
    assert a.link.of("sage.handover") and not a.link.of("sage.quiet")
    pending.set_result(Completion("quiet"))
    await settle()
    comparison = next(e for e in events if e["type"] == "assist.audit_shadow")
    assert comparison["separate"] == "tool" and comparison["merged"] == "quiet"
    assert not a.link.of("sage.quiet")
    for step, expected in [(tool("lookup"), "tool"), ("say short\nYes.", "say"),
                           ("leave", "leave"), ("resume", "resume"), (TimeoutError(), "leave")]:
        a, events = await session(step, mode="shadow", current=LLM(["quiet"]))
        await hear(a)
        assert [e["type"] for e in a.link.sent] == ["sage.quiet"]
        log, callback = [e for e in events if e["type"] == "assist.audit_shadow"]
        assert log["utterance_id"] == "u" and callback["merged"] == expected and log["separate"] == "quiet"
        assert log["merged_ms"] >= 0 and log["separate_ms"] >= 0


async def adapter():
    import httpx

    default = LLM()
    assert configure(default, {"options": {}})[0] is default
    endpoint = dict(base_url="https://unused.invalid/v1", api_key="test", model="audit",
                    extra=dict(temperature=1))
    llm, options = configure(default, dict(llm=endpoint, options=dict(temperature=0)))

    async def post(client, url, *, json):
        assert url == endpoint["base_url"] + "/chat/completions"
        assert client.headers["Authorization"] == "Bearer test"
        assert json["temperature"] == 0 and json["model"] == "audit" and json["tools"] == [TOOL]
        message = dict(content=None, tool_calls=tool("lookup").tool_calls)
        return httpx.Response(200, request=httpx.Request("POST", url), json=dict(choices=[dict(message=message)]))

    with patch.object(httpx.AsyncClient, "post", post):
        result = await evaluate(llm, {}, options)
    assert result.decision == "tool" and result.query == "lookup"


async def grants():
    held = dict(type="sage.reply_held", held_id="h", utterance_id="u")
    for result in ("leave", "say short\nParis.", tool("lookup")):
        pending = asyncio.get_running_loop().create_future()
        a, _ = await session(pending, names=["Helper"])
        a.speak = "never"
        a._attention_turn = "previous"
        a._attention_overlap = a._attention_end = 0
        await a.handle(held)
        await hear(a)
        assert not a.link.sent
        pending.set_result(Completion(result) if isinstance(result, str) else result)
        await settle()
        assert bool(a.link.of("response.create")) == (result != "leave")
        assert bool(a.link.of("sage.handover")) == (not isinstance(result, str))
        assert not a.link.of("sage.inject")

    pending = asyncio.get_running_loop().create_future()
    a, _ = await session(pending, "say short\nActually, Paris.", names=["Helper"])
    a.speak = "never"
    await a.handle(held)
    await hear(a, "Helper, " + QUESTION)
    assert a.link.of("response.create")
    pending.set_result(Completion("say short\nParis."))
    await settle()
    assert not a.link.of("sage.inject")
    await a.handle(reply("London."))
    await settle()
    assert a.link.of("sage.inject")[0]["correction_of"] == "r"

    # The voice completed before the transcript, then the session changed to held speech.
    a, _ = await session("say short\nActually, Paris.")
    await a.handle(reply("London."))
    a.speak = "never"
    await a.handle(held)
    await hear(a)
    assert not a.link.sent
    await a.handle(dict(type="sage.reply_dropped", held_id="h", reason="granted"))
    assert a.link.of("sage.inject")[0]["correction_of"] == "r"

    a, events = await session("say short\nParis.", "leave")
    a.speak = "never"
    await hear(a)
    await hear(a, "Revised question?")
    assert any(e["type"] == "assist.dropped" and e["reason"] == "revision" for e in events)


async def late_tools():
    for source in ("model", "result"):
        pending = asyncio.get_running_loop().create_future()
        a, _ = await session(pending)
        await hear(a)
        await a.handle(dict(reply(""), reason="cancelled", source=dict(kind=source)))
        pending.set_result(tool("lookup"))
        await settle()
        assert bool(a.link.of("sage.handover")) == (source == "model")

    pending = asyncio.get_running_loop().create_future()
    a, _ = await session(pending)
    a.speak = "never"
    await a.handle(reply(CLAIM))
    await hear(a, ASK)
    await a.handle(dict(type="sage.utterance", utterance_id="next", started_seq=3))
    pending.set_result(tool("verify"))
    await settle()
    hand, = a.link.of("sage.handover")
    assert hand["ttl_ms"] == 2000 and hand["utterance_id"] == "u"

    a, _ = await session("leave", "leave")
    await hear(a)
    await a.handle(reply("Sure,"))
    await settle()
    hand, = a.link.of("sage.handover")
    await a.handle(dict(type="sage.command", id=hand["event_id"], status="covered",
                        reason="model_replied", reply_id="r"))
    assert len(a.link.of("sage.handover")) == 1


async def comparisons():
    agent = AsyncMock(return_value="done")
    a, _ = await session("leave", mode="shadow", early_handoff=True, agent=agent)
    await hear(a)
    await a.handle(dict(type="sage.unit", input_seq=2, utterance_id="u", action="speak",
                        text="I'll ask the agent."))
    await settle()
    agent.assert_awaited_once()

    for words, outcome in [(CLAIM, "say"), ("I'll ask the agent.", "tool")]:
        a, events = await session("leave", "leave", "leave", mode="shadow", checks=True,
                                  current=LLM(answer="Actually, no."))
        await hear(a, ASK)
        await hear(a, ASK + " Please.")
        await a.handle(reply(words))
        await settle()
        await settle()
        logs = [e for e in events if e["type"] == "assist.audit_shadow" and "user_name" not in e]
        assert [(e["revision"], e["reply_id"]) for e in logs] == [(1, None), (2, None), (2, "r")]
        assert logs[-1]["separate"] == outcome, logs

    a, events = await session("leave", "leave", "leave", mode="shadow")
    await hear(a)
    for rid in ("r", "r", "next"):
        await a.handle(reply("Paris.", rid))
        await settle()
    assert [e["reply_id"] for e in events
            if e["type"] == "assist.audit_shadow" and "user_name" not in e] == [None, "r", "next"]


async def failures():
    for mode in ("merged", "shadow"):
        events = []
        a = Assist(Link(), audit=mode, log=events.append)
        assert a.audit == "separate" and events[0]["type"] == "assist.warning"
    for step, error in [("bad", "AuditParseError"), (TimeoutError(), "TimeoutError")]:
        a, events = await session(step)
        await hear(a)
        assert next(e for e in events if e["type"] == "assist.audit")["error"] == error

    import httpx
    response = httpx.Response(400, request=httpx.Request("POST", "https://unused.invalid"))
    rejected = httpx.HTTPStatusError("unsupported tools", request=response.request, response=response)
    for words, expected in [("say short\nYes.", "say"), ("leave", "leave"), ("quiet", "leave")]:
        llm = AsyncMock()
        llm.complete.side_effect = [rejected, Completion(words)]
        assert (await evaluate(llm, {}, dict(temperature=0))).decision == expected
        first, second = llm.complete.await_args_list
        assert first.kwargs["options"]["tool_choice"] == "auto"
        assert second.kwargs["options"] == dict(temperature=0)

    for status, attempts in [(400, 2), (500, 1)]:
        response = httpx.Response(status, request=rejected.request)
        llm = AsyncMock()
        llm.complete.side_effect = httpx.HTTPStatusError("failed", request=response.request, response=response)
        try:
            await evaluate(llm, {}, {})
        except httpx.HTTPStatusError:
            assert llm.complete.await_count == attempts
        else:
            raise AssertionError("HTTP error swallowed")


async def executor_kinds():
    handover = [dict(type="sage.handover", utterance_id="u", query="Paris", unless_replied=True)]
    inject = [dict(type="sage.inject", utterance_id="u", query=QUESTION, content="Paris")]
    quiet = [dict(type="sage.quiet", on=True)]
    resume = [dict(type="sage.quiet", on=False)]
    for kind, separate, merged in (
        ("leave", [], []),
        ("answer", [], []),
        ("delegate", handover, []),
        ("say", [], inject),
        ("tool", [], handover),
        ("quiet", quiet, quiet),
        ("resume", resume, resume),
        ("unknown", [], []),
    ):
        for mode, expected in (("separate", separate), ("merged", merged)):
            a, _ = await session(mode=mode, checks=True)
            turn = a.turns["u"]
            turn.text = QUESTION
            a.quiet = kind == "resume" or (mode == "merged" and kind in ("answer", "unknown"))
            decision = Decision(kind, "Paris")
            if mode == "merged":
                result = AuditResult(decision, dict(latest=QUESTION, profile=dict(abilities="")),
                                     turn.revision, None, 0, None)
            else:
                result = Consultation(decision, "consult", QUESTION, None, None)
            await a._execute(turn, result)
            commands = [{k: v for k, v in cmd.items() if k != "event_id"} for cmd in a.link.sent]
            assert commands == expected, (mode, kind, commands)


async def mode_matrix():
    for mode in ("separate", "merged", "shadow", "unavailable"):
        for change in ("revision", "mute", "reply", "grant"):
            gate = asyncio.Event()

            class Delayed(LLM):
                async def complete(self, *args, **kwargs):
                    await gate.wait()
                    return await super().complete(*args, **kwargs)

            logs = []
            pending = asyncio.get_running_loop().create_future()
            unavailable = mode == "unavailable"
            decider = Delayed(["leave" if mode == "shadow" else "quiet", "leave"])
            a = Assist(Link(), decider=decider, names=["Helper"], log=logs.append,
                       audit="merged" if unavailable else mode, supervisor=not unavailable,
                       auditor=Script(pending, "leave"))
            if unavailable:
                assert a.audit == "separate" and logs[0]["reason"] == "no_auditor"
            await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))
            if change == "grant":
                held = dict(type="sage.reply_held", utterance_id="u", held_id="h")
                await a.handle(held)
                await hear(a, "Helper, " + QUESTION)
                for key in ("h", "second", "second"):
                    await a.handle(dict(held, held_id=key))
                assert [e["sage"]["held_id"] for e in a.link.of("response.create")] == ["h", "second"]
            else:
                await hear(a)
                if change == "revision":
                    await hear(a, "What is the new question?")
                elif change == "mute":
                    await a.observe_settings(dict(mute=True))
                else:
                    await a.handle(reply("Paris."))
            pending.set_result(Completion("quiet"))
            gate.set()
            await settle()
            if a.tasks:
                await asyncio.gather(*list(a.tasks))
            assert not any(e["type"] == "assist.error" for e in logs), logs
            expected = ["response.create"] * 2 if change == "grant" else []
            if (mode == "separate" and change in ("reply", "grant")) or (mode == "merged" and change == "grant"):
                expected.append("sage.quiet")
            assert [e["type"] for e in a.link.sent] == expected, (mode, change, logs)


async def delayed_check():
    # A check targets a reply even when a later transcript changes the query.
    # Exercise the real separate fallback with the supervisor disabled.
    for mode in ("separate", "shadow", "unavailable"):
        for mute in (True, False):
            gate = asyncio.Event()

            class Checker(LLM):
                async def complete(self, messages, **kwargs):
                    if "latest" not in json.loads(messages[-1]["content"]):
                        await gate.wait()
                    return await super().complete(messages, **kwargs)

            a, events = await session("quiet", "quiet", "quiet", checks=True,
                                      current=Checker(answer="Actually, there is a meeting."),
                                      supervisor=mode != "unavailable",
                                      mode="merged" if mode == "unavailable" else mode)
            await hear(a, ASK)
            await a.handle(reply(CLAIM))
            await settle()
            assert any(e["type"] == "assist.check_started" for e in events)
            await hear(a, QUESTION)
            await a.observe_settings(dict(mute=mute))
            gate.set()
            await asyncio.gather(*list(a.tasks))
            assert not any(e["type"] == "assist.error" for e in events)
            if mute:
                assert not a.link.sent
            else:
                command, = a.link.sent
                assert command["type"] == "sage.inject" and command["correction_of"] == "r"
                assert command["query"] == ASK


def test_audit():
    call = tool("q").tool_calls
    call[0]["function"]["arguments"] = json.dumps(dict(query="q", extra=True))
    calls = (dict(function=dict(name="other")),) + call + tool("second").tool_calls
    assert parse(Completion("text", tool_calls=calls)).query == "q"
    for word in ("leave", "quiet", "resume"):
        assert parse(Completion(word.upper() + "!")).decision == word
    assert parse(Completion("say long\nOne.\nTwo.")).query == "One. Two."
    for bad in (Completion("leave now"), tool(" "), Completion("say long\nActually, no."),
                Completion("say short\n" + "x" * 181)):
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert all(rule in PROMPT for rule in ("right answer", "can't confirm", "mishear names", "self-knowledge"))
    for test in (executor_kinds, mode_matrix, delayed_check, actions, guards, races, shadow, adapter, grants, late_tools, comparisons, failures):
        asyncio.run(test())


if __name__ == "__main__":
    test_audit()
    print("PASS")
