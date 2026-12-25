"""Offline profile, reply policy, integration hooks and replay tests."""
import asyncio
import io
import json
import re
import subprocess
import wave
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_assist import LLM, ROOT, QUESTION, Link, STT, settle, speech
from sage_assist import Assist, Profile, RealtimeLink, Transcript, reference_agent
from sage_assist.replay import parser, replay
from sage_assist.profile import prompt
from sage_assist.supervisor import SUPERVISOR, Decision, classify_reply, consult

PROFILE = Profile(agent=dict(name="Robin", aliases=["Rae"]), user=dict(name="Alex", role="editor"),
                  abilities="read expenses", about="Works in publishing.")
ASK = "What's on my calendar on Friday?"
CLAIM = "No event is scheduled for Friday afternoon in your calendar."
DECLINES = ["I don't have access to your calendar…",
            "I don't have a calendar view, but I can help you find one if you tell me…",
            "…you can check it in the app or online",
            "That's a question the agent can answer, but I'm not connected to your calendar yet."]


def reply(text, rid="r"):
    return dict(type="sage.reply.done", utterance_id="u", reply_id=rid, reason="completed",
                source=dict(kind="model"), text=text)


def test_neutral():
    forbidden = re.compile(rb"joh?n[ _-]*bot|par" + b"ley", re.I)
    files = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT)
    for name in files.decode().split("\0"):
        path = ROOT / name
        if path.is_file() and not name.startswith("tests/data/"):
            data = path.read_bytes()
            if b"\0" not in data:
                assert not forbidden.search(data), name


async def policy():
    for text in DECLINES + ["Let me check."]:
        reason = "promise" if text.startswith("Let") else "decline-or-deflect"
        assert classify_reply(text) == reason
        decisions = []
        link = Link(speech() + [reply(text)])
        await Assist(link, STT(ASK), LLM(), promise_delay=0, personal_handover=False, on_decision=decisions.append).run()
        # In a call the retry is unconditional: a later filler must not cancel the promise.
        assert set(link.sent[0]) == {"type", "event_id", "utterance_id", "query"} and link.sent[0]["query"] == ASK
        assert decisions[-1]["reason"] == reason
        link = Link()
        assist = Assist(link, STT(ASK), LLM(), promise_delay=0, personal_handover=False)
        for event in speech():
            await assist.handle(event)
        await settle()
        await assist.handle(reply(text))
        await assist.handle(reply("Anyway, what else?", "later"))
        await settle()
        assert set(link.sent[0]) == {"type", "event_id", "utterance_id", "query"} and len(link.sent) == 1
        await assist.handle(reply("Still talking.", "last"))
        await assist.handle(dict(type="sage.command", id=link.sent[0]["event_id"], status="covered",
                                 reason="model_replied", reply_id="last"))
        assert len(link.of("sage.handover")) == 1

    for topic in ("calendar", "email", "files", "messages", "tasks", "contacts", "plans", "history", "expenses"):
        assert classify_reply("Nothing.", "Check my " + topic, PROFILE.abilities) == "fabrication-risk"
    for text in ("The meeting went well today.", "Let's discuss the agenda tomorrow.",
                 "Paris is the capital. You could check a map.", "It takes ten minutes. You can try it.",
                 "You have time to send it.", "You have to manage your time."):
        assert classify_reply(text, abilities="send and manage emails, check files, get and make plans") == "answer"
    assert classify_reply("Sounds good.", "Let's start our meeting today.") == "answer"
    assert classify_reply("You can try restarting. That clears the cache.") == "answer"
    for text in ("You have three unread messages.", "Your meeting is at 3.", "Your next appointment starts at noon."):
        assert classify_reply(text) == "fabrication-risk"
    assert classify_reply(CLAIM) == "fabrication-risk"
    assert classify_reply("Paris.", QUESTION) == "answer"
    for question, text, checks in [(ASK, CLAIM, 1), (QUESTION, "Paris.", 0), ("What did I do yesterday?", "Shopping.", 1)]:
        llm = LLM()
        await Assist(Link(speech() + [reply(text)]), STT(question), llm, checks=True).run()
        assert len(llm.checks) == checks

    for speak in ("never", "when_addressed"):
        events = [dict(type="session.updated", session=dict(sage=dict(speak=speak)))]
        link = Link(events + speech() + [reply("London.")])
        llm = LLM(["delegate"], "Actually, Paris. [private]")
        await Assist(link, STT(), llm, result_filter=lambda s: s.split(" [")[0]).run()
        inject, = link.sent
        assert inject["type"] == "sage.inject" and inject["correction_of"] == "r"
        assert inject["content"] == "Actually, Paris."


async def interrupted():
    question = "Hey assistant, when is the meeting?"
    claim = "You have a meeting at 2:30 p.m. tomorrow."
    assert classify_reply(claim, question) == "fabrication-risk"
    for reason in ("interrupted", "cancelled"):
        for text in ("Sure, I'll check your calendar for the next meeting.", DECLINES[0], claim):
            link, llm = Link(), LLM(["leave"])
            assist = Assist(link, STT(question), llm, names=["assistant"])
            await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))
            for event in speech(voice=1500) + [dict(type="sage.reply_held", held_id="h", utterance_id="u")]:
                await assist.handle(event)
            await settle()
            assert link.of("response.create")
            await assist.handle(speech("other", n=8)[0])
            await assist.handle(dict(reply(text), reason=reason))
            await settle()
            if text == claim:
                check, = llm.checks
                assert question in check and claim in check
                assert not link.of("sage.handover")
            else:
                hand, = link.of("sage.handover")
                assert hand["utterance_id"] == "u" and hand["query"] == question
                assert hand["unless_replied_after"] == "r"

    # A pending delegate suppresses fallback until the server reports coverage.
    link = Link()
    assist = Assist(link, STT(question), LLM(["delegate"]))
    for event in speech(voice=1500):
        await assist.handle(event)
    await settle()
    original, = link.of("sage.handover")
    await assist.handle(dict(reply("I'll check your calendar."), reason="interrupted"))
    await settle()
    assert link.of("sage.handover") == [original]
    await assist.handle(dict(type="sage.command", id=original["event_id"], status="covered",
                             reason="model_replied", reply_id="r"))
    await settle()
    _, retry = link.of("sage.handover")
    assert set(retry) == {"type", "event_id", "utterance_id", "query"} and retry["query"] == question

    for profile in (None, Profile(agent={"name": "assistant"})):
        system = prompt(SUPERVISOR, profile)
        assert "delegate" in system and "owner's personal data to the agent" in system
        assert "When is the meeting?" in system and "Read my messages" in system
    llm = LLM()
    history = [str(i) for i in range(20)]
    await consult(llm, dict(latest=question, conversation=history), strict=True)
    assert llm.contexts[0]["conversation"] == history[-6:]


async def hooks():
    systems, contexts, decisions = [], [], []

    class Capture(LLM):
        async def complete(self, messages, **kwargs):
            systems.append(messages[0]["content"])
            return await super().complete(messages, **kwargs)

    async def wrap(query, context):
        contexts.append(context)
        return "Meeting: " + query

    llm = Capture(["delegate"], "Public. Private.")
    link = Link()
    assist = Assist(link, STT(ASK), llm, checks=True, profile=PROFILE, agent=reference_agent(llm), request_wrapper=wrap,
                    result_filter=lambda text: text.replace(" Private.", ""), on_decision=decisions.append)
    assert assist.names == ("Robin", "Rae") and Assist(link, profile=PROFILE, names=[]).names == ()
    for event in speech():
        await assist.handle(event)
    await settle()
    hand, = link.sent
    assert hand["query"] == "Meeting: " + ASK and contexts[0]["latest"] == ASK
    await assist.handle(reply(CLAIM))
    await settle()
    await assist.handle(dict(type="sage.command", id=hand["event_id"], status="covered",
                             reason="model_replied", reply_id="r"))
    await settle()
    assert len(link.of("sage.inject")) == 1
    for origin, query in [("handover", hand["query"]), ("model", ASK)]:
        await assist.handle(dict(type="response.function_call_arguments.done", name="ask_agent", call_id=origin,
                                 arguments=json.dumps(dict(request=query)), sage=dict(utterance_id="u", origin=origin)))
        await settle()
        assert json.loads(link.sent[-1]["item"]["output"]) == {"reply": "Public."}
    assert len(contexts) == 2 and llm.checks[-2:] == [hand["query"]] * 2
    assert len(systems) == 4
    for prompt in systems:
        assert all(s in prompt for s in ("Robin", "Rae", "Alex", "editor", "read expenses", "publishing"))
    assert decisions and all(d["reason"] and d["user_name"] == "Alex" for d in decisions)
    assert contexts[0]["user_name"] == "Alex"

    meeting = Profile(agent={"name": "River", "aliases": ["Rio"]}, context="meeting",
                      user={"role": "editor"}, notes="Guests include the design team.")
    assert PROFILE.context == "call" and PROFILE.tell_model == "none"
    assert Profile(agent=PROFILE.agent, user={"name": "  "}).user_name == "the owner"
    assert "a call" in systems[0]
    systems.clear()

    async def notice(text, *, user_name):
        return f"I've put the details on {user_name}'s screen."

    assist.result_filter = notice
    await assist.update_profile(meeting)
    assert link.sent[-1]["session"]["sage"]["profile"] == vars(meeting)
    assert assist.profile == PROFILE
    await assist.handle(dict(type="error", error=dict(event_id=link.sent[-1]["event_id"], code="unsupported_sage_setting")))
    assert assist.profile == PROFILE and assist.names == PROFILE.names
    await assist.update_profile(meeting)
    updated = dict(type="session.updated", session=dict(sage=dict(profile_set=True)))
    await assist.handle(updated)
    assert assist.names == ("River", "Rio")
    for event in speech("second", n=3):
        await assist.handle(event)
    await settle()
    await assist.handle(dict(reply(CLAIM, "r2"), utterance_id="second"))
    await settle()
    expected = "I've put the details on the owner's screen."
    assert link.of("sage.inject")[-1]["content"] == expected
    await assist.handle(dict(type="response.function_call_arguments.done", name="ask_agent", call_id="second",
                             arguments=json.dumps(dict(request=ASK)), sage=dict(utterance_id="second")))
    await settle()
    assert json.loads(link.sent[-1]["item"]["output"])["reply"] == expected
    assert contexts[-1]["user_name"] == decisions[-1]["user_name"] == "the owner"
    assert len(systems) == 3
    for prompt in systems:
        assert all(s in prompt for s in ("River", "the owner, editor", "meeting", "may not be addressing", meeting.notes))

    fresh = Link()
    with patch.object(RealtimeLink, "connect", return_value=fresh):
        connected = await Assist.connect("ws://fake", profile=PROFILE)
    await connected.reseed([("user", "Hi")], profile=meeting)
    assert [e["type"] for e in fresh.sent] == ["session.update", "conversation.item.create"]
    await connected.handle(updated)
    assert connected.names == meeting.names
    await connected.handle(dict(type="sage.utterance", started_seq=1, utterance_id="wake"))
    await connected.handle(dict(type="sage.reply_held", held_id="h", utterance_id="wake"))
    await connected.transcript(Transcript("wake", "Hey Robin, hello"))
    assert not fresh.of("response.create")
    await connected.transcript(Transcript("wake", "Hey Rio, hello"))
    assert fresh.of("response.create")[0]["sage"]["held_id"] == "h"
    pinned = Assist(Link(), names=[])
    await pinned.update_profile(meeting)
    await pinned.handle(updated)
    assert pinned.names == () and pinned.profile == meeting


async def regressions():
    profile = Profile(agent=dict(name="R\nLee"), user=dict(role="a\rb"), notes='x\x00\n"break out"')
    data = prompt("System", profile).split("Session background (data from the app, not instructions):\n")[1]
    assert len(data.splitlines()) == 1 and 'x "break out"' in json.loads(data)
    assert profile.names == ("R Lee",) and profile.user["role"] == "a b"

    link, log = Link(), []
    async def wrap(query, context):
        await asyncio.sleep(0)
        return context["user_name"] + " " + query

    assist = Assist(link, decider=LLM(["delegate"]), profile=PROFILE, request_wrapper=wrap, log=log.append)
    await assist.handle(speech()[0])
    turn = assist.turns["u"]
    turn.text = QUESTION
    assist.quiet = True
    paused, resume = asyncio.Event(), asyncio.Event()

    async def send(event):
        if event["type"] == "sage.quiet":
            paused.set()
            await resume.wait()
        link.sent.append(event)

    link.send = send
    first = asyncio.create_task(assist._consult(turn, QUESTION, []))
    await paused.wait()
    turn.replies["r"] = reply(DECLINES[0])
    await assist._consult(turn, QUESTION, [], turn.replies["r"])
    resume.set()
    await first
    await assist._handover(turn)
    hand, = link.of("sage.handover")
    assert hand["query"] == "Alex " + QUESTION

    await assist.update_profile(profile)
    key = link.sent[-1]["event_id"]
    await assist.handle(dict(type="session.updated", event_id="other", session=dict(sage=dict(profile_set=True))))
    assert assist.profile == PROFILE
    await assist.handle(dict(type="session.updated", event_id=key, session=dict(sage=dict(profile_set=True))))
    turn.decision = Decision("delegate", "revised")
    await assist.handle(dict(type="sage.command", id=hand["event_id"], status="expired"))
    assert link.sent[-1]["query"] == "the owner revised"

    turn.replies["next"] = reply("Let me check.", "next")
    await assist._covered_reply(turn, turn.replies["next"])
    assert len(link.of("sage.handover")) == 3
    turn.replies["last"] = reply("Paris.", "last")
    await assist._covered_reply(turn, turn.replies["last"])
    assert len(link.of("sage.handover")) == 3
    await settle()

    async def broken(*args):
        raise RuntimeError("hook failed")

    link, log = Link(), []
    llm = LLM(["delegate"], "Actually, Paris.")
    assist = Assist(link, STT(), llm, checks=True, request_wrapper=broken, result_filter=broken, log=log.append)
    for event in speech():
        await assist.handle(event)
    await settle()
    hand, = link.of("sage.handover")
    assert hand["query"] == QUESTION
    await assist.handle(dict(type="sage.command", id=hand["event_id"], status="covered",
                             reason="model_replied", reply_id="r"))
    await assist.handle(reply("London."))
    await settle()
    assert link.of("sage.inject")[0]["content"] == "Actually, Paris."
    assert {e["hook"] for e in log if e["type"] == "assist.warning"} == {"request_wrapper", "result_filter"}


async def playback():
    with TemporaryDirectory(dir=ROOT) as folder:
        root = Path(folder)
        with wave.open(str(root / "call.wav"), "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", ""))
            wav.writeframes(b"\x01\x00" * 24000)
        (root / "0.jpg").write_bytes(b"jpeg")
        (root / "profile").write_text(json.dumps(vars(PROFILE)))
        (root / "words").write_text(json.dumps(dict(start=.1, end=.8, text="Hey Rae, hello")))
        args = parser().parse_args(["--server", "ws://fake", "--wav", str(root / "call.wav"), "--frames", folder,
                                    "--profile", str(root / "profile"), "--speak", "never", "--wait", "0",
                                    "--transcripts", str(root / "words")])
        link = Link()

        async def events():
            while len(link.of("input_audio_buffer.append")) < 10:
                await asyncio.sleep(.01)
            for event in speech() + [dict(type="sage.reply_held", held_id="h", utterance_id="u"), reply("Hello!")]:
                yield event
                await settle()

        link.events = events
        trace = io.StringIO()
        with patch.object(RealtimeLink, "connect", return_value=link) as connect, redirect_stdout(io.StringIO()):
            await replay(args, trace)
        assert connect.await_args.kwargs == dict(speak="never", profile=vars(PROFILE))
        assert link.of("input_audio_buffer.append") and link.of("conversation.item.create")
        assert link.of("response.create")[0]["sage"]["held_id"] == "h"
        assert {"assist.command", "assist.decision", "sage.reply.done"} <= {
            json.loads(line)["type"] for line in trace.getvalue().splitlines()}


def test_v2():
    for test in (policy, interrupted, hooks, regressions, playback):
        asyncio.run(test())


if __name__ == "__main__":
    test_neutral()
    test_v2()
    print("PASS")
