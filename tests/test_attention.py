"""CPU replay of wake grants, including late holds and decisions."""
import asyncio
from uuid import uuid4

from test_assist import Assist, Link, LLM, Transcript, settle
from sage_assist import Profile
from sage_assist.observations import TranscriptMatcher
from sage_assist.wake import dismissed


async def exercise():
    name = uuid4().hex
    wake = f"Hey {name}, can you help?"
    follow = "What about next week?"
    events, link = [], Link()
    llm = LLM(["leave", "leave", "delegate", "answer", "leave", "delegate"])
    assist = Assist(link, names=[name], decider=llm, on_decision=events.append)

    async def settings(**options):
        await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="never", **options))))

    async def say(start, text, expected, late=False, end=None):
        uid = str(start)
        await assist.handle(dict(type="sage.utterance", started_seq=start, ended_seq=end or start+2, utterance_id=uid))
        held = dict(type="sage.reply_held", held_id=uid, utterance_id=uid)
        if not late:
            await assist.handle(held)
        await assist.transcript(Transcript(uid, text))
        await settle()
        if late:
            await assist.handle(held)
        grants = [e for e in link.of("response.create") if e.get("sage", {}).get("held_id") == uid]
        assert len(grants) == int(expected), (uid, link.sent)

    await settings()
    await say(1, wake, True)
    await assist.handle(dict(type="sage.reply.done", utterance_id="1", reply_id="r", last_seq=15,
                             text="Yes.", reason="completed", source=dict(kind="model")))
    await say(20, "Side conversation", False)
    await say(35, follow, True, end=42)
    assert link.of("sage.handover")[0]["utterance_id"] == "35"
    await say(60, follow, True, late=True)
    await say(78, "Side conversation", False)
    await say(83, follow, False)
    assert len(link.of("sage.handover")) == 1
    assert [e["reason"] for e in events if e["decision"] == "grant"] == ["addressed", "attention", "attention"]

    assist = Assist(link, profile=Profile(agent=dict(name=name), attention_s=4))
    await settings()
    await say(90, wake, True)
    await say(97, follow, False)
    await settings(attention_s=10)
    await say(100, wake, True)
    await say(110, follow, True)
    await say(114, "Okay, thanks!", False)
    await say(118, follow, False)
    for n, mode in enumerate(("mute", "quiet"), 1):
        await say(120*n, wake, True)
        await settings(**{mode: True})
        await settings()
        await say(120*n+4, follow, False)
    await settings(attention_s=0)
    await say(250, wake, True)
    await say(254, follow, False)
    await settings(attention_s=20)
    await say(260, wake, True)
    await assist.handle(dict(type="sage.command", id=link.sent[-1]["event_id"], status="rejected", reason="stale_held"))
    await say(264, follow, False)
    await say(270, wake, True)
    await settings(attention_s=0)
    await say(274, follow, False)
    await settings(attention_s=20)
    await say(278, follow, False)
    assert all(map(dismissed, ["Thanks, that's all.", "That’s it!", "Never mind", "Stop", "Okay thanks"]))
    assert not dismissed("Stop by tomorrow")
    assert dismissed("Uh... okay, thanks, that's all!")

    assist = Assist(link, names=[name], attention_s=5)
    await settings(attention_s=20, mute=True)
    await settings(attention_s=20)
    assert assist.attention_s == 5
    await say(300, wake, True)
    await say(308, follow, False)
    assist = Assist(link, profile=Profile(agent=dict(name=name)))
    assist.attention_s = 5
    await settings(attention_s=20, quiet=True)
    await settings(attention_s=20)
    assert assist.attention_s == 5
    await say(320, wake, True)
    await assist.handle(dict(type="sage.reply.done", utterance_id="320", reply_id="barge", last_seq=330,
                             text="Wait", reason="interrupted", cause="barge_in"))
    await say(328, follow, True)
    await assist._send("response.create")
    await assist.handle(dict(type="sage.command", id=link.sent[-1]["event_id"], status="rejected"))
    await say(332, follow, True)

    for start, newer_grant in [(340, False), (350, True)]:
        await say(start, wake, True)
        uid = str(start+3)
        await assist.handle(dict(type="sage.utterance", started_seq=start+3, ended_seq=start+4, utterance_id=uid))
        if newer_grant:
            await say(start+5, wake, True)
        else:
            await assist.handle(dict(type="sage.utterance", started_seq=start+5, utterance_id=str(start+5)))
        await assist.transcript(Transcript(uid, "Okay, thanks, that's all."))
        await say(start+5 if not newer_grant else start+8, follow, newer_grant)

    for mode in ("never", "when_addressed"):
        link = Link()
        assist = Assist(link, decider=LLM(["delegate", "delegate"]))
        await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak=mode))))
        await say(400, follow, False)
        await say(405, follow, False)
        assert all(t.waiting_handover is not None for t in assist.turns.values())
        assert not link.of("sage.handover")
        for _ in range(2):
            await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="always"))))
        assert all(t.waiting_handover is None for t in assist.turns.values())
        assert [e["utterance_id"] for e in link.of("sage.handover")] == ["405"]


def test_attention():
    asyncio.run(exercise())


def test_followup_alignment():
    async def replay():
        link, decisions = Link(), []
        assist = Assist(link, names=["assistant"], attention_s=12, decider=LLM(["leave", "delegate"]),
                        on_decision=decisions.append)
        await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))
        await assist.handle(dict(type="sage.utterance", utterance_id="utt_1", started_seq=1, ended_seq=4))
        await assist.handle(dict(type="sage.reply_held", utterance_id="utt_1", held_id="first"))
        await assist.transcript(Transcript("utt_1", "Hey assistant, what is the capital of France?"))
        await settle()

        rate = 24000
        matcher = TranscriptMatcher(rate, overlap=True)
        pending, matched = [], []

        async def edge(start, end=None):
            seq = end or start
            event = dict(type="sage.utterance", utterance_id=f"utt_{start}", started_seq=start,
                         client_samples=[(seq-1)*rate, seq*rate])
            if end:
                event["ended_seq"] = end
            await assist.handle(event)
            for line in matcher.observe(event, pending):
                pending.remove(line)
                matched.append(Transcript(event["utterance_id"], line["text"]))

        await edge(8)
        await assist.handle(dict(type="sage.reply.done", utterance_id="utt_1", reply_id="r", last_seq=8,
                                 text="Paris.", reason="completed", source=dict(kind="model")))
        pending.append(dict(start=9.8, end=12.273, text="And what is the capital of Italy?"))
        await edge(8, 10)
        await edge(11)
        await edge(11, 13)
        await assist.handle(dict(type="sage.reply_held", utterance_id="utt_11", held_id="second"))
        transcript, = matched
        await assist.transcript(transcript)
        await settle()
        assert [(d["utterance_id"], d["decision"], d["reason"]) for d in decisions[-2:]] == [
            ("utt_11", "delegate", "supervisor"), ("utt_11", "grant", "attention")], decisions
        assert link.of("response.create")[-1]["sage"]["held_id"] == "second"

    asyncio.run(replay())


def test_settings():
    from trace_harness import Scenario, Second, replay

    def update(**sage):
        return dict(type="session.update", session=dict(sage=sage))

    agent = dict(name=uuid4().hex)
    changes = (update(profile=dict(agent=agent, attention_s=7)), update(attention_s=0),
               update(profile=dict(agent=agent, attention_s=10)), update(attention_s=-1),
               update(attention_s=20), update(attention_s=20.0))
    events = replay(Scenario([Second(), Second(controls=changes)], assists="client"), "/v1/realtime")
    values = [e["session"]["sage"].get("attention_s") for e in events if e["type"] == "session.updated"]
    assert values == [None, 7, 0, 0, 20, 20.0]
    assert type(values[-2]) is int and type(values[-1]) is float
    assert [e["error"]["code"] for e in events if e["type"] == "error"] == ["unsupported_sage_setting"]


if __name__ == "__main__":
    test_attention()
    test_followup_alignment()
    test_settings()
