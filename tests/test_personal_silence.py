"""In a call, the voice's own reply to a request about the owner's data is stopped when the request is handed over."""
import asyncio

from test_assist import Link, settle
from sage_assist import Assist, Transcript

ASK = "What time is my dentist appointment on Thursday?"


def unit(uid, rid, text, seq, **more):
    return dict(type="sage.unit", input_seq=seq, utterance_id=uid, action="speak", reply_id=rid, text=text, **more)


def done(uid, rid, text, reason, kind="model", **source):
    return dict(type="sage.reply.done", utterance_id=uid, reply_id=rid, reason=reason, text=text, source=dict(kind=kind, **source))


async def session(**options):
    logs, asked = [], []

    async def agent(request):
        asked.append(request)
        return "It is at half past two."

    a = Assist(Link(), agent=agent, voice_filter=False, log=logs.append, **options)
    await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))

    def of(kind):
        return [e for e in a.link.sent if e["type"] == kind]

    def silenced():
        return [e["reply_id"] for e in logs if e.get("decision") == "silenced"]

    return a, of, silenced, asked


async def scenarios():
    # The voice began to answer before the words were known: the reply is stopped first, then the agent is asked.
    a, of, silenced, asked = await session()
    await a.handle(unit("u", "r1", "Your appointment", 5))
    await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1, ended_seq=6))
    assert not of("sage.cancel")
    await a.transcript(Transcript("u", ASK))
    await settle()
    kinds = [e["type"] for e in a.link.sent if e["type"] in ("sage.cancel", "sage.handover")]
    assert kinds == ["sage.cancel", "sage.handover"] and of("sage.cancel")[0]["target"] == "r1" and silenced() == ["r1"]
    assert "unless_replied" not in of("sage.handover")[0]
    # Further seconds of that reply, and its end, ask for nothing more. A cancelled fragment is not an answer
    # to compare the agent's with, and it earns no promise retry.
    await a.handle(unit("u", "r1", " is at 10:", 6))
    await a.handle(done("u", "r1", "Your appointment is at 10:", "cancelled"))
    await settle()
    assert len(of("sage.cancel")) == 1 and len(of("sage.handover")) == 1
    # The voice tries again while the agent works: stopped again. Once the answer is back, the reply is the answer.
    await a.handle(unit("u", "r2", "It is at", 8))
    assert [c["target"] for c in of("sage.cancel")] == ["r1", "r2"]
    await a.handle(done("u", "r2", "It is at", "cancelled"))
    await a.handle(dict(type="response.function_call_arguments.done", name="ask_agent", call_id="c",
                        arguments='{"request": "dentist"}', sage=dict(utterance_id="u", origin="handover")))
    await settle()
    # After a stopped reply the answer comes as an instruction to say it from its first word, for that call.
    (answer,), = [of("sage.inject")]
    assert len(asked) == 1 and not of("conversation.item.create")
    assert (answer["call_id"], answer["content"]) == ("c", "It is at half past two.") and "utterance_id" not in answer
    assert "first word" in answer["query"]
    await a.handle(unit("u", "r3", "It is at half past two.", 14, admitted=[dict(kind="result", id="c")]))
    await a.handle(unit("u", "r3", "", 15))
    assert len(of("sage.cancel")) == 2
    await a.aclose()

    # The voice starts only after the hand-over went out: stopped at its first second.
    a, of, silenced, asked = await session()
    await a.transcript(Transcript("u", ASK))
    await settle()
    assert len(of("sage.handover")) == 1 and not of("sage.cancel")
    await a.handle(unit("u", "r1", "Your", 7))
    assert [c["target"] for c in of("sage.cancel")] == ["r1"]
    await a.aclose()

    # Nothing was stopped: the answer is returned as the call's result, as always.
    a, of, silenced, asked = await session()
    await a.transcript(Transcript("u", ASK))
    await settle()
    await a.handle(dict(type="response.function_call_arguments.done", name="ask_agent", call_id="c",
                        arguments='{"request": "dentist"}', sage=dict(utterance_id="u", origin="handover")))
    await settle()
    assert len(of("conversation.item.create")) == 1 and not of("sage.inject") and not of("sage.cancel")
    await a.aclose()

    # The stopped words come back through a loudspeaker and are heard as a short utterance: it asks nothing.
    a, of, silenced, asked = await session()
    await a.handle(unit("u", "r1", "What time should I come in", 5))
    await a.transcript(Transcript("u", ASK))
    await settle()
    await a.handle(done("u", "r1", "What time should I come in", "cancelled"))
    for uid, words, echo in (("v", "What time?", True), ("w", "Should I come", True), ("x", "What about Friday?", False)):
        await a.handle(dict(type="sage.utterance", utterance_id=uid, started_seq=7, ended_seq=8))
        await a.transcript(Transcript(uid, words))
        await settle()
        assert a.turns[uid].echo == echo and bool(a.turns[uid].text) != echo, uid
    assert len(of("sage.handover")) == 1  # "What about Friday?" went to the supervisor, which left it
    # Later the same words are the listener's own.
    await a.handle(dict(type="sage.utterance", utterance_id="y", started_seq=20, ended_seq=21))
    await a.transcript(Transcript("y", "What time?"))
    await settle()
    assert not a.turns["y"].echo and a.turns["y"].text == "What time?"
    await a.aclose()

    # Not for a request that is not about the owner's data, not when switched off, not while muted, not in a meeting.
    a, of, silenced, asked = await session(supervisor=False)
    await a.handle(unit("u", "r1", "Paris", 5))
    await a.transcript(Transcript("u", "What is the capital of France?"))
    await settle()
    assert not of("sage.cancel")
    await a.aclose()
    a, of, silenced, asked = await session(personal_interrupts=False)
    await a.handle(unit("u", "r1", "Your appointment", 5))
    await a.transcript(Transcript("u", ASK))
    await settle()
    assert not of("sage.cancel") and len(of("sage.handover")) == 1
    await a.aclose()
    a, of, silenced, asked = await session()
    await a.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))
    await a.handle(unit("u", "r1", "Your appointment", 5))
    await a.transcript(Transcript("u", ASK))
    await settle()
    assert not of("sage.cancel")
    await a.aclose()


async def with_server():
    # Against the server's own dialogue logic: the invention is cut at its first words, the agent is asked in the
    # second after next instead of after the reply, and its answer is the only complete thing said.
    from test_one_answer import Rig
    r = Rig(("leave",), personal_interrupts=True)
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", "Your appointment")
    await r.hear("utt_1", ASK)
    assert r.server.reply is None and len(r.link.of("sage.cancel")) == 1 and not r.requests  # stopped on the server
    await r.step()  # the model is reset in the second after a cancellation
    await r.step()
    assert [q.utterance_id for q in r.requests] == ["utt_1"] and r.receipts[-1] == "applied"
    await r.finish()
    assert r.spoken == [("utt_1", "inject", "completed", "Paris.")], r.spoken
    assert len(r.link.of("sage.cancel")) == 1 and len(r.link.of("sage.handover")) == 1 and not r.llm.checks
    assert len(r.link.of("sage.inject")) == 1 and not r.link.of("conversation.item.create") and not r.server.pending


def test_personal_silence():
    asyncio.run(scenarios())
    asyncio.run(with_server())


if __name__ == "__main__":
    test_personal_silence()
    print("PASS")
