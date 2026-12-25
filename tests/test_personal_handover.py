"""In a call, a request about the user's own data always reaches the agent, once, whatever the voice says."""
import asyncio
import random
import subprocess
from collections import Counter

from test_assist import Link, LLM, ROOT, QUESTION, settle
from test_assist_v2 import ASK
from test_one_answer import Rig
import replay_one_answer as replay
from sage_assist import Assist, Profile, Transcript

DENTIST = "What time is my dentist appointment on Thursday?"
INVENTED = "Your appointment is at 10:30 a.m."
BASE = "6d0f5c2"  # the last commit before this rule


class Slow(LLM):
    """A supervisor whose verdict arrives when the test releases it."""

    def __init__(self, decisions=()):
        super().__init__(decisions)
        self.gate = asyncio.Event()

    async def complete(self, messages, **kwargs):
        await self.gate.wait()
        return await super().complete(messages, **kwargs)


def rig(*decisions, **options):
    r = Rig(decisions, **options)
    r.llm = r.a.decider = Slow(decisions)
    return r


def once(r, uid="utt_1", query=DENTIST):
    """One unconditional command, one decision that names the reason, one spoken agent answer."""
    hand, = r.link.of("sage.handover")
    assert set(hand) == {"type", "event_id", "utterance_id", "query"}, hand
    assert (hand["utterance_id"], hand["query"]) == (uid, query)
    assert [d for d in r.decisions() if d[0] != "leave"] == [("delegate", "personal-request")], r.decisions()
    assert r.receipts == ["applied"] and [q.query for q in r.requests] == [query]
    r.answered(uid)


async def verdict(r, seconds=1.5):
    r.now += seconds
    r.llm.gate.set()
    await r.flush()


async def answered_first():
    # The measured defect: the voice finishes an invented answer before the supervisor decides.
    # The command leaves on the transcript, and the supervisor is not asked about this utterance.
    r = rig("delegate")
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", INVENTED[:16])
    await r.hear("utt_1", DENTIST)
    assert len(r.link.of("sage.handover")) == 1 and not r.spoken and not r.requests
    await r.step("speak", INVENTED[16:], end_of_turn=True)
    await verdict(r)
    await r.finish()
    once(r)
    assert r.spoken == [("utt_1", "model", "completed", INVENTED), ("utt_1", "result", "completed", "Paris.")]
    assert not r.llm.contexts

    # The answer can also be complete before the transcript exists.
    r = rig("delegate")
    await r.step(user_speaking=True, dt=0)
    await r.step("speak", INVENTED, end_of_turn=True)
    await r.step()
    await r.hear("utt_1", DENTIST)
    await verdict(r)
    await r.finish()
    once(r)
    assert [s[1] for s in r.spoken] == ["model", "result"]

    # A verdict already on its way, for the first words of the same utterance, changes nothing.
    for decision in ("delegate", "leave", "answer"):
        for before in (True, False):
            r = rig(decision)
            await r.step(user_speaking=True, dt=0)
            await r.step("speak", INVENTED[:16])
            await r.hear("utt_1", "What time is it there")
            assert not r.link.sent
            if before:
                await r.step("speak", INVENTED[16:], end_of_turn=True)
            await r.hear("utt_1", DENTIST)
            if not before:
                await r.step("speak", INVENTED[16:], end_of_turn=True)
            await verdict(r)
            assert r.llm.contexts and len(r.link.of("sage.handover")) == 1
            # A later revision, still about the user's data, does not ask again.
            await r.hear("utt_1", DENTIST + " Please check my calendar.")
            await r.finish()
            once(r)
            assert [s[1] for s in r.spoken] == ["model", "result"]
            assert not [d for d in r.decisions() if d[0] in ("covered", "retry")]


async def other_replies():
    # The voice stays silent.
    r = rig()
    await r.step(user_speaking=True, dt=0)
    await r.step()
    await r.hear("utt_1", DENTIST)
    await r.step()
    await r.finish()
    once(r)
    assert r.spoken == [("utt_1", "result", "completed", "Paris.")]

    # The reply is cut by the next utterance, before or after the transcript.
    for early in (True, False):
        r = rig()
        await r.step(user_speaking=True, dt=0)
        await r.step("speak", "Your appointment", dt=0)
        if early:
            await r.hear("utt_1", DENTIST)
        await r.step("speak", " is")
        cut = await r.step("barge", user_speaking=True, dt=.05)
        assert any(e.get("cause") == "barge_in" for e in cut)
        new = r.server.utterance_id
        if not early:
            await r.hear("utt_1", DENTIST)
        await r.step()
        await r.hear(new, "Okay, thanks.")
        await verdict(r)
        await r.finish()
        once(r)
        assert "ttl_ms" not in r.link.of("sage.handover")[0]
        assert r.spoken[0][:3] == ("utt_1", "model", "interrupted")

    # A promise, before or after the transcript, is not retried on top of the command.
    for early in (True, False):
        r = rig(promise_delay=.02)
        await r.step(user_speaking=True, dt=0)
        await r.step("speak", "Let me")
        if early:
            await r.hear("utt_1", DENTIST)
        await r.step("speak", " check.", end_of_turn=True)
        if not early:
            await r.hear("utt_1", DENTIST)
        await asyncio.sleep(.06)
        await verdict(r)
        await r.finish()
        once(r)
        assert r.spoken[0] == ("utt_1", "model", "completed", "Let me check.")


async def unchanged():
    # Any other question keeps the one-answer rule: the completed reply covers the delegation.
    for question, options in ((QUESTION, {}), (DENTIST, dict(personal_handover=False))):
        r = Rig(**options)
        await r.step(user_speaking=True, dt=0)
        done = await r.step("speak", "It is Lyon.", end_of_turn=True)
        rid, = [e["reply_id"] for e in done if e["type"] == "sage.reply.done"]
        await r.step()
        await r.hear("utt_1", question)
        await r.finish()
        assert not r.link.sent and not r.requests
        assert r.decisions() == [("delegate", "supervisor"), ("covered", "model_replied")]
        assert [e["reply_id"] for e in r.logs if e.get("decision") == "covered"] == [rid]
        r.quiet()

    async def heard(words, speak="always", **options):
        link, llm = Link(), LLM()
        a = Assist(link, decider=llm, voice_filter=False, **options)
        if speak != "always":
            await a.observe_settings(dict(speak=speak))
        await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))
        await a.transcript(Transcript("u", words))
        await settle()
        return link.of("sage.handover"), llm

    # Explicit checks keep the earlier path, and a meeting waits for its grant as before.
    for options in (dict(checks=True), dict(speak="never"), dict(speak="when_addressed")):
        hands, llm = await heard(DENTIST, **options)
        assert not hands and len(llm.contexts) == 1
    # The same local test as in meetings, including topics the profile names.
    expenses = "What were my expenses in March?"
    hands, llm = await heard(expenses)
    assert not hands and len(llm.contexts) == 1
    hands, llm = await heard(expenses, profile=Profile(agent={"name": "assistant"}, abilities="Can read the user's expenses."))
    assert [h["query"] for h in hands] == [expenses] and not llm.contexts
    # While quiet the supervisor decides, as it may have to end the quiet first.
    link, llm = Link(), LLM(["delegate"])
    a = Assist(link, decider=llm, voice_filter=False)
    a.quiet = True
    await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1))
    await a.transcript(Transcript("u", ASK))
    await settle()
    assert [c["type"] for c in link.sent] == ["sage.quiet", "sage.handover"] and link.sent[1]["unless_replied"]


async def same_as_base():
    """Meetings, explicit checks and the option turned off send and log exactly what the base revision does."""
    if subprocess.run(["git", "rev-parse", "-q", "--verify", BASE + "^{commit}"], cwd=ROOT,
                      capture_output=True).returncode:
        print("SKIP comparison: no", BASE)
        return
    base, rng = replay.baseline(BASE), random.Random(731)
    cases = [replay.generate(rng) for _ in range(256)]
    on, off = dict(checks=True), dict(personal_handover=False)
    for modes, options in [(("never",), {}), (("when_addressed",), {}), (("never", "when_addressed"), {}),
                           (("always",), on), (("always", "never"), on), (("always", "when_addressed"), on),
                           (("always",), off), (("always", "never"), off)]:
        for i, case in enumerate(cases):
            order = modes if i % 2 else modes[::-1]
            before = await replay.replay(base, order, options, case, Counter())
            after = await replay.replay(Assist, order, options, case, Counter())
            assert before == after, (modes, options, i, case)
    # The option is what differs in a call, and only for requests about the user's data.
    changed = Counter()
    for case in cases:
        before = await replay.replay(base, ("always",), {}, case, Counter())
        after = await replay.replay(Assist, ("always",), {}, case, Counter())
        if before != after:
            assert ASK in (case.question, case.follow) and any(map(replay.unconditional, after[0])), case
            changed.update(replay.personal(after))
    assert changed["personal_handover"]


def test_personal_handover():
    asyncio.run(answered_first())
    asyncio.run(other_replies())
    asyncio.run(unchanged())
    asyncio.run(same_as_base())


if __name__ == "__main__":
    test_personal_handover()
    print("PASS")
