"""A hand-over held at a mid-sentence pause joins the words that follow. Offline, with the server Dialogue."""
import asyncio

from test_assist import Link, LLM, settle
from test_assist_v2 import reply
from test_audit import Script, tool
from test_one_answer import Rig
import sage_assist.assist as module
from sage_assist import Assist, Transcript
from sage_assist.wake import TRAILING, unfinished

HALF = "Look up the weather in Lisbon and"
REST = "tell me if it rains on Friday."
BOTH = HALF + " " + REST
NEVER = 30  # A window that no test outlasts.
HOLD = [("delegate", "supervisor"), ("hold", "trailing_word")]
JOINED = ("joined", "trailing_word")


def table():
    for text, expected in [
            ("Can you check my calendar for Friday and", True), ("…Friday and", True), ("Friday and…", True),
            ("and then?", True), ("Check the, um", True), ("Check the, um...  ", True), ("What should I DO", True),
            ("What time is it?", False), ("the report.", False), ("", False), ("...", False), ("Send it now!", False),
            ("Meet me at 5", False), ("Understand", False), ("Thanks, that's all", False)]:
        assert unfinished(text) is expected, text
    assert len(TRAILING) == 44 and all(word.isalpha() and word.islower() for word in TRAILING)


async def said(r, quiet=1):
    """One utterance and the pause that closed it."""
    await r.step(user_speaking=True, dt=0)
    for _ in range(quiet):
        await r.step()
    return r.server.utterance_id


def hands(r):
    return [(c["utterance_id"], c["query"]) for c in r.link.of("sage.handover")]


async def calls():
    # The next utterance begins inside the window: one request, with the joined words, for the new utterance.
    r = Rig(("delegate", "delegate"), continuation_s=NEVER)
    first = await said(r)
    await r.hear(first, HALF)
    assert not r.link.sent and r.decisions() == HOLD and r.a.turns[first].hold
    new = await said(r)
    assert new != first and not r.link.sent
    await r.hear(new, REST)
    assert hands(r) == [(new, BOTH)] and r.link.of("sage.handover")[0]["unless_replied"]
    await r.finish()
    r.answered(new)
    assert r.decisions() == HOLD + [JOINED, ("delegate", "supervisor")]
    joined, = [e for e in r.logs if e.get("decision") == "joined"]
    assert joined == dict(type="assist.decision", utterance_id=new, decision="joined", reason="trailing_word",
                          query=BOTH, held_utterance_id=first)
    assert [c["latest"] for c in r.llm.contexts] == [HALF, BOTH]
    assert not any(HALF in line and BOTH not in line for line in r.llm.contexts[1]["conversation"])
    assert [e["text"] for e in r.logs if e["type"] == "assist.transcript"] == [HALF, REST]
    assert r.a.turns[new].text == BOTH and not r.a.turns[first].hold and not r.a.turns[first].hold_timer
    # A revision of the continuation keeps the held words and is not asked about again once handed over.
    await r.hear(new, REST)
    await r.hear(new, "tell me if it rains.")
    assert r.a.turns[new].text == HALF + " tell me if it rains." and len(r.llm.contexts) == 2

    # Nobody continues: the request goes out as it was.
    r = Rig(continuation_s=.05)
    first = await said(r)
    await r.hear(first, HALF)
    assert not r.link.sent
    await asyncio.sleep(.2)
    await r.flush()
    assert hands(r) == [(first, HALF)] and "ttl_ms" not in r.link.of("sage.handover")[0]
    await r.finish()
    r.answered(first)
    assert r.decisions() == HOLD and not r.a.turns[first].hold

    # A revision that still stops mid-sentence keeps the same timer. A finished one is sent at once.
    r = Rig(("delegate", "delegate", "delegate"), continuation_s=NEVER)
    first = await said(r)
    await r.hear(first, HALF)
    timer = r.a.turns[first].hold_timer
    await r.hear(first, "Look up the weather in Lisbon, um")
    assert not r.link.sent and r.a.turns[first].hold_timer is timer
    await r.hear(first, "Look up the weather in Lisbon.")
    assert hands(r) == [(first, "Look up the weather in Lisbon.")] and not r.a.turns[first].hold and timer.cancelled()
    await r.finish()
    r.answered(first)
    assert r.decisions() == HOLD + [("delegate", "supervisor")] * 2

    # Two joins in a row, then act, although the words still stop mid-sentence.
    r = Rig(("delegate",) * 3, continuation_s=NEVER)
    parts = ["Look up the weather and", "tell me if", "it rains in Lisbon or"]
    for i, part in enumerate(parts):
        uid = await said(r)
        await r.hear(uid, part)
        assert bool(r.link.sent) == (i == 2)
    assert hands(r) == [(uid, " ".join(parts))] and r.a.turns[uid].holds_left == 0
    await r.finish()
    r.answered(uid)
    assert r.decisions() == (HOLD + [JOINED]) * 2 + [("delegate", "supervisor")]

    # The feature is off at zero.
    r = Rig(continuation_s=0)
    first = await said(r)
    await r.hear(first, HALF)
    assert hands(r) == [(first, HALF)] and r.decisions() == [("delegate", "supervisor")]
    assert not r.a.turns[first].hold_timer

    # The next utterance never gets a transcript: released after the bound, with the short lifetime of a late request.
    r = Rig(continuation_s=NEVER)
    first = await said(r)
    await r.hear(first, HALF)
    module.JOIN_WAIT, saved = .05, module.JOIN_WAIT
    try:
        new = await said(r)
    finally:
        module.JOIN_WAIT = saved
    assert not r.link.sent and r.a.turns[new].joining
    await asyncio.sleep(.2)
    await settle()
    hand, = r.link.of("sage.handover")
    assert (hand["utterance_id"], hand["query"], hand["ttl_ms"]) == (first, HALF, 2000)
    await r.a.transcript(Transcript(new, REST))
    assert r.a.turns[new].text == REST and not [e for e in r.logs if e.get("decision") == "joined"]


async def replies():
    # A reply that completed, before or during the hold, covers the request when the hold ends.
    for before in (True, False):
        r = Rig(continuation_s=.05)
        first = await said(r, quiet=0)
        if not before:
            await r.step()
            await r.hear(first, HALF)
        done = await r.step("speak", "It is sunny.", end_of_turn=True)
        rid, = [e["reply_id"] for e in done if e["type"] == "sage.reply.done"]
        if before:
            await r.step()
            await r.hear(first, HALF)
        assert r.decisions() == HOLD
        await asyncio.sleep(.2)
        await r.finish()
        assert not r.link.sent and not r.requests
        assert r.decisions() == HOLD + [("covered", "model_replied")]
        assert [e["reply_id"] for e in r.logs if e.get("decision") == "covered"] == [rid]
        r.quiet()

    # A promise made during the hold is settled by the release, once.
    r = Rig(("delegate", "delegate"), continuation_s=.1, promise_delay=0)
    first = await said(r)
    await r.hear(first, HALF)
    done = await r.step("speak", "Let me check.", end_of_turn=True)
    rid, = [e["reply_id"] for e in done if e["type"] == "sage.reply.done"]
    assert not r.link.sent
    await asyncio.sleep(.25)
    await r.flush()
    hand, = r.link.of("sage.handover")
    assert (hand["query"], hand["unless_replied_after"]) == (HALF, rid)
    await r.finish()
    r.answered(first)
    assert r.decisions()[-1] == ("retry", "promise")

    # The speaker goes on over the reply to the half sentence: the joined request is the only one, and it is
    # conditional on a reply to the new utterance, not on the cut one.
    r = Rig(("delegate", "delegate"), continuation_s=NEVER, promise_delay=0)
    first = await said(r)
    await r.hear(first, HALF)
    await r.step("speak", "Let me")
    cut = await r.step("barge", user_speaking=True)
    assert [e["reason"] for e in cut if e["type"] == "sage.reply.done"] == ["interrupted"]
    new = r.server.utterance_id
    await r.step()
    assert new != first and not r.link.sent
    await r.hear(new, REST)
    hand, = r.link.of("sage.handover")
    assert (hand["utterance_id"], hand["query"], hand.get("unless_replied")) == (new, BOTH, True)
    await r.finish()
    r.answered(new)
    assert not [d for d in r.decisions() if d[0] == "retry"]

    # Merged audit: the tool decision is held and the joined words are audited once.
    r = Rig(audit="merged", auditor=Script(tool(HALF), tool(BOTH)), promise_delay=0, continuation_s=NEVER)
    first = await said(r)
    await r.hear(first, HALF)
    assert not r.link.sent and r.decisions() == [("tool", "audit"), ("hold", "trailing_word")]
    new = await said(r)
    await r.hear(new, REST)
    assert hands(r) == [(new, BOTH)] and r.a.auditor.snapshots[1]["latest"] == BOTH
    await r.finish()
    r.answered(new)
    assert r.decisions() == [("tool", "audit"), ("hold", "trailing_word"), JOINED, ("tool", "audit")]


class Slow(LLM):
    def __init__(self, *args):
        super().__init__(*args)
        self.gate = asyncio.Event()

    async def complete(self, messages, **kwargs):
        await self.gate.wait()
        return await super().complete(messages, **kwargs)


async def plain(decisions=("delegate", "delegate"), llm=None, **options):
    logs = []
    a = Assist(Link(), decider=llm or LLM(list(decisions)), voice_filter=False, log=logs.append, **options)

    async def say(uid, text=None, start=1, end=True):
        await a.handle(dict(type="sage.utterance", utterance_id=uid, started_seq=start))
        if end:
            await a.handle(dict(type="sage.utterance", utterance_id=uid, started_seq=start, ended_seq=start + 2))
        if text:
            await a.transcript(Transcript(uid, text))
            await settle()

    def decisions():
        return [(e["utterance_id"], e["decision"], e["reason"]) for e in logs if e["type"] == "assist.decision"]

    return a, say, decisions


async def cleared():
    # Mute, quiet, a mode change and the end of the session each drop a held request for good.
    async def mute(a):
        await a.mute(True)

    async def muted(a):
        await a.handle(dict(type="session.updated", session=dict(sage=dict(mute=True))))

    async def quiet(a):
        await a.handle(dict(type="session.updated", session=dict(sage=dict(quiet=True))))

    async def mode(a):
        await a.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))

    async def ended(a):
        await a.run()

    for clear in (mute, muted, quiet, mode, ended):
        a, say, decisions = await plain(continuation_s=.05)
        await say("u", HALF)
        turn = a.turns["u"]
        timer = turn.hold_timer
        assert turn.hold and decisions() == [("u", "delegate", "supervisor"), ("u", "hold", "trailing_word")]
        await clear(a)
        assert not turn.hold and not turn.hold_timer and timer.cancelled(), clear.__name__
        await say("v", REST, start=6)
        await asyncio.sleep(.15)
        await settle()
        assert a.turns["v"].text == REST and not any(HALF in c["query"] for c in a.link.of("sage.handover")), clear.__name__
        assert not [d for d in decisions() if d[1] == "joined"]

    # The next utterance began before the decision arrived: it still joins, unless its own words came first.
    for early in (False, True):
        llm = Slow(["delegate", "delegate"])
        a, say, decisions = await plain(llm=llm, continuation_s=NEVER)
        await say("u", HALF)
        await say("v", REST if early else None, start=6)
        llm.gate.set()
        await settle()
        if early:
            assert [(c["utterance_id"], c["query"]) for c in a.link.of("sage.handover")] == [("u", HALF), ("v", REST)]
            assert not [d for d in decisions() if d[1] in ("hold", "joined")]
            continue
        assert not a.link.sent and a.turns["v"].joining is a.turns["u"]
        await a.transcript(Transcript("v", REST))
        await settle()
        assert [(c["utterance_id"], c["query"]) for c in a.link.of("sage.handover")] == [("v", BOTH)]
        assert [d[1] for d in decisions()] == ["delegate", "hold", "joined", "delegate"]

    # The voice asked the agent itself during the hold: nothing is left to join or to send.
    a, say, decisions = await plain(continuation_s=.05)
    await say("u", HALF)
    await a.handle(dict(type="response.function_call_arguments.done", name="ask_agent", call_id="c",
                        arguments='{"request": "weather"}', sage=dict(utterance_id="u")))
    await say("v", REST, start=6)
    await asyncio.sleep(.15)
    await settle()
    assert [(c["utterance_id"], c["query"]) for c in a.link.of("sage.handover")] == [("v", REST)]
    assert a.turns["v"].text == REST


async def meetings():
    name = "Robin"

    async def meeting(decisions, **options):
        a, say, logged = await plain(decisions, names=[name], **options)
        a.observe_grant_delay(0)
        await a.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))

        async def offer(uid, text, start):
            await say(uid, start=start)
            await a.handle(dict(type="sage.reply_held", held_id="h" + uid, utterance_id=uid))
            await a.transcript(Transcript(uid, text))
            await settle()

        def sent():
            return [(c["type"], c.get("utterance_id") or c["sage"]["held_id"], c.get("query")) for c in a.link.sent]

        return a, offer, sent, logged

    # The voice is granted at once (it may start to answer). Only the hand-over waits, and it joins.
    half = f"Hey {name}, look up the weather in Lisbon and"
    a, offer, sent, logged = await meeting(("delegate", "delegate"), continuation_s=NEVER)
    await offer("u", half, 1)
    assert sent() == [("response.create", "hu", None)]
    assert logged() == [("u", "grant", "addressed"), ("u", "delegate", "supervisor"), ("u", "hold", "trailing_word")]
    await offer("v", REST, 6)
    assert sent()[1:] == [("response.create", "hv", None), ("sage.handover", "v", half + " " + REST)]
    assert [d[1] for d in logged()][3:] == ["joined", "grant", "delegate"]

    # Released by the timer, the request no longer waits for a grant it already had.
    a, offer, sent, logged = await meeting(("delegate",), continuation_s=.05)
    await offer("u", half, 1)
    await asyncio.sleep(.2)
    await settle()
    assert sent() == [("response.create", "hu", None), ("sage.handover", "u", half)]

    # A request about the owner's own data is handed over at the grant, before any supervisor: held alike.
    half = f"{name}, can you check my calendar for Friday and"
    rest = "tell me if the afternoon is free."
    for join in (True, False):
        a, offer, sent, logged = await meeting(("leave", "leave"), continuation_s=NEVER if join else .05)
        await offer("u", half, 1)
        assert sent() == [("response.create", "hu", None)]
        assert logged() == [("u", "grant", "addressed"), ("u", "delegate", "personal-request"),
                            ("u", "hold", "trailing_word"), ("u", "leave", "supervisor")]
        if join:
            await offer("v", rest, 6)
            assert sent()[1:] == [("sage.handover", "v", half + " " + rest), ("response.create", "hv", None)]
        else:
            await asyncio.sleep(.2)
            await settle()
            assert sent()[1:] == [("sage.handover", "u", half)]
        assert len(a.link.of("sage.handover")) == 1

    # A completed reply to the half sentence (it was granted) is treated as it is without the hold: checked.
    a, offer, sent, logged = await meeting(("delegate",), continuation_s=.05)
    await offer("u", f"Hey {name}, look up the weather in Lisbon and", 1)
    await a.handle(reply("It is sunny in Lisbon."))
    await asyncio.sleep(.2)
    await settle()
    assert not a.link.of("sage.handover") and ("u", "hold", "trailing_word") in logged()


def test_hold_join():
    table()
    for scenario in (calls, replies, cleared, meetings):
        asyncio.run(scenario())


if __name__ == "__main__":
    test_hold_join()
    print("PASS")
