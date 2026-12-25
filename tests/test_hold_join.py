"""In a call, a hand-over held at a mid-sentence pause joins the words that follow, once. Offline."""
import asyncio
from itertools import count
from uuid import UUID

from test_assist import Link, LLM, STT, settle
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
WORDS = "and or but because if when which um uh er hmm a an the my your to of for with about from by at is are"
COMPLETE = ["Turn it on.", "Where are you from?", "What is this for?", "Hold on.", "I think so.", "What time is it?",
            "Send it now!", "and then?", "Who should I send it to?", "Tell me what it is!", "What are you talking about? ",
            "the report.", "", "...", "Meet me at 5", "Understand", "Thanks, that's all", "What should I do"]
INCOMPLETE = ["Can you check my calendar for Friday and", "…Friday and", "Friday and…", "Check the, um", "Check the, um...  ",
              "Send the report to", "Remind me to call the", "Email the team because", "Tell me WHEN", "Find flights from.",
              "I was wondering if", "Book a table for four at", "What I want to know is", "Find out where they are,"]


def table():
    assert TRAILING == frozenset(WORDS.split())
    for text in COMPLETE:
        assert not unfinished(text), text
    for text in INCOMPLETE:
        assert unfinished(text), text
    for word in TRAILING:
        assert unfinished("Check it " + word) and unfinished(word.upper() + "...")
        assert not unfinished(f"Check it {word}?") and not unfinished(f"Check it {word}! ")


async def said(r, quiet=1):
    """One utterance and the pause that closed it."""
    await r.step(user_speaking=True, dt=0)
    for _ in range(quiet):
        await r.step()
    return r.server.utterance_id


def hands(source):
    link = getattr(source, "link", source)
    return [(c["utterance_id"], c["query"]) for c in link.of("sage.handover")]


def dropped(logs):
    return [(e["utterance_id"], e["reason"]) for e in logs if e["type"] == "assist.dropped" and e.get("decision") == "hold"]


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
    # A late revision of the held utterance changes nothing: its words belong to the new one.
    lines = list(r.a.lines)
    await r.hear(first, "Look up the weather in Lisbon")
    assert r.a.turns[first].text == HALF and list(r.a.lines) == lines and hands(r) == [(new, BOTH)]
    assert len([e for e in r.logs if e["type"] == "assist.transcript"]) == 3 and len(r.llm.contexts) == 2
    # A transcriber that delivers an utterance in parts appends to the continuation, not to the joined text.
    r.a.transcriber = STT("Thanks.")
    await r.a._listen(r.a.turns[new], None, None)
    assert r.a.turns[new].text == HALF + " tell me if it rains. Thanks."

    # Nobody continues: the request goes out as it was, as it does without the window, and is never held again.
    sent = []
    for window in (0, .05):
        r = Rig(continuation_s=window)
        first = await said(r)
        await r.hear(first, HALF)
        assert bool(r.link.sent) == (not window)
        await asyncio.sleep(.2)
        await r.flush()
        assert r.a.turns[first].held_once == bool(window) and not r.a.turns[first].hold_timer
        await r.finish()
        await asyncio.sleep(.2)
        r.answered(first)
        assert r.decisions() == (HOLD if window else HOLD[:1]) and not r.a.turns[first].hold and not dropped(r.logs)
        sent.append([{k: v for k, v in c.items() if k != "event_id"} for c in r.link.of("sage.handover")])
    assert sent[0] == sent[1] == [dict(type="sage.handover", utterance_id=first, query=HALF, unless_replied=True)]

    # A question or an exclamation is complete whatever its last word.
    for text in ("Can you tell me what the weather is?", "Look up the weather in Lisbon and!"):
        r = Rig(continuation_s=NEVER)
        first = await said(r)
        await r.hear(first, text)
        assert hands(r) == [(first, text)] and r.decisions() == HOLD[:1] and not r.a.turns[first].hold_timer
        await r.finish()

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

    # One join only: the decision on the joined words is acted on although they still stop mid-sentence,
    # and what follows is a request of its own.
    r = Rig(("delegate",) * 3, continuation_s=NEVER)
    parts = ["Look up the weather and", "tell me if", "it rains in Lisbon."]
    uids = []
    for i, part in enumerate(parts):
        uids.append(await said(r))
        await r.hear(uids[-1], part)
        assert len(r.link.of("sage.handover")) == max(0, i)
    assert hands(r) == [(uids[1], " ".join(parts[:2])), (uids[2], parts[2])]
    assert r.a.turns[uids[1]].held_once and not any(r.a.turns[uid].hold_timer for uid in uids)
    assert r.decisions() == HOLD + [JOINED] + [("delegate", "supervisor")] * 2
    await r.finish()

    # The feature is off at zero.
    r = Rig(continuation_s=0)
    first = await said(r)
    await r.hear(first, HALF)
    assert hands(r) == [(first, HALF)] and r.decisions() == [("delegate", "supervisor")]
    assert not r.a.turns[first].hold_timer
    await r.finish()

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
    await r.finish()


async def replies():
    # A reply that completed, before or during the hold, stands: the request is covered and nothing is handed over.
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

    # A promise made during the hold ends it: the retry goes out now with the held words, and only once.
    r = Rig(("delegate", "delegate", "delegate"), continuation_s=.2, promise_delay=0)
    first = await said(r)
    await r.hear(first, HALF)
    timer = r.a.turns[first].hold_timer
    done = await r.step("speak", "Let me check.", end_of_turn=True)
    rid, = [e["reply_id"] for e in done if e["type"] == "sage.reply.done"]
    hand, = r.link.of("sage.handover")
    assert (hand["utterance_id"], hand["query"], hand["unless_replied_after"]) == (first, HALF, rid)
    assert timer.cancelled() and not r.a.turns[first].hold and r.decisions() == HOLD + [("delegate", "promise")]
    await asyncio.sleep(.4)
    await r.finish()
    r.answered(first)
    assert len(r.link.of("sage.handover")) == 1 and not dropped(r.logs)

    # The speaker goes on over the reply to the half sentence: the joined request is the only one, and it is
    # conditional on a reply to the new utterance, not on the cut one.
    r = Rig(("delegate", "delegate"), continuation_s=NEVER, promise_delay=0)
    first = await said(r)
    await r.hear(first, HALF)
    await r.step("speak", "It is")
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


class Slow(LLM):
    def __init__(self, *args):
        super().__init__(*args)
        self.gate = asyncio.Event()

    async def complete(self, messages, **kwargs):
        await self.gate.wait()
        return await super().complete(messages, **kwargs)


def cut_reply(text, uid="u", rid="r"):
    return dict(type="sage.reply.done", utterance_id=uid, reply_id=rid, reason="interrupted", source=dict(kind="model"), text=text)


async def plain(decisions=("delegate", "delegate"), llm=None, **options):
    logs = []
    a = Assist(Link(), decider=llm or LLM(list(decisions)), voice_filter=False, log=logs.append, clock=lambda: 0, **options)

    async def say(uid, text=None, start=1, end=True):
        await a.handle(dict(type="sage.utterance", utterance_id=uid, started_seq=start))
        if end:
            await a.handle(dict(type="sage.utterance", utterance_id=uid, started_seq=start, ended_seq=start + 2))
        if text:
            await a.transcript(Transcript(uid, text))
            await settle()

    def decisions():
        return [(e["utterance_id"], e["decision"], e["reason"]) for e in logs if e["type"] == "assist.decision"]

    return a, say, decisions, logs


async def ends():
    # The end of the session, by either door, cancels the timer: nothing is sent afterwards.
    for end in (Assist.aclose, Assist.run):
        a, say, decisions, logs = await plain(continuation_s=.05)
        await say("u", HALF)
        timer = a.turns["u"].hold_timer
        assert a.turns["u"].hold and decisions() == [("u", "delegate", "supervisor"), ("u", "hold", "trailing_word")]
        await end(a)
        assert timer.cancelled() and not a.turns["u"].hold_timer, end.__name__
        await asyncio.sleep(.15)
        await settle()
        assert not a.link.sent and not dropped(logs), end.__name__

    # Whatever happens during the hold, the release decides: a request no longer wanted is dropped with a reason.
    async def mute(a):
        await a.mute(True)
        await a.handle(dict(type="session.updated", session=dict(sage=dict(mute=True))))

    async def quiet(a):
        await a.handle(dict(type="session.updated", session=dict(sage=dict(quiet=True))))

    async def voice_asked(a):
        await a.handle(dict(type="response.function_call_arguments.done", name="ask_agent", call_id="c",
                            arguments='{"request": "weather"}', sage=dict(utterance_id="u")))

    async def revised(a):
        a.decider.decisions[:] = ["leave"]
        await a.transcript(Transcript("u", "Look up the weather in Lisbon, um"))

    for change, reason in ((mute, "muted"), (quiet, "quiet"), (voice_asked, "superseded"), (revised, "superseded")):
        a, say, decisions, logs = await plain(continuation_s=.05)
        await say("u", HALF)
        timer = a.turns["u"].hold_timer
        await change(a)
        assert a.turns["u"].hold_timer is timer and not timer.cancelled(), reason
        await asyncio.sleep(.15)
        await settle()
        assert not a.link.of("sage.handover") and dropped(logs) == [("u", reason)] and not a.turns["u"].hold, change.__name__

    # The voice asked the agent itself during the hold: nothing is left to join or to send.
    a, say, decisions, logs = await plain(continuation_s=NEVER)
    await say("u", HALF)
    await voice_asked(a)
    await say("v", REST, start=6)
    assert hands(a) == [("v", REST)] and a.turns["v"].text == REST and not [d for d in decisions() if d[1] == "joined"]
    await a.aclose()

    # The next utterance began before the decision arrived: it still joins, unless its own words came first.
    for early in (False, True):
        llm = Slow(["delegate", "delegate"])
        a, say, decisions, logs = await plain(llm=llm, continuation_s=NEVER)
        await say("u", HALF)
        await say("v", REST if early else None, start=6)
        llm.gate.set()
        await settle()
        if early:
            assert hands(a) == [("u", HALF), ("v", REST)]
            assert not [d for d in decisions() if d[1] in ("hold", "joined")]
            continue
        assert not a.link.sent and a.turns["v"].joining is a.turns["u"]
        await a.transcript(Transcript("v", REST))
        await settle()
        assert hands(a) == [("v", BOTH)]
        assert [d[1] for d in decisions()] == ["delegate", "hold", "joined", "delegate"]

    # Two utterances began before the decision arrived: too late to join, so the request goes out as it is.
    llm = Slow(["delegate"])
    a, say, decisions, logs = await plain(llm=llm, continuation_s=NEVER)
    await say("u", HALF)
    await say("v", start=6)
    await say("w", start=11)
    llm.gate.set()
    await settle()
    assert hands(a) == [("u", HALF)] and decisions() == [("u", "delegate", "supervisor")] and not a.turns["w"].joining

    # A revision during the hold that still stops mid-sentence is what the release sends.
    a, say, decisions, logs = await plain(continuation_s=.05)
    await say("u", HALF)
    await a.transcript(Transcript("u", "Look up the weather in Lisbon, um"))
    await asyncio.sleep(.15)
    await settle()
    assert hands(a) == [("u", "Look up the weather in Lisbon, um")] and not dropped(logs)
    assert [d[1] for d in decisions()] == ["delegate", "hold", "delegate"]

    # After a join the half request can never go out, not even as the retry of a promise that was cut.
    a, say, decisions, logs = await plain(continuation_s=NEVER, promise_delay=0)
    await say("u", HALF)
    await say("v", REST, start=6)
    assert hands(a) == [("v", BOTH)] and a.turns["u"].asked
    await a.handle(cut_reply("Let me check"))
    await settle()
    assert hands(a) == [("v", BOTH)] and [d[1] for d in decisions()] == ["delegate", "hold", "joined", "delegate"]

    # A reply cut during the hold answers nothing: the release retries once, with the held words.
    a, say, decisions, logs = await plain(continuation_s=.05)
    await say("u", HALF)
    await a.handle(cut_reply("It is"))
    await settle()
    assert not a.link.sent
    await asyncio.sleep(.15)
    await settle()
    hand, = a.link.of("sage.handover")
    assert (hand["utterance_id"], hand["query"], hand["unless_replied_after"]) == ("u", HALF, "r")
    assert decisions()[2:] == [("u", "retry", "interrupted")]

    # The voice starts a promise at the pause and the user talks on over it. The cut promise does not
    # end the hold: the words that follow still join, and one request goes out for the whole sentence.
    a, say, decisions, logs = await plain(continuation_s=NEVER)
    await say("u", HALF)
    await a.handle(cut_reply("Let me check"))
    await settle()
    assert not a.link.of("sage.handover") and a.turns["u"].hold_timer
    await say("v", REST, start=6)
    assert hands(a) == [("v", BOTH)] and [d for d in decisions() if d[1] == "joined"]

    # If nobody continues, the cut promise is retried once with the held words when the window ends.
    a, say, decisions, logs = await plain(continuation_s=.05)
    await say("u", HALF)
    await a.handle(cut_reply("Let me check"))
    await settle()
    assert not a.link.of("sage.handover")
    await asyncio.sleep(.15)
    await settle()
    hand, = a.link.of("sage.handover")
    assert (hand["utterance_id"], hand["query"], hand["unless_replied_after"]) == ("u", HALF, "r")

async def kept():
    # A joined request was already judged to need the backend. If the supervisor's verdict on the
    # whole sentence is not a hand-over, the joined words are handed over anyway: never silence.
    for verdict in ("leave", "answer"):
        a, say, decisions, logs = await plain(decisions=("delegate", verdict), continuation_s=NEVER)
        await say("u", HALF)
        await say("v", REST, start=6)
        hand, = a.link.of("sage.handover")
        assert (hand["utterance_id"], hand["query"]) == ("v", BOTH)
        assert ("v", "delegate", "joined") in decisions()
    # A request that was never held follows the supervisor as before.
    a, say, decisions, logs = await plain(decisions=("leave",), continuation_s=NEVER)
    await say("u", BOTH)
    assert not a.link.of("sage.handover")


NAME = "Robin"
ASKED = f"Hey {NAME}, look up the weather in Lisbon and"
OWN = f"{NAME}, can you check my calendar for Friday and"


async def outside(window, speak, audit, held, first, rest, decisions):
    """One paused request outside the hold's scope: every command and every log entry."""
    logs, ids = [], count()
    options = dict(audit=audit, auditor=Script(*[tool(d) if d else "leave" for d in decisions])) if audit != "separate" else {}
    a = Assist(Link(), decider=LLM(["delegate" if d else "leave" for d in decisions]), names=[NAME] if speak != "always" else None,
               voice_filter=False, log=logs.append, clock=lambda: 0, uuid_factory=lambda: UUID(int=next(ids)), promise_delay=0,
               continuation_s=window, **options)
    a.observe_grant_delay(0)
    await a.handle(dict(type="session.updated", session=dict(sage=dict(speak=speak))))
    for uid, text, start in (("u", first, 1), ("v", rest, 6)):
        await a.handle(dict(type="sage.utterance", utterance_id=uid, started_seq=start))
        await a.handle(dict(type="sage.utterance", utterance_id=uid, started_seq=start, ended_seq=start + 2))
        if held:
            await a.handle(dict(type="sage.reply_held", held_id="h" + uid, utterance_id=uid))
        await a.transcript(Transcript(uid, text))
        await asyncio.sleep(.02 if uid == "u" else 0)  # The window passes after the first; a join could follow the second.
        await settle()
    await asyncio.sleep(.02)
    await settle()
    assert not any(turn.hold or turn.hold_timer or turn.held_once or turn.prefix for turn in a.turns.values())
    return a.link.sent, logs


async def unchanged():
    # Meetings, and the merged and shadow audits anywhere, never hold: the window changes no command and no log.
    count = 0
    for speak in ("never", "when_addressed", "always"):
        for audit in ("separate", "merged", "shadow"):
            if (speak, audit) == ("always", "separate"):
                continue
            for held in (False, True):
                for first in (ASKED, OWN, HALF):
                    for decisions in ((HALF, REST), (HALF, None), (None, REST)):
                        off, on = [await outside(window, speak, audit, held, first, REST, decisions) for window in (0, .005)]
                        assert off == on, (speak, audit, held, first, decisions)
                        count += bool(off[0])
    assert count > 60

    # The voice offered no reply to a request by name that stops on "and": the plain grant, then the hand-over.
    sent, logs = await outside(.05, "never", "separate", False, ASKED, REST, (HALF, None))
    assert [(c["type"], c.get("utterance_id"), c.get("query")) for c in sent] == [
        ("response.create", None, None), ("sage.handover", "u", ASKED)]
    assert sent[0]["sage"] == {} and sent[1]["unless_replied"]
    assert [(e["utterance_id"], e["decision"], e["reason"]) for e in logs if e["type"] == "assist.decision"] == [
        ("u", "delegate", "supervisor"), ("u", "held", "awaiting_grant"), ("u", "grant", "addressed"),
        ("v", "leave", "supervisor")]

    # A request about the owner's own data is handed over at the grant, at once and logged once.
    sent, logs = await outside(.05, "never", "separate", True, OWN, REST, (None, None))
    assert [(c["type"], c.get("utterance_id"), c.get("query")) for c in sent] == [
        ("sage.handover", "u", OWN), ("response.create", None, None)]
    assert [(e["decision"], e["reason"]) for e in logs if e["type"] == "assist.decision"][:2] == [
        ("grant", "addressed"), ("delegate", "personal-request")]
    assert len([e for e in logs if e.get("reason") == "personal-request"]) == 1


def test_hold_join():
    table()
    for scenario in (calls, replies, ends, kept, unchanged):
        asyncio.run(scenario())


if __name__ == "__main__":
    test_hold_join()
    print("PASS")
