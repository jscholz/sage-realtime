"""In a call, words that change or withdraw a request the agent is still answering steer or cancel it. Offline."""
import asyncio
import json

from test_assist import Link, settle
from sage_assist import Assist, Completion, Transcript
from sage_assist import supervisor
from sage_assist.supervisor import SCHEMA, SUPERVISOR, STEER, consult_context

ASK = "Find flights from Berlin to Lisbon on Thursday."
CHANGE = "Actually, make it Friday."
STEERED = "Find flights from Berlin to Lisbon on Friday."
OTHER = "Find a hotel in Lisbon."
OPEN = []  # Sessions whose agent never answers stay referenced until their loop ends and cancels them.


class Judge:
    """A scripted supervisor that keeps every request as it was sent."""

    def __init__(self, *script):
        self.script, self.requests, self.before = list(script), [], None

    async def complete(self, messages, *, schema=None, options=None, timeout_s=None):
        self.requests.append((messages, schema))
        kind, query = self.script.pop(0) if self.script else ("leave", "")
        if self.before and not self.script:  # Something happens while the last decision is being made.
            await self.before()
        return Completion(json.dumps(dict(decision=kind, query=query or json.loads(messages[-1]["content"])["latest"],
                                          form="short")))

    def notes(self):
        return [json.loads(messages[-1]["content"]) for messages, _ in self.requests]


class Call:
    """One session: utterances, the calls made for them, and an agent that answers when told to."""

    def __init__(self, *script, steer=None, cancel=None, hooks=("steer", "cancel"), speak=None, **options):
        self.link, self.llm, self.logs = Link(), Judge(*script), []
        OPEN.append(self)
        self.requests, self.results, self.steered, self.cancelled, self.accept, self.n = [], {}, [], [], steer, 0
        if speak:
            self.link.settings = dict(speak=speak)
        given = dict(on_steer=steer if callable(steer) else self.on_steer, on_cancel=cancel or self.on_cancel)
        self.a = Assist(self.link, decider=self.llm, agent=self.agent, voice_filter=False, continuation_s=0,
                        log=self.logs.append, **{"on_" + name: given["on_" + name] for name in hooks}, **options)

    async def agent(self, request):
        self.requests.append(request)
        self.results[request.call_id] = asyncio.get_running_loop().create_future()
        return await self.results[request.call_id]

    def on_steer(self, request, text):
        self.steered.append((request, text))
        return self.accept

    async def on_cancel(self, request):  # A hook may be a coroutine function too.
        self.cancelled.append(request)

    async def say(self, text):
        self.n += 1
        uid = f"u{self.n}"
        await self.a.handle(dict(type="sage.utterance", utterance_id=uid, started_seq=self.n * 10))
        await self.a.transcript(Transcript(uid, text))
        await settle()
        return uid

    async def call(self, uid, query=None):
        """The server turns the hand-over for uid into a call (or the voice asks by itself, with a query)."""
        cid = "call_" + uid
        sage = dict(utterance_id=uid) if query else dict(utterance_id=uid, origin="handover")
        query = query or [c for c in self.link.of("sage.handover") if c["utterance_id"] == uid][-1]["query"]
        await self.a.handle(dict(type="response.function_call_arguments.done", name="ask_agent", call_id=cid,
                                 arguments=json.dumps(dict(request=query)), sage=sage))
        await settle()
        return cid

    async def asked(self, text=ASK):
        """A first request that the agent is now answering."""
        uid = await self.say(text)
        return await self.call(uid)

    async def answer(self, cid, result="Three flights."):
        if isinstance(result, Exception):
            self.results[cid].set_exception(result)
        else:
            self.results[cid].set_result(result)
        await settle()

    def decisions(self):
        return [(e["utterance_id"], e["decision"], e["reason"]) for e in self.logs if e["type"] == "assist.decision"]

    def hands(self):
        return [(c["utterance_id"], c["query"]) for c in self.link.of("sage.handover")]

    def outputs(self):
        return [(c["item"]["call_id"], json.loads(c["item"]["output"])) for c in self.link.of("conversation.item.create")]

    def cancels(self):
        return [c["target"] for c in self.link.of("sage.cancel")]

    def of(self, kind):
        return [e for e in self.logs if e["type"] == kind]


def offered(system):
    return [kind for kind in ("steer", "cancel") if f"\n- {kind}:" in system]


async def unchanged():
    # Without hooks a running request changes nothing: prompt, note and schema are the library's as they were.
    sent = []
    for hooks, running in (((), True), ((), False), (("steer", "cancel"), True)):
        c = Call(("delegate", ""), ("delegate", ""), hooks=hooks)
        cid = await c.asked()
        assert list(c.a.running) == [cid] and c.a.running[cid][0] is c.requests[0]
        if not running:
            c.a.running.clear()
        await c.say(CHANGE)
        sent.append(c.llm.requests[1])
        assert c.hands() == [("u1", ASK), ("u2", CHANGE)] and not c.steered and not c.cancelled
    (plain, schema), (idle, idle_schema), (hooked, hooked_schema) = sent
    lines = ["You: " + ASK, f"[asked backend: {ASK}]"]
    note = json.dumps(consult_context(CHANGE, lines), ensure_ascii=False, separators=(",", ":"))
    assert plain == idle == [dict(role="system", content=SUPERVISOR), dict(role="user", content=note)]
    assert schema is SCHEMA and idle_schema is SCHEMA and schema["properties"]["decision"]["enum"] == supervisor.DECISIONS
    assert "running" not in note and "steer" not in SUPERVISOR
    # With hooks the same moment adds the running query to the note and the passage to the prompt, nothing else.
    assert hooked[0]["content"] == SUPERVISOR + STEER and offered(hooked[0]["content"]) == ["steer", "cancel"]
    assert json.loads(hooked[1]["content"]) == dict(json.loads(note), running=ASK)
    assert hooked_schema["properties"]["decision"]["enum"] == supervisor.DECISIONS + ["steer", "cancel"]
    # Hooks without a running request, and the first utterance of any session, are asked as ever.
    c = Call(("leave", ""), ("leave", ""))
    await c.say(ASK)
    await c.say(CHANGE)
    assert all(schema is SCHEMA and m[0]["content"] == SUPERVISOR and "running" not in m[1]["content"]
               for m, schema in c.llm.requests) and len(c.llm.requests) == 2


async def steered():
    # The agent takes the change: no second hand-over, and the one answer comes through the running call.
    c = Call(("delegate", ""), ("steer", STEERED), steer=True)
    cid = await c.asked()
    new = await c.say(CHANGE)
    assert c.steered == [(c.requests[0], STEERED)] and c.steered[0][0] is c.requests[0] and not c.cancelled
    assert c.hands() == [("u1", ASK)] and not c.cancels() and not c.outputs() and list(c.a.running) == [cid]
    entry, = [e for e in c.logs if e.get("decision") == "steer"]
    assert entry == dict(type="assist.decision", utterance_id=new, decision="steer", query=STEERED, reason="supervisor",
                         call_id=cid, text=STEERED)
    # Other words ask nothing of the agent again. A revision of the steering words is judged anew.
    await c.say("Thanks.")
    c.n = 1
    await c.say(CHANGE + " Please.")
    assert len(c.llm.requests) == 4 and len(c.steered) == 1 and c.hands() == [("u1", ASK)]
    await c.answer(cid)
    assert c.outputs() == [(cid, dict(reply="Three flights."))] and len(c.requests) == 1 and not c.a.running
    assert len(c.of("assist.result")) == 1 and not c.of("assist.error") and not c.of("assist.warning")


async def refused():
    # The agent cannot take the change (it says so, or its hook fails): cancel, then ask again with the change.
    def broken(request, text):
        raise RuntimeError("no steering")

    for steer in (False, None, broken):
        c = Call(("delegate", ""), ("steer", STEERED), steer=steer)
        cid = await c.asked()
        new = await c.say(CHANGE)
        assert c.cancelled == [c.requests[0]] and c.cancelled[0] is c.requests[0] and c.cancels() == [cid]
        assert c.hands() == [("u1", ASK), (new, STEERED)]
        assert c.decisions()[1:] == [(new, "steer", "supervisor"), (new, "delegate", "steer_restart")]
        assert bool(c.of("assist.warning")) == (steer is broken) and (steer is not broken or c.of("assist.warning")[0]["hook"] == "on_steer")
        if steer is not broken:
            assert c.steered == [(c.requests[0], STEERED)]
        again = await c.call(new)
        assert c.requests[1].query == STEERED and c.requests[1].utterance_id == new
        # The old call's late answer is dropped. The new call's is the one answer.
        await c.answer(cid, "Three flights on Thursday.")
        assert not c.outputs() and not c.of("assist.result") and not c.a.abandoned
        await c.answer(again, "Two flights on Friday.")
        assert c.outputs() == [(again, dict(reply="Two flights on Friday."))] and not c.of("assist.error")
    # Without on_cancel the restart is the same, minus the hook.
    c = Call(("delegate", ""), ("steer", STEERED), steer=False, hooks=("steer",))
    cid = await c.asked()
    await c.say(CHANGE)
    assert c.cancels() == [cid] and not c.cancelled and c.hands()[-1] == ("u2", STEERED)


async def cancelled():
    # A late answer and a late failure of a withdrawn call are both swallowed.
    for late in ("Three flights.", RuntimeError("stopped")):
        c = Call(("delegate", ""), ("cancel", ""))
        cid = await c.asked()
        new = await c.say("Never mind.")
        assert c.cancelled == [c.requests[0]] and c.cancelled[0] is c.requests[0] and not c.steered
        assert c.cancels() == [cid] and c.hands() == [("u1", ASK)] and not c.a.running
        entry, = [e for e in c.logs if e.get("decision") == "cancel"]
        assert (entry["utterance_id"], entry["call_id"], "text" in entry) == (new, cid, False)
        await c.answer(cid, late)
        assert not c.outputs() and not c.of("assist.result") and not c.of("assist.error") and not c.a.abandoned
        assert "[backend request cancelled]" in [line for _, line in c.a.lines]
    # A failing hook does not keep the call alive.

    def broken(request):
        raise RuntimeError("no cancelling")

    c = Call(("delegate", ""), ("cancel", ""), cancel=broken)
    cid = await c.asked()
    await c.say("Forget it.")
    assert c.cancels() == [cid] and c.of("assist.warning")[0]["hook"] == "on_cancel"
    await c.answer(cid)
    assert not c.outputs()


async def one_hook():
    # Only the decision that has a hook is offered. The other is an invalid decision: leave.
    for hook, other in (("steer", "cancel"), ("cancel", "steer")):
        c = Call(("delegate", ""), (other, STEERED), steer=True, hooks=(hook,))
        cid = await c.asked()
        new = await c.say(CHANGE)
        messages, schema = c.llm.requests[1]
        assert offered(messages[0]["content"]) == [hook] and schema["properties"]["decision"]["enum"][-1] == hook
        assert other not in schema["properties"]["decision"]["enum"] and json.loads(messages[1]["content"])["running"] == ASK
        assert c.decisions()[-1] == (new, "leave", "supervisor") and not c.steered and not c.cancelled
        assert not c.cancels() and c.hands() == [("u1", ASK)]
        await c.answer(cid)
        assert c.outputs() == [(cid, dict(reply="Three flights."))]
    c = Call(("delegate", ""), ("steer", STEERED), steer=True, hooks=("steer",))
    await c.asked()
    await c.say(CHANGE)
    assert len(c.steered) == 1


async def race():
    # The call finishes while the supervisor decides: no hook, steer is an ordinary request, cancel is nothing.
    for kind, then in (("steer", "delegate"), ("cancel", "leave")):
        c = Call(("delegate", ""), (kind, STEERED), steer=True)
        cid = await c.asked()
        c.llm.before = lambda: c.answer(cid)
        new = await c.say(CHANGE)
        await settle()  # The decision was delayed by the answer.
        assert not c.steered and not c.cancelled and not c.cancels() and not c.a.running
        assert c.outputs() == [(cid, dict(reply="Three flights."))]
        assert c.decisions()[-1] == (new, then, "call_finished")
        # The supervisor's query is the whole request with the change applied: it is asked as it is.
        assert c.hands() == [("u1", ASK)] + ([(new, STEERED)] if kind == "steer" else [])
    # The call finishes while on_steer is refusing: its answer is out, so only the new request follows.
    c = Call(("delegate", ""), ("steer", STEERED))

    async def slow(request, text):
        await c.answer(cid)
        return False

    c.a.on_steer = slow
    cid = await c.asked()
    await c.say(CHANGE)
    await settle()
    assert not c.cancelled and not c.cancels() and c.outputs() == [(cid, dict(reply="Three flights."))]
    assert c.hands() == [("u1", ASK), ("u2", STEERED)]


async def never_offered():
    # Meetings: the voice asked by itself, the agent is running, and the next utterance is judged as ever.
    for speak in ("never", "when_addressed"):
        c = Call(("leave", ""), ("cancel", ""), speak=speak)
        await c.say(ASK)
        await c.call("u1", ASK)
        assert len(c.a.running) == 1
        await c.say("Never mind.")
        messages, schema = c.llm.requests[1]
        assert schema is SCHEMA and messages[0]["content"] == SUPERVISOR and "running" not in c.llm.notes()[1]
        assert c.decisions()[-1] == ("u2", "leave", "supervisor") and not c.cancelled and not c.cancels()
    # Quiet: asked, but not about the running request. Muted: not asked at all.
    c = Call(("delegate", ""), ("cancel", ""))
    cid = await c.asked()
    c.a.quiet = True
    await c.say("Never mind.")
    assert c.llm.notes()[1]["quiet"] is True and "running" not in c.llm.notes()[1] and c.llm.requests[1][1] is SCHEMA
    assert not c.cancelled and not c.cancels()
    c = Call(("delegate", ""), ("cancel", ""))
    cid = await c.asked()
    c.a.muted = True
    await c.say("Never mind.")
    assert len(c.llm.requests) == 1 and not c.cancelled and not c.cancels() and list(c.a.running) == [cid]
    # The merged audit has no such decisions either.
    c = Call(("delegate", ""))
    cid = await c.asked()
    await c.a.handle(dict(type="sage.utterance", utterance_id="u2", started_seq=20))
    assert c.a._steerable(c.a.turns["u2"]) == cid
    c.a.audit = "merged"
    assert c.a._steerable(c.a.turns["u2"]) is None


async def latest():
    # Two requests are running: the most recent one is the target, and the other is untouched.
    c = Call(("delegate", ""), ("delegate", ""), ("cancel", ""))
    first = await c.asked()
    second = await c.asked(OTHER)
    assert c.llm.notes()[1]["running"] == ASK and list(c.a.running) == [first, second]
    await c.say("Never mind.")
    assert c.llm.notes()[2]["running"] == OTHER
    assert c.cancelled == [c.requests[1]] and c.cancels() == [second] and list(c.a.running) == [first]
    await c.answer(second)
    await c.answer(first)
    assert c.outputs() == [(first, dict(reply="Three flights."))]
    # A call for the utterance itself is not a running request to it: only one for an earlier utterance is.
    c = Call(("delegate", ""), ("leave", ""))
    first = await c.asked()
    await c.say("And then")
    second = await c.call("u2", OTHER)
    assert list(c.a.running) == [first, second] and c.a._steerable(c.a.turns["u2"]) == first
    assert c.a._steerable(c.a.turns["u1"]) is None
    # A request about the owner's own data skips the supervisor, as ever, also while another one runs.
    c = Call(("delegate", ""), ("cancel", ""))
    await c.asked()
    await c.say("What's on my calendar tomorrow?")
    assert len(c.llm.requests) == 1 and c.hands()[-1] == ("u2", "What's on my calendar tomorrow?") and not c.cancelled


async def revised():
    # Words that withdrew a request and are then heard differently are a request of their own again.
    c = Call(("delegate", ""), ("cancel", ""), ("delegate", ""))
    cid = await c.asked()
    await c.say("Never mind.")
    assert c.cancels() == [cid] and len(c.cancelled) == 1
    c.n = 1
    await c.say("Never mind the flights, what is the weather in Lisbon tomorrow?")
    assert c.hands()[-1] == ("u2", "Never mind the flights, what is the weather in Lisbon tomorrow?") and len(c.cancelled) == 1


async def during_hook():
    # What happens while on_steer is thinking decides what a refusal leads to.
    async def muted(c, cid):
        await c.a.mute(True)
        await c.a.handle(dict(type="session.updated", session=dict(sage=dict(mute=True))))

    async def reworded(c, cid):
        c.n = 1
        await c.a.transcript(Transcript("u2", "Actually, make it Saturday."))

    async def withdrawn(c, cid):
        await c.a._abandon(cid)

    for event in (muted, reworded, withdrawn):
        c = Call(("delegate", ""), ("steer", STEERED), ("leave", ""))

        async def slow(request, text, c=c, event=event):
            await event(c, request.call_id)
            return False

        c.a.on_steer = slow
        await c.asked()
        await c.say(CHANGE)
        await settle()
        assert c.hands() == [("u1", ASK)], event.__name__  # no restart with words that no longer hold
        assert len(c.cancels()) == (event is withdrawn), event.__name__


async def switched():
    # The session went quiet, into a meeting or closed while the supervisor decided: no hook runs.
    async def quiet(c):
        await c.a.handle(dict(type="session.updated", session=dict(sage=dict(quiet=True))))

    async def meeting(c):
        await c.a.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))

    async def closed(c):
        await c.a.aclose()

    for change in (quiet, meeting, closed):
        for kind in ("steer", "cancel"):
            c = Call(("delegate", ""), (kind, STEERED), steer=True)
            await c.asked()
            c.llm.before = lambda c=c, change=change: change(c)
            await c.say(CHANGE)
            await settle()
            assert not c.steered and not c.cancelled and not c.cancels() and c.hands() == [("u1", ASK)], (change.__name__, kind)


async def reading():
    # The steering words do not end the reading of the answer they steered.
    c = Call(("delegate", ""), ("steer", STEERED), steer=True)
    cid = await c.asked("Read me the whole flight list.")
    await c.say("Actually, only the ones on Friday.")
    await c.answer(cid, " ".join(f"Flight {i} leaves at nine and lands at noon on that day." for i in range(40)))
    await c.a.handle(dict(type="sage.reply.done", utterance_id="u1", reply_id="r", reason="completed",
                          source=dict(kind="result", call_id=cid), text="spoken"))
    assert len(c.link.of("sage.inject")) == 1 and not c.of("assist.read_stopped")


async def on_its_way():
    # "Never mind" within the first second: the hand-over is sent but the agent does not have it yet. The
    # decisions are offered all the same and act on the call once it has arrived.
    for kind, script in (("cancel", ("cancel", "")), ("steer", ("steer", STEERED))):
        c = Call(("delegate", ""), script, steer=False)
        await c.say(ASK)
        assert c.hands() == [("u1", ASK)] and not c.a.running
        c.llm.before = lambda c=c: c.call("u1")  # the call starts while the supervisor is deciding
        new = await c.say("Never mind." if kind == "cancel" else CHANGE)
        await settle()
        assert offered(c.llm.requests[-1][0][0]["content"]) == ["steer", "cancel"]
        assert json.loads(c.llm.requests[-1][0][1]["content"])["running"] == ASK
        assert c.cancels() == ["call_u1"] and len(c.cancelled) == 1 and (new, kind, "supervisor") in c.decisions()
        assert c.hands() == [("u1", ASK)] + ([(new, STEERED)] if kind == "steer" else [])
    # The hand-over never becomes a call (the server dropped it): nothing to cancel, and no hook runs.
    c = Call(("delegate", ""), ("cancel", ""))
    await c.say(ASK)
    hand, = c.link.of("sage.handover")

    async def expire():
        c.a.retries = 0
        await c.a.handle(dict(type="sage.command", id=hand["event_id"], status="cancelled", utterance_id="u1"))

    c.llm.before = expire
    new = await c.say("Never mind.")
    await settle()
    assert not c.cancelled and not c.cancels() and c.decisions()[-1] == (new, "leave", "call_finished")
    # Without hooks a hand-over on its way changes nothing either.
    c = Call(("delegate", ""), ("leave", ""), hooks=())
    await c.say(ASK)
    await c.say("Never mind.")
    assert c.llm.requests[-1][1] is SCHEMA and "running" not in c.llm.requests[-1][0][1]["content"]


def test_steer_cancel():
    for scenario in (unchanged, steered, refused, cancelled, one_hook, race, never_offered, latest, revised, during_hook,
                     switched, reading, on_its_way):
        asyncio.run(scenario())


if __name__ == "__main__":
    test_steer_cancel()
    print("PASS")
