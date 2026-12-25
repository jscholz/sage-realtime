#!/usr/bin/env python3
"""The spoken part of an agent's answer: within the word budget, ending at a sentence end, closing question kept."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sage_assist import Assist  # noqa: E402
from sage_assist.agent import Request  # noqa: E402
from sage_assist.shaping import shape, wants_reading  # noqa: E402
from sage_assist.transcribe import Transcript  # noqa: E402


def words(text):
    return len(text.split())


SENTENCES = [f"Point {i} is that the system did what it was asked to do today." for i in range(1, 21)]
LONG = " ".join(SENTENCES)
QUESTION = "Do you want me to book it?"


def test_shape():
    # Within the budget, or with no budget, nothing changes.
    assert shape("Paris.", 90) == ("Paris.", "")
    assert shape(LONG, 0) == (LONG, "")
    short = " ".join(SENTENCES[:6])
    assert words(short) <= 90 and shape("  " + short + "\n", 90) == (short, "")

    # Over it: whole sentences from the start, and every word is either spoken or in the remainder, in order.
    spoken, rest = shape(LONG, 90)
    assert 60 <= words(spoken) <= 90 and spoken.endswith(".") and LONG == spoken + " " + rest
    assert shape(LONG, 30)[0] == " ".join(SENTENCES[:2])

    # A closing question is the last thing said, and is not part of the remainder.
    spoken, rest = shape(LONG + " " + QUESTION, 90)
    assert spoken.endswith(" " + QUESTION) and words(spoken) <= 90 and QUESTION not in rest
    assert spoken.removesuffix(" " + QUESTION) + " " + rest == LONG
    # A question in the middle is only a sentence.
    spoken, rest = shape(QUESTION + " " + LONG, 30)
    assert spoken.startswith(QUESTION) and not spoken.endswith("?") and rest

    # The note is said where text was left out, before the question, within the budget.
    spoken, rest = shape(LONG + " " + QUESTION, 90, "The rest is written down.")
    assert spoken.endswith(". The rest is written down. " + QUESTION) and words(spoken) <= 90 and rest
    spoken, rest = shape(LONG, 90, "The rest is written down.")
    assert spoken.endswith(". The rest is written down.") and words(spoken) <= 90

    # Lines count as sentences (lists), and one sentence longer than the budget is cut inside.
    listed = "Here is the list:\n" + "\n".join(f"- item number {i} of the list" for i in range(40))
    spoken, rest = shape(listed, 40)
    assert spoken.startswith("Here is the list: - item number 0") and words(spoken) <= 40 and "item number 39" in rest
    endless = " ".join(["word"] * 300)
    spoken, rest = shape(endless, 90)
    assert words(spoken) == 90 and spoken.endswith("…") and words(rest) == 210
    # The server cuts one result at 700 characters, so the spoken part ends at a sentence before that too.
    heavy = " ".join(f"Sentence {i} has extraordinarily lengthy terminology throughout." for i in range(30))
    spoken, rest = shape(heavy + " " + QUESTION, 90, "The rest is written down.")
    assert len(spoken) <= 700 and words(spoken) < 90 and spoken.endswith("down. " + QUESTION) and rest
    assert len(shape(" ".join(["extraordinarily"] * 80), 90)[0]) <= 700
    assert all(len(s) <= 700 for s in (shape("x" * 650 + ". " + "y" * 650 + "?", 90)))
    # A question that would take most of the part is text like any other: the budget holds.
    endless_q = "Short. Is it " + " ".join(["really"] * 120) + " true?"
    spoken, rest = shape(endless_q, 90)
    assert words(spoken) <= 90 and rest
    # Closing quotes and brackets belong to their sentence.
    quoted = 'He said "stop." ' + LONG
    assert shape(quoted, 30)[0].startswith('He said "stop." Point 1')


class Link:
    def __init__(self):
        self.sent = []

    async def send(self, event):
        self.sent.append(event)

    async def aclose(self):
        pass

    def outputs(self):
        import json
        return [json.loads(e["item"]["output"])["reply"] for e in self.sent if e["type"] == "conversation.item.create"]


async def delivered(text, form="short", **options):
    logs = []

    async def agent(request: Request):
        return text

    a = Assist(Link(), agent=agent, supervisor=False, log=logs.append, **options)
    await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1, ended_seq=3))
    if form == "long":
        from sage_assist.supervisor import Decision
        a.turns["u"].decision = Decision("delegate", "Read it", "long")
    await a.handle(dict(type="response.function_call_arguments.done", name="ask_agent", call_id="c",
                        arguments='{"request": "tell me"}', sage=dict(utterance_id="u")))
    for _ in range(20):
        await asyncio.sleep(0)
    await a.answer_call("d", text)  # An integrator's own call takes the same path.
    first, second = a.link.outputs()
    results = [e for e in logs if e["type"] == "assist.result"]
    assert [r["call_id"] for r in results] == ["c", "d"] and results[0]["utterance_id"] == "u"
    assert (first, second) == (results[0]["spoken"], results[1]["spoken"]) and (first == second or form == "long")
    await a.aclose()
    return first, results[0]


async def assist():
    spoken, log = await delivered(LONG + " " + QUESTION)
    assert words(spoken) <= 90 and spoken.endswith(QUESTION) and log["truncated"] and log["remainder"]
    assert log["spoken"].removesuffix(" " + QUESTION) + " " + log["remainder"] == LONG
    spoken, log = await delivered("Paris.")
    assert spoken == "Paris." and log == dict(type="assist.result", call_id="c", utterance_id="u", spoken="Paris.",
                                              remainder="", truncated=False)
    # A request to read or tell at length has the larger budget; 0 switches all shaping off.
    spoken, log = await delivered(LONG, form="long")
    assert 90 < words(spoken) <= 110 and log["truncated"]
    for form in ("short", "long"):
        spoken, log = await delivered(LONG, form=form, spoken_words=0)
        assert spoken == LONG and not log["truncated"]
    spoken, log = await delivered(LONG, spoken_words=30, truncated_note="More in the chat.")
    assert spoken == " ".join(SENTENCES[:1]) + " More in the chat." or spoken.endswith("More in the chat.")
    assert words(spoken) <= 30


def done(source, reason="completed", uid="u", rid="r"):
    return dict(type="sage.reply.done", utterance_id=uid, reply_id=rid, reason=reason, source=source, text="spoken")


async def reading(**options):
    logs = []

    async def agent(request: Request):
        return LONG + " " + QUESTION

    from sage_assist.supervisor import Decision
    a = Assist(Link(), agent=agent, supervisor=False, log=logs.append, truncated_note="More in the chat.", **options)
    await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1, ended_seq=3))
    a.turns["u"].decision = Decision("delegate", "Read it", "long")
    await a.handle(dict(type="response.function_call_arguments.done", name="ask_agent", call_id="c",
                        arguments='{"request": "read it"}', sage=dict(utterance_id="u")))
    for _ in range(20):
        await asyncio.sleep(0)

    def injects():
        return [e for e in a.link.sent if e["type"] == "sage.inject"]

    def results():
        return [e for e in logs if e["type"] == "assist.result"]

    def stops():
        return [(e["reason"], e["remainder"]) for e in logs if e["type"] == "assist.read_stopped"]

    return a, injects, results, stops


async def reads():
    # A long text is read to its end in consecutive parts, each sent when the one before it was spoken to the end.
    a, injects, results, stops = await reading()
    first, = a.link.outputs()
    assert 90 < words(first) <= 110 and "More in the chat." not in first and not injects()
    await a.handle(done(dict(kind="model"), rid="other"))        # somebody else's reply moves nothing
    assert not injects()
    await a.handle(done(dict(kind="result", call_id="c")))
    second, = injects()
    assert "utterance_id" not in second and words(second["content"]) <= 110 and results()[1]["part"] == 2
    await a.handle(done(dict(kind="result", call_id="c")))        # the same reply reported again: nothing twice
    assert len(injects()) == 1
    await a.handle(done(dict(kind="inject", command_id=second["event_id"]), rid="r2"))
    third, = injects()[1:]
    await a.handle(done(dict(kind="inject", command_id=third["event_id"]), rid="r3"))
    assert len(injects()) == 2 and not stops()
    # Every word was said once, in order, and the closing question came last. Nothing was announced as left out.
    said = " ".join([first, second["content"], third["content"]])
    assert said == LONG + " " + QUESTION and not results()[-1]["truncated"] and results()[0]["truncated"]
    await a.aclose()

    # The listener stops the reading by interrupting, by speaking again, by mute or quiet; a part the server
    # dropped ends it too. What was not read is logged.
    async def interrupt(a, _):
        await a.handle(done(dict(kind="result", call_id="c"), reason="interrupted"))

    async def speak(a, _):
        await a.handle(dict(type="sage.utterance", utterance_id="v", started_seq=9))
        await a.transcript(Transcript("v", "Thanks, that will do."))
        await a.handle(done(dict(kind="result", call_id="c")))

    async def speak_later(a, injects):  # the words arrive while the next part waits: it is withdrawn
        await a.handle(done(dict(kind="result", call_id="c")))
        await a.handle(dict(type="sage.utterance", utterance_id="v", started_seq=9))
        await a.transcript(Transcript("v", "Thanks, that will do."))
        assert [e["target"] for e in a.link.sent if e["type"] == "sage.cancel"] == [injects()[0]["event_id"]]
        await a.handle(done(dict(kind="inject", command_id=injects()[0]["event_id"]), rid="r2"))

    async def quiet(a, _):
        await a.handle(dict(type="session.updated", session=dict(sage=dict(quiet=True))))
        await a.handle(done(dict(kind="result", call_id="c")))

    async def expired(a, injects):
        await a.handle(done(dict(kind="result", call_id="c")))
        await a.handle(dict(type="sage.command", id=injects()[0]["event_id"], status="expired", reason="superseded"))
        await a.handle(done(dict(kind="inject", command_id=injects()[0]["event_id"]), rid="r2"))

    for stop, reason, sent in ((interrupt, "interrupted", 0), (speak, "new_utterance", 0), (speak_later, "new_utterance", 1), (quiet, "quiet", 0),
                               (expired, "superseded", 1)):
        a, injects, results, stops = await reading()
        await stop(a, injects)
        (why, rest), = stops()
        assert why == reason and len(injects()) == sent and rest and rest in LONG + " " + QUESTION, reason
        await a.aclose()

    # An utterance without words, such as the reading's own echo, stops nothing.
    a, injects, results, stops = await reading()
    await a.handle(dict(type="sage.utterance", utterance_id="v", started_seq=9, ended_seq=10))
    await a.handle(done(dict(kind="result", call_id="c")))
    assert len(injects()) == 1 and not stops()
    await a.aclose()

    # The words of the request are enough to ask for a reading: no supervisor decision is needed.
    for text, long in (("Can you read me the full setup instructions, word for word?", True), ("Read it out, please.", True),
                       ("Tell me a story about a fox.", True), ("Read the note from my sister to me.", True),
                       ("What does the manual say about resetting it?", False),
                       ("Did you read the news already?", False)):
        assert wants_reading(text) == long, text
    logs = []

    async def agent(request):
        return LONG

    a = Assist(Link(), agent=agent, supervisor=False, log=logs.append)
    await a.handle(dict(type="sage.utterance", utterance_id="u", started_seq=1, ended_seq=3))
    await a.transcript(Transcript("u", "Please read me the whole note."))
    await a.handle(dict(type="response.function_call_arguments.done", name="ask_agent", call_id="c",
                        arguments='{"request": "the note"}', sage=dict(utterance_id="u")))
    for _ in range(20):
        await asyncio.sleep(0)
    assert 90 < words(a.link.outputs()[0]) <= 110 and "c" in a.reading
    await a.aclose()

    # The number of parts is bounded; the last one says that there is more. One part means no reading on.
    a, injects, results, stops = await reading(long_parts=2, long_spoken_words=40)
    await a.handle(done(dict(kind="result", call_id="c")))
    last, = injects()
    assert last["content"].endswith("More in the chat. " + QUESTION) and results()[-1]["truncated"]
    await a.handle(done(dict(kind="inject", command_id=last["event_id"]), rid="r2"))
    assert len(injects()) == 1
    await a.aclose()
    a, injects, results, stops = await reading(long_parts=1)
    assert a.link.outputs()[0].endswith("More in the chat. " + QUESTION) and not a.reading
    await a.aclose()
    a, injects, results, stops = await reading(spoken_words=0)
    assert a.link.outputs() == [LONG + " " + QUESTION] and not a.reading
    await a.aclose()


def test_result_shaping():
    test_shape()
    asyncio.run(assist())
    asyncio.run(reads())


if __name__ == "__main__":
    test_result_shaping()
    print("PASS")
