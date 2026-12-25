#!/usr/bin/env python3
"""The spoken part of an agent's answer: within the word budget, ending at a sentence end, closing question kept."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sage_assist import Assist  # noqa: E402
from sage_assist.agent import Request  # noqa: E402
from sage_assist.shaping import shape  # noqa: E402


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
    assert 90 < words(spoken) <= 130 and log["truncated"]
    for form in ("short", "long"):
        spoken, log = await delivered(LONG, form=form, spoken_words=0)
        assert spoken == LONG and not log["truncated"]
    spoken, log = await delivered(LONG, spoken_words=30, truncated_note="More in the chat.")
    assert spoken == " ".join(SENTENCES[:1]) + " More in the chat." or spoken.endswith("More in the chat.")
    assert words(spoken) <= 30


def test_result_shaping():
    test_shape()
    asyncio.run(assist())


if __name__ == "__main__":
    test_result_shaping()
    print("PASS")
