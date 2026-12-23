"""Grants decided by the supervisor's judgment: statements inside the window, plain grants, judged address."""
import asyncio
from uuid import uuid4

from test_assist import Assist, Link, LLM, Transcript, settle


async def say(assist, link, start, text, held=True, end=None):
    uid = str(start)
    await assist.handle(dict(type="sage.utterance", started_seq=start, ended_seq=end or start + 2, utterance_id=uid))
    if held:
        await assist.handle(dict(type="sage.reply_held", held_id=uid, utterance_id=uid))
    await assist.transcript(Transcript(uid, text))
    await settle()
    await asyncio.sleep(assist.plain_grant_delay + .1)
    await settle()
    return [e["sage"] for e in link.of("response.create")
            if e.get("sage", {}).get("held_id") in (uid, None)][-1:] if link.of("response.create") else []


async def main():
    name = uuid4().hex
    wake = f"Hey {name}, are you there?"
    # 1. A statement said to the assistant inside the window: the supervisor's "answer" grants it.
    link = Link()
    assist = Assist(link, names=[name], decider=LLM(["answer"] * 6))
    assist.plain_grant_delay = .05
    await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))
    await say(assist, link, 1, wake)
    await assist.handle(dict(type="sage.reply.done", utterance_id="1", reply_id="r", last_seq=4, text="Yes.",
                             reason="interrupted", source=dict(kind="model")))
    before = len(link.of("response.create"))
    await say(assist, link, 6, "I picked you to narrate the moon festival.")
    assert len(link.of("response.create")) == before + 1, link.sent
    # 2. The voice offered nothing (no held reply) but the supervisor says answer: one plain grant.
    before = len(link.of("response.create"))
    await say(assist, link, 10, "Looks like you're working.", held=False)
    plain = link.of("response.create")[before:]
    assert [e["sage"] for e in plain] == [{}], link.sent
    # 3. Outside any window, no name: only with judged_address does the supervisor's judgment grant.
    for judged, expected in ((False, 0), (True, 1)):
        link = Link()
        assist = Assist(link, names=[name], decider=LLM(["answer"]), judged_address=judged)
        assist.plain_grant_delay = .05
        await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))
        await say(assist, link, 1, "Hey, are you there?")
        assert len(link.of("response.create")) == expected, (judged, link.sent)
    # 4. Same utterance, two held replies (the voice's reply, then the one that speaks the agent's result): both granted.
    link = Link()
    assist = Assist(link, names=[name])
    assist.plain_grant_delay = .05
    await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))
    await say(assist, link, 1, f"{name}, check that.")
    await assist.handle(dict(type="sage.reply_held", held_id="result", utterance_id="1"))
    await settle()
    assert [e["sage"].get("held_id") for e in link.of("response.create")] == ["1", "result"], link.sent
    # 4b. Granted held reply, then a later decision with nothing held: no second (plain) grant for the same utterance.
    link = Link()
    assist = Assist(link, names=[name], decider=LLM(["delegate"] * 3))
    assist.plain_grant_delay = .05
    await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))
    await say(assist, link, 1, f"{name}, what is the capital of France?")
    assist.turns["1"].held = None
    await assist._wake(assist.turns["1"])
    await asyncio.sleep(.2)
    await settle()
    assert len(link.of("response.create")) == 1, link.sent
    # 5. Named, nothing held, no decider: the name is a sure trigger -> one plain grant.
    link = Link()
    assist = Assist(link, names=[name])
    assist.plain_grant_delay = .05
    await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))
    await say(assist, link, 1, f"{name}, are you there?", held=False)
    assert [e["sage"] for e in link.of("response.create")] == [{}], link.sent
    print("ok: statement follow-up, plain grant, judged address, result re-grant, named plain grant")


if __name__ == "__main__":
    asyncio.run(main())
