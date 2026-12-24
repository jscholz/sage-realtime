"""Exercise live Realtime settings and termination causes without a GPU."""
from unittest.mock import patch

from trace_harness import Scenario, Second, Service, Session, replay


def update(enabled, legacy=False):
    detection = dict(turn_detection=dict(interrupt_response=enabled))
    return dict(type="session.update", session=detection if legacy else dict(audio=dict(input=detection)))


def run(*steps, assists="client", names=(), warmup=3000):
    events = replay(Scenario(list(steps), assists=assists, names=names), "/v1/realtime",
                    cfg=dict(Service.cfg, echo_warmup_ms=warmup))
    sessions = [e["session"] for e in events if e["type"] == "session.updated"]
    for session in sessions:
        assert session["audio"]["input"]["turn_detection"]["interrupt_response"] == session["sage"]["interrupt_response"]
    return [s["sage"]["interrupt_response"] for s in sessions], [e for e in events if e["type"] == "sage.reply.done"]


def test_interrupt_response():
    original = Session.step_g
    states = []

    def step(session, *args, **kwargs):
        states.append((session.barge_in, session.allow_interruption))
        return (yield from original(session, *args, **kwargs))

    tail = Second("speak", "Hello", audio=(0.1,)*2400, end_of_turn=True, speech_done=False)
    voice = dict(delay=0.1, user_speaking=True, plain_ms=650)
    with patch.object(Session, "step_g", step):
        settings, replies = run(tail, Second(**voice, speech_done=False, controls=(update(False),)),
                                Second(**voice, controls=(update(True, legacy=True),)), warmup=0)
    assert settings == [True, False, True]
    assert states == [(True, True), (False, False), (True, True)]
    assert [(e["last_seq"], e["cause"]) for e in replies] == [(3, "talked_over_tail")]
    assert replies[0]["evidence"]["plain_ms"] == 650
    assert replies[0]["evidence"]["playing_source"] == "estimate"
    _, replies = run(tail, Second(**voice, controls=(update(False, legacy=True),)), warmup=0)
    assert replies[0]["reason"] == "completed" and "cause" not in replies[0]
    for command, cause in [(dict(type="response.cancel"), "response_cancel"),
                           (dict(type="mute", on=True), "mute"),
                           (dict(type="cancel", target="item_1"), "sage_cancel")]:
        _, replies = run(Second("speak", "Hello", controls=(update(False),)), Second(controls=(command,)))
        assert replies[0]["reason"] == "cancelled" and replies[0]["cause"] == cause

    for mode in ("never", "when_addressed"):
        withdraw = dict(type="session.update", session=dict(sage=dict(speak=mode)))
        _, replies = run(Second("speak", "Hello", controls=(update(False),)), Second(controls=(withdraw,)),
                         assists="server", names=("Robin",))
        assert [(r["reason"], r["cause"]) for r in replies] == [("cancelled", "speak_withdrawn")]
    _, replies = run(Second("speak", "Hello"))
    assert replies[0]["cause"] == "session_closed"

    for forced, cause in [(None, "model_gave_way"), ("barge-in", "barge_in")]:
        def interrupted(session, *args, **kwargs):
            unit = yield from original(session, *args, **kwargs)
            if unit.index == 2:
                unit.interrupted, unit.forced = True, forced
            return unit

        with patch.object(Session, "step_g", interrupted):
            _, replies = run(Second("speak", "Hello"), Second())
        assert replies[0]["evidence"]["aec"] is False
        assert replies[0]["cause"] == cause and replies[0]["reason"] == "interrupted"


if __name__ == "__main__":
    test_interrupt_response()
