#!/usr/bin/env python3
"""Permission to speak (Dialogue.permit / grant / held replies), with a scripted
stand-in for the model: no GPU needed.

  python tests/test_speak_control.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.engine import SessionOperations
from sage_realtime.dialogue import Dialogue  # noqa: E402
from sage_realtime.thinker import drive  # noqa: E402


class Model(SessionOperations):
    """Wants to reply in the seconds listed in `wants` (until it has replied);
    a reply lasts two seconds. Records what it was asked to do."""

    def __init__(self, wants=(), user=()):
        self.wants, self.user = set(wants), set(user)
        self.t = 0
        self.replying = 0
        super().__init__(SimpleNamespace(llm=None), SimpleNamespace(turn_ended=True))
        self.log = []

    def expect_reply(self):
        self.wants.add(self.t + 1)

    def cut_speech(self):
        pass

    def step_g(self, samples, *, frames=(), results=(), text=None, playing=False, hold=False, ask=None, interrupt=False, **_):
        if False:
            yield
        self.t += 1
        want = self.t in self.wants or any(w < self.t for w in self.wants)
        forced, action, text_out, eot, query = None, "listen", "", False, None
        if self.replying:
            action, text_out = "speak", " more."
            self.replying -= 1
            eot = self.replying == 0
        elif hold:
            forced = "listen"
        elif ask:
            forced, action, query = "delegate", "delegate", ask
        elif want:
            action, text_out, self.replying = "speak", "Hello", 1
            self.wants = {w for w in self.wants if w > self.t}
        if interrupt:
            self.replying, action = 0, "listen"
        self.thinker.turn_ended = action != "speak" or eot
        self.log.append((self.t, action, forced))
        return SimpleNamespace(index=self.t, action=action, text=text_out, end_of_turn=eot, speech_done=True, user_speaking=self.t in self.user,
                               released=[], frames=0, seconds={}, context_tokens=0, forgotten_tokens=0, speech_tokens=0,
                               scores=dict(listen=0.0, speak=1.0 if want else -1.0, delegate=-5.0), gate={}, speech=[], forced=forced,
                               interrupted=False, audio=None, query=query)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def run(dialogue, model, clock, seconds, on=None):
    events = []
    for _ in range(seconds):
        clock.now += 1.0
        if on and model.t + 1 in on:
            for out in on[model.t + 1](dialogue) or ():
                if out["type"] == "interrupt":
                    events.append((model.t, out["type"], out["reason"]))
        for out in drive(dialogue.step_g(np.zeros(16000, np.float32))):
            if out["type"] in ("held", "held_dropped", "request", "interrupt") or (out["type"] == "unit" and out["action"] == "speak"):
                events.append((model.t, out["type"], out.get("reason") or out.get("text") or out.get("query") or ""))
    return events


def check(label, got, want) -> bool:
    good = got == want
    print(f"{'ok  ' if good else 'FAIL'} {label}" + ("" if good else f"\n     got  {got}\n     want {want}"))
    return good


def main():
    ok = True

    # always: it simply replies, nothing is held
    c = Clock(); m = Model(wants=[3]); d = Dialogue(m, clock=c)
    ok &= check("always: replies at once", run(d, m, c, 5), [(3, "unit", "Hello"), (4, "unit", " more.")])

    # never: the wish becomes ONE held reply; nothing is said
    c = Clock(); m = Model(wants=[3]); d = Dialogue(m, clock=c); d.set_permit("never")
    ev = run(d, m, c, 8)
    ok &= check("never: one held reply, no speech", [(t, k) for t, k, _ in ev], [(3, "held")])

    # never + grant: the held reply is given, then the hand goes down again
    c = Clock(); m = Model(wants=[3, 12]); d = Dialogue(m, clock=c); d.set_permit("never")
    ev = run(d, m, c, 16, on={6: lambda d: d.grant()})
    ok &= check("grant: held reply given, next wish held again",
                [(t, k) for t, k, _ in ev], [(3, "held"), (6, "unit"), (7, "unit"), (12, "held")])

    # a held reply goes stale after held_ttl
    c = Clock(); m = Model(wants=[2]); d = Dialogue(m, clock=c); d.set_permit("never")
    ev = run(d, m, c, 25)
    ok &= check("held reply goes stale", [(t, k, r) for t, k, r in ev if k == "held_dropped"], [(22, "held_dropped", "stale")])

    # ... or is replaced when the listener speaks again
    c = Clock(); m = Model(wants=[2], user=[5]); d = Dialogue(m, clock=c); d.set_permit("never")
    ev = run(d, m, c, 8)
    ok &= check("held reply replaced by new speech", [(t, k, r) for t, k, r in ev if k == "held_dropped"], [(6, "held_dropped", "replaced")])

    # hand-overs wait for permission: the supervisor's request does not go out while muted
    c = Clock(); m = Model(); d = Dialogue(m, clock=c); d.set_permit("never")
    d.supervise(delegate="what is the weather")
    ev = run(d, m, c, 5)
    ok &= check("muted: no hand-over goes out", [k for _, k, _ in ev if k == "request"], [])
    d.grant()
    ev = run(d, m, c, 2)
    ok &= check("granted: the waiting hand-over goes out", [k for _, k, _ in ev if k == "request"], ["request"])

    # an unused grant lapses
    c = Clock(); m = Model(); d = Dialogue(m, clock=c); d.set_permit("never"); m.wants = set()
    d.grant(); m.wants = set()
    run(d, m, c, 10)
    ok &= check("unused grant lapses", d.granted, False)

    # withdrawing permission mid-reply stops the reply
    c = Clock(); m = Model(wants=[2]); d = Dialogue(m, clock=c)
    m.replying = 0
    ev = run(d, m, c, 4, on={3: lambda d: d.set_permit("never")})
    ok &= check("muting mid-reply interrupts it", [k for _, k, _ in ev], ["unit", "interrupt"])

    # being addressed by name, as speech-to-text writes it
    from sage_assist.wake import addressed
    names = ["Robin", "Alex"]
    for text, want in [("Hey Robin, what time is it?", True), ("hey Rob in can you", True), ("Rob Inn, quick question", True),
                       ("Robinn?", True), ("alex, take a note", True), ("Rob, what do you think?", False),
                       ("the robot is ready", False), ("I spoke to Rob about the bot", False), ("Sorry, Rob. In a minute.", False),
                       ("Robert said hi", False)]:
        ok &= check(f"addressed({text!r}) = {want}", addressed(text, names), want)

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
