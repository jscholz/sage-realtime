"""One conversation's per-second policy, with no I/O in it.

Everything the service decides around the model lives here, so the live
server and the test suite run exactly the same logic:

  - when a backend answer is handed to the model (not while reply audio is
    still queued on the listener's side),
  - when a reply is cut off because the listener talked over its end,
  - which requests go to the backend (no duplicates, a cap on pending ones),
  - how much reply audio the listener still has queued (a playback clock).

The caller supplies the clock (real time in the server, simulated time in the
suite), feeds one second of audio per call, and gets back the messages to
send. It starts the backend call for each "request" message and reports the
answer with offer().
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import numpy as np

from .config import Policy
from .results import ReadyResult

OPENERS = "'\"([{‘“-/"


CALL_TIMEOUT = Policy().call_timeout_s  # compatibility for callers


@dataclass(eq=False)
class Wanted:
    id: str | None
    query: str
    utterance_id: str | None
    deadline: float
    unless_replied: bool = False
    after: str | None = None
    ttl: float = Policy().wanted_ttl_s


class Dialogue:
    def __init__(self, session, *, camera: bool = False, tail_interrupt: bool = True, policy: Policy = Policy(),
                 tail_interrupt_rms=None, result_playback_slack=None, max_pending_requests=None,
                 immediate_holds=False, tail_min_remaining=None, clock=time.monotonic, new_id=None, uuid_factory=uuid.uuid4):
        self.policy = policy
        self.tail_interrupt = tail_interrupt       # off with the page's "Voice interrupts it": then only the model ends its replies
        self.session, self.camera, self.clock = session, camera, clock
        self.tail_interrupt_rms = policy.tail_interrupt_rms if tail_interrupt_rms is None else tail_interrupt_rms
        self.result_playback_slack = policy.result_playback_slack if result_playback_slack is None else result_playback_slack
        self.max_pending = policy.max_pending_requests if max_pending_requests is None else max_pending_requests
        self.new_id = new_id or (lambda: "task_" + uuid_factory().hex[:10])
        self.epoch = 0
        self.reported_playing = None
        self.reported_remaining = None             # seconds of the reply the client has yet to play (reports)
        self.tail_min_clean = policy.tail_min_clean                 # raw (AEC) sessions: cleaned level a tail cut needs
        self.tail_min_remaining = policy.tail_min_remaining_s if tail_min_remaining is None else tail_min_remaining
        self.playout_evidence = {}
        self.play_until = 0.0                  # when everything sent so far will have been played
        self.ready: list[ReadyResult] = []     # backend answers not yet handed to the model
        self.pending: dict[str, str] = {}      # task id -> query, still with the backend
        self.turn_text = ""                    # the current reply's words so far (for display spacing)
        self.quiet = False                     # the listener asked for silence: no replies until addressed again
        self.wanted: list[Wanted] = []
        self.wanted_ttl = policy.wanted_ttl_s
        self.mute = False
        self.utterance_id = None
        self.speaking = False
        self.input_seq = 0
        self.reply = None
        self.latest = {}          # utterance id -> most recent reply, including one in progress
        self.reply_order = {}
        self.native = {}          # utterance id -> covering call id
        self.calls = {}           # pending call id -> utterance id
        self.deadlines = {}
        self.result_uids = {}
        self.interrupt_sent = False
        self.correction_grant = None
        self.granted_turns = {}
        self.handovers: dict[str, Wanted] = {}
        self.ready_at = {}
        self.offered = set()
        self.result_holds = {}    # task id -> offer, independent of the current model reply
        self.authorized = {}      # delegated results covered by a grant, until this clock time
        self.injects = {}
        self.kept = set()         # results retained through mute
        self.next_source = None
        self.units = 0
        self.cancelled = False                 # the client asked to stop the reply (Realtime response.cancel)
        # Permission to speak (a meeting client's "raise hand"): "always", "never" or
        # "when_addressed". Without it the model is held to listening (no replies, no
        # automatic hand-overs); a second in which it wanted to reply becomes a HELD reply, which
        # grant() lets it give (it answers from what it heard) and which goes stale.
        self.permit = "always"
        self.grant_uid = None
        self.granted = False                   # one reply allowed now (grant())
        self.granted_at = 0.0
        self.grant_ttl = policy.grant_ttl_s                   # a grant the model does not use within this many seconds lapses
        self.held: dict | None = None          # {id, at, utterance_id}: the model wanted to reply while it may not
        self.held_ttl = policy.held_ttl_s                   # seconds a held reply stays offered
        self.new_hold_id = lambda: "held_" + uuid_factory().hex[:10]
        self.immediate_holds = immediate_holds  # report replacement on the speech onset itself

    def _remember(self, history, key, value):
        history.pop(key, None)
        history[key] = value
        if len(history) > self.policy.history_limit:
            del history[next(iter(history))]

    def update_playback(self, playing, remaining, offset_evidence):
        self.reported_playing = playing
        self.reported_remaining = remaining
        self.playout_evidence = offset_evidence(self.reply["reply_id"]) if self.reply else {}

    def close_reply(self):
        return [self.finish("cancelled", "session_closed")] if self.reply else []

    def configure_interruption(self, allowed, barge_in):
        self.tail_interrupt = allowed and barge_in
        self.session.configure_interruption(allowed=allowed, barge_in=self.tail_interrupt)

    def cancel(self, cause="response_cancel") -> list[dict]:
        """Flush playback now and reset the model at the next step."""
        self.cancelled = self.interrupt_sent = True
        self.turn_text = ""
        self.next_source = None
        out = [self.interrupt("cancelled by the client")]
        if self.reply:
            out.append(self.finish("cancelled", cause))
        return out

    def interrupt(self, reason):
        self.epoch += 1
        self.play_until = 0.0
        return dict(type="interrupt", epoch=self.epoch, reason=reason)

    def may_speak(self) -> bool:
        return self.permit == "always" or self.granted

    def set_permit(self, permit: str) -> list[dict]:
        """Change the permission to speak; returns messages to send (a held reply
        dropped when the permission changes, or the reply in progress stopped when
        speech is withdrawn)."""
        out = []
        if permit not in ("always", "never", "when_addressed") or permit == self.permit:
            return out
        self.correction_grant = None
        self.permit, self.granted = permit, False
        if permit != "always":
            self.park()
            self.granted_turns.clear()
            self.authorized.clear()
            self.next_source = None
        if permit == "always" and self.held:
            out.append(dict(type="held_dropped", id=self.held["id"], reason="replaced"))
            self.held = None
        if permit != "always" and (self.reply or self.session.generating) and not self.cancelled:
            out.extend(self.cancel("speak_withdrawn"))

        return out

    def grant_offer(self, held_id):
        """Return all closed offers and a rejection reason, if any."""
        now = self.clock()
        out = []
        if self.held and now - self.held["at"] >= self.held_ttl:
            out.append(self.drop_hold("stale"))
        if self.held and held_id in (None, self.held["id"]):
            out.append(dict(type="held_dropped", id=self.held["id"], reason="granted"))
            self.grant()
            return out, None
        for key, offer in list(self.result_holds.items()):
            if offer["id"] == held_id or (held_id is None and offer["utterance_id"] == self.utterance_id):
                del self.result_holds[key]
                if now - offer["at"] >= self.held_ttl:
                    self.discard(key)
                    out.append(dict(type="held_dropped", id=offer["id"], reason="stale"))
                    continue
                self.authorized[key] = now + self.policy.result_authorization_s
                out.append(dict(type="held_dropped", id=offer["id"], reason="granted"))
                return out, None
        return out, "stale_held" if held_id is not None or out else "not_needed"

    def grant(self) -> None:
        """Let the model give one reply now (the held one, or an answer to what it
        heard). Ends when that reply ends, or lapses after grant_ttl."""
        if self.permit == "always":
            return
        self.grant_uid = self.held["utterance_id"] if self.held else self.utterance_id
        self.granted, self.granted_at = True, self.clock()
        if self.grant_uid:
            self._remember(self.granted_turns, self.grant_uid, self.granted_at)
        self.held = None
        self.session.expect_reply()

    def queued(self) -> float:
        """Seconds of reply audio the listener has not heard yet."""
        return max(0.0, self.play_until - self.clock())

    def supervise(self, *, delegate: str | None = None, quiet: bool | None = None, utterance_id=None) -> None:
        """A decision from the supervisor (the second model reading the
        transcript): send this request to the backend, and/or enter or leave
        quiet mode."""
        if (delegate and len(self.wanted) < self.policy.queue_limit and delegate not in self.pending.values()
                and all(w.query != delegate for w in self.wanted)):
            self.wanted.append(Wanted(None, delegate, utterance_id or self.utterance_id, self.clock() + self.wanted_ttl,
                                      ttl=self.wanted_ttl))
        if quiet is not None and quiet != self.quiet:
            self.quiet = quiet
            if not quiet:
                self.session.expect_reply()

    def _enqueue_events(self):
        # A slow receipt can cross a deadline. Check coverage and expiry
        # when the caller drains events after acknowledging the enqueue.
        yield from self.expire()

    def enqueue_handover(self, key, query, uid, deadline, *, ttl=None, unless_replied=False, after=None):
        """Queue once per command. Distinct commands may repeat a query."""
        if after is not None and after not in self.reply_order:
            return "invalid_command", []
        if any(w.id == key for w in self.wanted):
            return "queued", []
        if len(self.wanted) >= self.policy.queue_limit:
            return "queue_full", []
        self.wanted.append(Wanted(key, query[:1000], uid, deadline, unless_replied, after, self.wanted_ttl if ttl is None else ttl))
        return "queued", self._enqueue_events()

    def enqueue_injection(self, key, query, content, status, uid, deadline, *, call=None, correction=None, after=None):
        if after is not None and after not in self.reply_order:
            return "invalid_command", []
        if not isinstance(content, str) or not content.strip():
            return "invalid_command", []
        if self.mute:
            return "muted", []
        if call is not None and (not isinstance(call, str) or call not in self.pending):
            return "unknown_call", []
        if correction is not None and (not isinstance(correction, str) or not correction or not uid):
            return "invalid_command", []
        if not self.inject(key, query[:1000], content[:700], status, uid, deadline, call, correction):
            return "queue_full", []
        return "queued", self._enqueue_events()

    def request_grant(self, held_id):
        if self.mute or self.quiet:
            return ("muted" if self.mute else "quiet"), []
        if self.permit == "always":
            return "not_needed", []
        events, reason = self.grant_offer(held_id)
        return reason or "applied", events

    def speech_settings(self):
        return self.permit, self.mute, self.quiet

    def change_quiet(self, on):
        changed = self.quiet != on
        self.supervise(quiet=on)
        return changed, []

    def change_mute(self, on):
        changed = self.mute != on
        return changed, self.set_mute(on)

    def change_permissions(self, permit, mute):
        changed = self.permit != permit or mute != self.mute
        events = self.set_mute(mute) if mute != self.mute else []
        return changed, events + self.set_permit(permit)

    def accept_result(self, task_id, query, content, status="ok"):
        if task_id not in self.pending:
            return "ignored", []
        self.offer(task_id, query, content, status)
        return "applied", []

    def accept_output(self, task_id, decode):
        """Decode only live calls, after dispatch on the conversation queue."""
        query = self.pending.get(task_id)
        if query is None:
            return None, []
        content, status = decode()
        self.offer(task_id, query, content, status)
        return (content, status), []

    def stop_reply(self):
        if self.reply or self.queued() or self.session.generating:
            return "applied", self.cancel()
        return "ignored", []

    def cancel_target(self, target, *, command_id=None, call_id=None):
        if self.reply and target == self.reply["reply_id"]:
            return "applied", self.cancel("sage_cancel")
        # Direct callers have no wire receipt cache.
        if command_id is None:
            command_id = target
            call_id = next((k for k, w in self.handovers.items() if w.id == target), target)
        if any(w.id == command_id for w in self.wanted) or "inject:" + command_id in self.injects:
            self.revoke(command_id)
            return "applied", [dict(type="sage.command", id=command_id, status="cancelled")]
        if call_id not in self.pending:
            return "not_queued", []
        handover = self.handovers.pop(call_id, None)
        self._remove_call(call_id)
        self.authorized.pop(call_id, None)
        events = []
        if handover:
            events.append(dict(type="sage.command", id=handover.id, status="cancelled", call_id=call_id))
        return "applied", events

    def offer(self, task_id: str, query: str, content: str, status: str = "ok") -> None:
        uid = self.resolve(task_id)
        if self.full():
            self.authorized.pop(task_id, None)
            return
        self.result_uids[task_id] = uid
        self.ready_at[task_id] = self.clock()
        self.ready.append(ReadyResult(task_id, query, content, status))
        if self.mute:
            self.kept.add(task_id)

    def resolve(self, task_id):
        if task_id in self.handovers:
            ttl = self.handovers.pop(task_id).ttl
            granted = self.granted_turns.get(self.calls.get(task_id))
            now = self.clock()
            if granted is not None and now < granted + ttl + self.policy.call_timeout_s and now < self.deadlines[task_id]:
                self.authorized[task_id] = now + self.policy.result_authorization_s
        return self._remove_call(task_id)

    def _remove_call(self, task_id):
        self.pending.pop(task_id, None)
        self.deadlines.pop(task_id, None)
        return self.calls.pop(task_id, None)

    def full(self):
        # Reserve room for every outstanding answer.
        return len(self.pending) + len(self.ready) + self.session.result_count() >= self.policy.queue_limit

    def park(self):
        self.ready[:0] = self.session.take_results()

    def discard(self, key):
        self.ready[:] = [r for r in self.ready if r.task_id != key]
        self.session.discard_result(key)
        self.kept.discard(key)
        self.ready_at.pop(key, None)
        self.offered.discard(key)
        self.result_uids.pop(key, None)
        self.authorized.pop(key, None)

    def drop_hold(self, reason):
        held, self.held = self.held, None
        return dict(type="held_dropped", id=held["id"], reason=reason)

    def inject(self, key, query, content, status, uid, deadline, call=None, correction_of=None):
        if call is None:
            matches = [k for k, q in self.pending.items() if q == query and (not uid or self.calls[k] == uid)]
            if len(matches) == 1:
                call = matches[0]
        if call and deadline > self.clock() and (not uid or uid == self.utterance_id):
            self.resolve(call)
            if call in self.authorized:
                self.authorized["inject:" + key] = self.authorized.pop(call)
        elif self.full():
            return False
        # Client event ids and backend call ids are independent namespaces.
        task_id = "inject:" + key
        self.ready.append(ReadyResult(task_id, query, content, status))
        self.injects[task_id] = (uid, deadline)
        if self.correction_grant and uid and uid == self.utterance_id:
            granted_uid, rid, until = self.correction_grant
            if uid == granted_uid and correction_of == rid and self.clock() < until:
                self.authorized[task_id] = until
                self.correction_grant = None
        return True

    def revoke(self, target):
        self.wanted = [w for w in self.wanted if w.id != target]
        target = "inject:" + target
        if target in self.injects:
            del self.injects[target]
            self.discard(target)

    def set_mute(self, on):
        self.mute = on
        out = []
        if on:
            if self.reply or self.session.generating or self.queued():
                out.extend(self.cancel("mute"))
            self.park()
            self.granted = False
            self.correction_grant = None
            self.authorized.clear()
            self.granted_turns.clear()
            for offer in self.result_holds.values():
                out.append(dict(type="held_dropped", id=offer["id"], reason="muted"))
            self.result_holds.clear()
            self.next_source = None
            if self.held:
                out.append(self.drop_hold("muted"))
            for key in list(self.injects):
                key = key.removeprefix("inject:")
                self.revoke(key)
                out.append(dict(type="sage.command", id=key, status="cancelled", reason="muted"))
            self.kept.update(r.task_id for r in self.ready)
        return out

    def expire(self):
        out = self.coverage()
        now = self.clock()
        for key, deadline in list(self.deadlines.items()):
            if now >= deadline:
                self.offer(key, self.pending[key], "The agent did not answer.", "error")
        for key, deadline in list(self.authorized.items()):
            if now >= deadline:
                del self.authorized[key]
        if self.held and now - self.held["at"] >= self.held_ttl:
            out.append(self.drop_hold("stale"))
        for key, at in list(self.ready_at.items()):
            if now - at >= self.held_ttl and key not in self.authorized and (
                    key in self.result_holds or self.permit != "always"):
                if offer := self.result_holds.pop(key, None):
                    out.append(dict(type="held_dropped", id=offer["id"], reason="stale"))
                self.discard(key)
        out.extend(self.expire_results(now))
        for w in self.wanted[:]:
            if now >= w.deadline:
                self.wanted.remove(w)
                self.dropped_requests = getattr(self, "dropped_requests", 0) + 1
                if w.id:
                    out.append(dict(type="sage.command", id=w.id, status="expired", reason="timeout"))
        return out

    def expire_results(self, now):
        out = []
        for key, (uid, deadline) in list(self.injects.items()):
            if now >= deadline or (uid and uid != self.utterance_id):
                key = key.removeprefix("inject:")
                self.revoke(key)
                out.append(dict(type="sage.command", id=key, status="expired",
                                reason="timeout" if now >= deadline else "superseded"))
        for key in list(self.kept):
            if self.result_uids.get(key) != self.utterance_id:
                self.discard(key)
        return out

    def coverage(self):
        out = []
        for w in self.wanted[:]:
            uid = w.utterance_id
            if not uid or not w.id:
                continue
            reply = self.latest.get(uid)
            if uid in self.native:
                fields = dict(reason="model_delegated", call_id=self.native[uid])
            elif reply and (w.unless_replied or w.after) and self.reply_order.get(reply["reply_id"], 0) > self.reply_order.get(w.after, 0):
                fields = dict(reason="model_replied", reply_id=reply["reply_id"], text=reply["text"])
            else:
                continue
            self.wanted.remove(w)
            out.append(dict(type="sage.command", id=w.id, utterance_id=uid, status="covered", **fields))
        return out

    def finish(self, reason, cause=None):
        reply, self.reply = self.reply, None
        event = dict(type="sage.reply.done", **reply, reason=reason, last_seq=self.input_seq)
        if cause:
            event["cause"] = cause
        return event

    def step(self, *args, **kwargs) -> list[dict]:
        """One second, run directly (see step_g)."""
        return self.session.drive(self.step_g(*args, **kwargs))

    def _speech(self, unit, out, typed):
        if typed:
            if self.speaking:
                out.append(dict(type="sage.utterance", utterance_id=self.utterance_id, started_seq=self.started_seq, ended_seq=self.input_seq))
            self.speaking = False
            self.utterance_id = f"utt_{self.input_seq}"
            self.next_source = None
            fields = dict(utterance_id=self.utterance_id, started_seq=self.input_seq, source="text")
            out.extend([dict(type="sage.utterance", **fields), dict(type="sage.utterance", ended_seq=self.input_seq, **fields)])
            return
        if unit.user_speaking and not self.speaking:
            self.utterance_id = f"utt_{self.input_seq}"
            self.started_seq = self.input_seq
            out.append(dict(type="sage.utterance", utterance_id=self.utterance_id, started_seq=self.started_seq))
            self.next_source = None
        elif self.speaking and not unit.user_speaking:
            out.append(dict(type="sage.utterance", utterance_id=self.utterance_id, started_seq=self.started_seq, ended_seq=self.input_seq))
        self.speaking = unit.user_speaking

    def _admitted(self, unit, allowed, now, out):
        admitted = []
        for key in unit.released:
            if offer := self.result_holds.pop(key, None):
                out.append(dict(type="held_dropped", id=offer["id"], reason="granted"))
            self.kept.discard(key)
            self.ready_at.pop(key, None)
            self.offered.discard(key)
            self.authorized.pop(key, None)
            if key in self.injects:
                uid, _ = self.injects.pop(key)
                key = key.removeprefix("inject:")
                out.append(dict(type="sage.command", id=key, status="admitted"))
                source = dict(kind="inject", command_id=key)
            else:
                uid = self.result_uids.pop(key, None)
                source = dict(kind="result", call_id=key)
            admitted.append(dict(kind=source["kind"], id=key))
            self.next_source = (source, uid or self.utterance_id)
            if not allowed:
                self.grant_uid = uid
                self.granted, self.granted_at = True, now
        return admitted

    def _hold(self, unit, blocked, out):
        if self.held and self.held["utterance_id"] != self.utterance_id and self.immediate_holds:
            out.append(self.drop_hold("replaced"))
        wants = unit.forced == "listen" and (unit.scores or {}).get("speak", -1e9) > (unit.scores or {}).get("listen", 0)
        if self.may_speak() or blocked:
            return

        def offer(uid, call_id=None):
            now = self.clock()
            at = self.ready_at[call_id] if call_id else now
            remaining = round((at + self.held_ttl - now) * 1000)
            if remaining <= 0:
                return None
            held = dict(id=self.new_hold_id(), at=at, utterance_id=uid)
            source = dict(kind="result", call_id=call_id) if call_id else dict(kind="model")
            out.append(dict(type="held", id=held["id"], utterance_id=uid, held_seq=self.input_seq,
                            expires_ms=remaining, **source))
            return held

        for result in self.ready:
            key = result.task_id
            if key in self.authorized:
                continue
            if key in self.injects:
                wants = True
            elif key not in self.offered:
                if held := offer(self.result_uids[key], key):
                    self.result_holds[key] = held
                    self.offered.add(key)
        if wants and not self.held:
            self.held = offer(self.utterance_id)

    def _request(self, unit, rid, now, out, w):
        if w:
            self.wanted.remove(w)
        else:
            self.wanted[:] = [want for want in self.wanted if want.id or want.query != unit.query]
        uid = w.utterance_id if w else self.reply["utterance_id"] if self.reply else self.utterance_id
        if (not w or not w.id) and unit.query in self.pending.values():
            return
        if not w and self.native.get(uid) in self.pending:
            return
        task_id = self.new_id()
        if len(self.pending) >= self.max_pending or self.full():
            self.offer(task_id, unit.query, "Too many requests are waiting; please wait a moment.", "error")
        else:
            self.calls[task_id] = uid or self.utterance_id
            self.pending[task_id] = unit.query
            self.deadlines[task_id] = now + self.policy.call_timeout_s
            meta = dict(origin="handover" if w else "model", utterance_id=uid)
            if rid:
                meta["reply_id"] = rid
            if w and w.id:
                self.handovers[task_id] = w
                meta["command_id"] = w.id
                out.append(dict(type="sage.command", id=w.id, status="applied", call_id=task_id, utterance_id=uid))
            if uid and (not w or w.id):
                self._remember(self.native, uid, task_id)
                out.extend(self.coverage())
            if self.granted and not w:
                self.authorized[task_id] = now + self.policy.result_authorization_s
                self.granted = False
            out.append(dict(type="request", task_id=task_id, query=unit.query, by="supervisor" if w else "model", sage=meta))

    def step_g(self, samples: np.ndarray, *, frames=(), text: str | None = None, seq=None, levels=None, waited: float = 0.0, hold: bool = False):
        """One second in -> messages out, in sending order. An "audio" message
        carries its samples under "samples" (float32, 24 kHz); a "request"
        message asks the caller to query the backend."""
        session = self.session
        if hold:
            # Context seeding is not an input second or an admission opportunity.
            self.park()
            yield from session.step_g(samples, frames=frames, results=[], text=text, hold=True, ask=None)
            self.units += 1
            return []
        self.input_seq += 1
        now = self.clock()
        playing = self.reported_playing
        tail_playing = playing
        if playing is None:
            playing = self.play_until > 0 and now < self.play_until + self.policy.playback_grace_s
        out = self.expire()
        if self.granted and now - self.granted_at > self.grant_ttl and not self.session.generating:
            self.granted = False
        if self.held and self.held["utterance_id"] != self.utterance_id:
            out.append(self.drop_hold("replaced"))
        cancel, self.cancelled = self.cancelled, False
        blocked = self.quiet or self.mute or cancel
        idle = not self.session.generating and not blocked
        allowed = self.may_speak()
        if blocked or not allowed:
            self.park()
        results = []
        if not blocked and self.queued() <= self.result_playback_slack:
            waiting, self.ready = self.ready, []
            for result in waiting:
                key = result.task_id
                eligible = (self.permit == "always" or key in self.authorized or
                            (allowed and (key in self.injects or self.result_uids.get(key) == self.grant_uid)))
                (results if eligible else self.ready).append(result)
        asked = None
        # Direct suite requests have no command id. Wire commands wait for results.
        busy_with_result = bool(results) or bool(session.result_count())
        if (idle and self.wanted and not (self.wanted[0].id and busy_with_result)
                and len(self.pending) < self.max_pending and not self.full()):
            candidate = self.wanted[0]
            if candidate.id or allowed:  # direct requests need permission
                asked = candidate
        silent = self.mute or (not cancel and not asked and (self.quiet or not allowed) and not self.session.generating)
        options = {}
        if not allowed and results:
            options["allow_result"] = True
        if self.injects or self.kept:
            # Revoke scoped results before even a forced release on speech onset.
            def before_release(speaking):
                onset = text is not None or (speaking and not self.speaking)
                at = self.clock()
                stale = {k for k, (uid, deadline) in self.injects.items() if deadline <= at or (uid and onset)}
                if onset:
                    stale.update(self.kept)
                results[:] = [r for r in results if r.task_id not in stale]
                for key in stale:
                    self.discard(key)
            options["before_release"] = before_release
        if self.granted and not self.session.generating and not silent and not asked:
            options["reply_now"] = True              # a grant: the model answers at its next free second
        # Reject echo before the engine can interrupt generation or mark
        # a new speaker. Preserve the original mic levels in cut evidence.
        if callable(levels):
            levels = levels(playing)
        if playing and levels is not None and "near_end" in levels:
            options["near_end"] = levels["near_end"]
        residual = options.get("near_end") is False
        if residual:
            samples = np.zeros_like(samples)
        unit = yield from session.step_g(samples, frames=frames, results=results, text=text, playing=playing,
                                         hold=silent, ask=asked.query if asked else None, interrupt=cancel, **options)
        self._speech(unit, out, text is not None)
        admitted = self._admitted(unit, allowed, now, out)
        out.extend(self.expire_results(self.clock()))
        self._hold(unit, blocked, out)
        barged = unit.forced == "barge-in"
        self.units += 1
        rms = float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float32) ** 2)))
        loud = rms > self.tail_interrupt_rms
        gate = unit.gate or {}
        if levels is None:
            levels = dict(raw_rms=round(rms, 6), clean_rms=round(rms, 6), aec=False)
        evidence = dict(**levels, **self.playout_evidence, speech_probability=gate.get("probability", 0),
                        plain_probability=gate.get("plain_probability", 0), plain_ms=gate.get("plain_ms", 0),
                        playing=bool(playing), playing_source="report" if self.reported_playing is not None else "estimate",
                        echo_guard=bool(residual or gate.get("echo")))
        if tail_playing is None:
            tail_playing = self.queued() > self.policy.tail_queued_s
        remaining = self.reported_remaining if self.reported_remaining is not None else self.queued()
        # A voice can start in the final generation step, too late to meet
        # the engine's duration threshold. Count the unsent final audio
        # before deciding how much playback a cut would save.
        closing = (self.reply is not None and unit.action == "speak" and unit.end_of_turn
                   and unit.speech_done and options.get("near_end") is True
                   and evidence["plain_probability"] >= self.policy.tail_closing_probability)
        if closing and unit.audio is not None:
            remaining += unit.audio.size / 24000
        clear = not levels.get("aec") or float(levels.get("clean_rms") or 0) >= self.tail_min_clean
        # A sustained interruption may already have overlapped most of
        # the tail by the time this second is evaluated. Count that overlap
        # only for strong double talk with confirmed playback still pending.
        if (self.reported_remaining and unit.action == "listen" and options.get("near_end") is True
                and evidence["plain_probability"] >= self.policy.tail_overlap_probability
                and evidence["plain_ms"] >= self.policy.tail_overlap_ms
                and (levels.get("clean_rms") or 0) >= self.policy.tail_overlap_rms):
            remaining += evidence["plain_ms"] / 1000
        over_tail = (self.tail_interrupt and not residual and (unit.action == "listen" or closing) and clear
                     and tail_playing and unit.user_speaking and loud and remaining > self.tail_min_remaining)
        if unit.interrupted or over_tail or cancel:
            # The listener talked over the reply: drop what is queued and what is still to come.
            if over_tail:
                session.cut_speech()
                unit.audio = None
                if closing:
                    # Do not open a new reply for the discarded final chunk.
                    unit.action, unit.text = "listen", ""
            if not self.interrupt_sent:
                reason = "model gave way" if unit.interrupted else "talked over the end of a reply"
                if barged:
                    reason = "you started talking"
                out.append(self.interrupt("cancelled by the client" if cancel else reason))
            if self.reply:
                cause = ("response_cancel" if cancel else "barge_in" if barged else
                         "model_gave_way" if unit.interrupted else "talked_over_tail")
                done = self.finish("cancelled" if cancel else "interrupted", cause)
                if not cancel:
                    done["evidence"] = evidence
                out.append(done)
            if not cancel:
                self.granted = False
        self.interrupt_sent = False
        shown = unit.text
        if self.camera and shown and self.turn_text and not self.turn_text[-1].isspace() and self.turn_text[-1] not in OPENERS and shown[0].isalnum():
            shown = " " + shown                # with camera frames this model drops the space between seconds; display only
        self.turn_text = "" if (unit.end_of_turn or unit.action != "speak") else self.turn_text + shown
        if unit.action == "speak":
            if not self.reply:
                source, uid = self.next_source or (dict(kind="model"), self.utterance_id)
                self.next_source = None
                rid = f"item_{self.input_seq}"
                self.reply = dict(reply_id=rid, utterance_id=uid, source=source, text="")
                if self.granted and source["kind"] == "model" and uid:
                    self._remember(self.granted_turns, uid, self.granted_at)
                self._remember(self.latest, uid, self.reply)
                self._remember(self.reply_order, rid, self.input_seq)
            self.reply["text"] += shown
        if unit.action in ("speak", "listen"):
            self.next_source = None
        rid = self.reply["reply_id"] if self.reply else None
        out.append(dict(type="unit", input_seq=self.input_seq, utterance_id=self.utterance_id, reply_id=rid, admitted=admitted, n=unit.index, action=unit.action, text=shown, end_of_turn=unit.end_of_turn, speech_done=unit.speech_done,
                        user_speaking=unit.user_speaking, shown=unit.released, frames=unit.frames, compute=unit.seconds, waited=round(waited, 3),
                        context_tokens=unit.context_tokens, forgotten_tokens=unit.forgotten_tokens, speech_tokens=unit.speech_tokens, scores=unit.scores,
                        gate=unit.gate, evidence=evidence, speech=unit.speech, quiet=self.quiet, forced=unit.forced))
        if unit.audio is not None and unit.audio.size:
            now = self.clock()
            self.play_until = (self.play_until if self.play_until > now else now + self.policy.playback_lead_s) + unit.audio.size / 24000
            out.append(dict(type="audio", reply_id=rid, epoch=self.epoch, seconds=round(unit.audio.size / 24000, 3), samples=unit.audio))
        if unit.query:
            # Consume the exact request sent to the model before expiring other wants.
            self._request(unit, rid, self.clock(), out, asked if unit.forced == "delegate" else None)
        out.extend(self.expire())
        if self.reply and (unit.end_of_turn or unit.action != "speak") and unit.speech_done:
            if self.granted and self.reply["source"]["kind"] == "model":
                self.correction_grant = (self.reply["utterance_id"], self.reply["reply_id"], self.clock() + self.policy.correction_grant_s)
            out.append(self.finish("completed"))
            self.granted = False
        return out
