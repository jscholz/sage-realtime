"""Delegated results on their way back into the conversation.

A result that is ready is not necessarily a result that should be shown to the
model this very second. Measured on the original (2026-12-19, 14-minute run):
a result that arrives while the user is in the middle of the next question is
injected immediately, the model then answers the new question — and never
speaks the delegated result (0 of 14). The "quiet" policy holds a ready result
until the user is not speaking and no reply is in progress, so it is the most
recent thing the model has seen when it next decides what to do.

The envelope is the one the model was trained on:
    <|im_start|>tool\n{"type":"delegate_result","task_id":...,"status":...,"query":...,"content":...}<|im_end|>
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


# Training wraps a result as <|im_start|>tool\n{json}<|im_end|>\n before the next <unit>
# (sft/voice_collator.py:327-329); the released demo leaves the final newline out. Measured on the
# suite (19 Dec, 12 cases, with and without the supervisor): same answers either way, results spoken
# about 0.2 s later with the newline. So the demo's form stays the default.
ENVELOPE_END = "<|im_end|>"


def tool_envelope(task_id: str, query: str, content: str, status: str = "ok") -> str:
    payload = dict(type="delegate_result", task_id=task_id, status=status, query=query, content=content)
    return "<|im_start|>tool\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ENVELOPE_END


@dataclass
class ReadyResult:
    task_id: str
    query: str
    content: str
    status: str = "ok"
    ready_unit: int | None = None
    envelope: str = ""           # a ready-made envelope, when the caller already has one

    def text(self) -> str:
        return self.envelope or tool_envelope(self.task_id, self.query, self.content, self.status)


@dataclass
class ResultInbox:
    """policy:
      immediate   hand a result over the moment it is ready (the original)
      quiet       wait until the user is not speaking and no reply is in progress
      after-reply as quiet, and also wait until the model has finished answering
                  whatever the user said last (or 3 quiet seconds have passed
                  since the user last spoke) — so a result never competes with
                  an unanswered question for the model's next turn
    """
    policy: str = "after-reply"
    max_hold_units: int = 20         # never sit on a result longer than this
    settle_units: int = 3
    ready: list[ReadyResult] = field(default_factory=list)
    log: list[dict] = field(default_factory=list)
    last_speech_unit: int = -10      # last second in which the user was speaking
    last_reply_end_unit: int = -10   # last second in which a reply of the model finished

    def put(self, result: ReadyResult) -> None:
        self.ready.append(result)

    def observe(self, unit: int, *, user_speaking: bool, reply_finished: bool) -> None:
        """Tell the inbox what happened in a unit (call once per unit, after acting)."""
        if user_speaking:
            self.last_speech_unit = unit
        if reply_finished:
            self.last_reply_end_unit = unit

    def _calm(self, unit: int, user_speaking: bool, reply_in_progress: bool) -> bool:
        if user_speaking or reply_in_progress:
            return False
        if self.policy == "quiet":
            return True
        answered = self.last_reply_end_unit > self.last_speech_unit
        return answered or unit - self.last_speech_unit >= self.settle_units

    def release(self, unit: int, *, user_speaking: bool, reply_in_progress: bool) -> list[ReadyResult]:
        """Results to hand to the model before this unit's input."""
        if not self.ready:
            return []
        out = []
        for r in list(self.ready):
            if r.ready_unit is None:
                r.ready_unit = unit
            held = unit - r.ready_unit
            if self.policy == "immediate" or held >= self.max_hold_units or self._calm(unit, user_speaking, reply_in_progress):
                out.append(r)
                self.ready.remove(r)
                self.log.append(dict(task_id=r.task_id, ready_unit=r.ready_unit, released_unit=unit, held_units=held,
                                     forced=self.policy != "immediate" and held >= self.max_hold_units))
                if self.policy != "immediate":
                    break            # one at a time: let the model speak it before the next
        return out
