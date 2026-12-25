"""Client event projection and timed transcript alignment."""
import base64

import numpy as np

from ._contract import events as wire


def project_events(event):
    """Yield every client record, including all results admitted in one unit."""
    kind = event["type"]
    if kind == wire.RESPONSE_OUTPUT_AUDIO_DELTA:
        yield dict(type="audio", reply_id=event["item_id"],
                   pcm=np.frombuffer(base64.b64decode(event["delta"]), "<i2"))
    elif kind == wire.RESPONSE_OUTPUT_AUDIO_TRANSCRIPT_DELTA:
        yield dict(type="transcript", reply_id=event["item_id"], delta=event["delta"])
    elif kind == wire.RESPONSE_FUNCTION_CALL_ARGUMENTS_DONE:
        yield dict(type="call", call_id=event["call_id"], query=wire.call_request(event))
    elif kind == wire.SAGE_UNIT:
        if event.get("reply_id"):
            for source in event.get("admitted", []):
                if source["kind"] == "result":
                    yield dict(type="result", reply_id=event["reply_id"], call_id=source["id"])
        if event.get("client_samples"):
            unit = dict(type="unit", client_samples=event["client_samples"])
            if (event.get("evidence") or {}).get("warmup"):
                unit["warmup"] = True
            yield unit
    elif kind == wire.SAGE_UTTERANCE:
        yield dict(event, type="utterance_end" if "ended_seq" in event else "utterance_start")
    elif kind == wire.ERROR:
        raise RuntimeError(event)
    elif kind in _KINDS:
        yield dict(event, type=_KINDS[kind])


_KINDS = {wire.SAGE_REPLY_DONE: "done", wire.SAGE_REPLY_HELD: "held", wire.SAGE_REPLY_DROPPED: "dropped",
          wire.OUTPUT_AUDIO_BUFFER_CLEARED: "cleared", "assist.decision": "decision", "assist.error": "error"}


class TranscriptMatcher:
    """Match line midpoints at utterance end, or overlaps at both boundaries.

    Seconds the server protected while a client canceller warmed up are reply
    playback, not the listener. A line that lies mostly inside them is never
    matched. `warm(line)` tells an integrator which pending lines to discard,
    and `dropped` collects the ones this matcher refused.
    """
    WARM_SPANS = 120  # protected seconds remembered

    def __init__(self, rate=24000, *, replay=False, overlap=False):
        self.protected = []
        self.dropped = []
        self.overlap = overlap
        self.replay = replay
        self.rate = rate
        self.consumed = 0 if replay else None
        self.start = 0

    def observe(self, event, lines):
        kind = event["type"]
        span = event.get("client_samples")
        if kind in (wire.SAGE_UNIT, "unit") and span:
            self.consumed = span[1]
            if event.get("warmup") or (event.get("evidence") or {}).get("warmup"):
                self.protected = (self.protected + [tuple(span)])[-self.WARM_SPANS:]
        if kind not in (wire.SAGE_UTTERANCE, "utterance_start", "utterance_end"):
            return []
        boundary = span[0] if span else self.consumed
        ending = "ended_seq" in event or kind == "utterance_end"
        if not ending:
            self.start = boundary or 0
            if span:
                self.consumed = span[1]
            if not self.overlap:
                return []
            boundary = None
        if not self.replay and event.get("source") == "text":
            return []
        if self.overlap and span:
            # Short clips can fall entirely within a boundary unit.
            boundary = span[1]
        if boundary is None:
            # Legacy transports with no capture clock report one second per unit.
            self.start = (event["started_seq"] - 1) * self.rate
            boundary = event.get("ended_seq", event["started_seq"]) * self.rate

        if self.overlap:
            def overlaps(line):
                if self.warm(line):
                    if line not in self.dropped:
                        self.dropped.append(line)
                    return False
                start, end = line["start"] * self.rate, line["end"] * self.rate
                # The end event reports the first non-speaking unit. A clip
                # starting there and continuing into the next unit has no
                # overlap with detected speech. Leave it for the next onset.
                if ending and span and start >= span[0] and end > boundary:
                    return False
                return start < boundary and end > self.start

            return [line for line in lines if overlaps(line)]

        def midpoint(line):
            return (line["start"] + line["end"]) * self.rate / 2

        matched = (line for line in lines if self.start <= midpoint(line) < boundary and not self.warm(line))
        if self.replay:
            return sorted(matched, key=lambda line: (midpoint(line), line["text"]))
        return sorted(matched, key=midpoint)

    def warm(self, line) -> bool:
        """Whether at least half of a line's audio fell in warm-up seconds."""
        start, end = line["start"] * self.rate, line["end"] * self.rate
        inside = sum(max(0, min(end, b) - max(start, a)) for a, b in self.protected)
        return inside > 0 and inside >= (end - start) / 2
