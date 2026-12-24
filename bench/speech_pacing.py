"""Join unit diagnostics and measure pacing on the reply playback timeline."""
from bisect import bisect_left
import json
from pathlib import Path

from sage_bench.speech import RATE


def fill_trace(directory, session, replies):
    if not directory or not session or Path(session).name != session or session == "..":
        return
    missing = {(rid, u["n"]): u for rid, r in replies.items() for u in r["units"]
               if "n" in u and not u.get("speech")}
    if not missing:
        return
    try:
        with (directory / session / "events.jsonl").open() as trace:
            for line in trace:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:  # possibly still being written
                    continue
                if event.get("type") == "unit" and event.get("speech"):
                    unit = missing.get((event.get("reply_id"), event.get("n")))
                    if unit is not None:
                        unit["speech"] = event["speech"]
    except FileNotFoundError:
        pass


def complete_sum(values):
    items = list(values)
    return sum(items) if items and None not in items else None


def unit_counts(unit):
    records = unit.get("speech") or []
    if isinstance(records, dict):
        records = [records]
    rows = [r.get("condition_rows") for r in records]
    # Each nonempty condition ends with an audio BOS. Tail chunks have no condition.
    unit.update(text_chars=len(unit.get("text") or ""), condition_rows=complete_sum(rows),
                text_tokens=complete_sum(max(0, n-1) if n is not None else None for n in rows),
                speech_tokens=complete_sum(r.get("tokens") for r in records),
                speech_position=records[0].get("speech_position") if records else None,
                stop_reason=records[-1].get("stop_reason") if records else None)
    drops = [r.get("speech_dropped") for r in records]
    unit["speech_dropped"] = complete_sum(drops)
    if drops and all(isinstance(value, bool) for value in drops):
        unit["speech_dropped"] = any(drops)


def pacing(reply):
    units = reply["units"]
    chunks = reply["chunks"]
    duration = reply["seconds"]
    by_unit = [[] for _ in units]
    for c in chunks:
        if c["unit"] >= 0:
            by_unit[c["unit"]].append(c)
    cursor = 0
    for u, audio in zip(units, by_unit):
        unit_counts(u)
        if audio:
            cursor = audio[0]["offset"]/RATE
        seconds = sum(c["samples"] for c in audio)/RATE
        emitted = cursor
        if "at_sample" in u and "origin_sample" in reply:
            emitted = (u["at_sample"] - reply["origin_sample"])/RATE
        u.update(start=cursor, emitted_at=emitted, speech_seconds=seconds,
                 chars_per_second=u["text_chars"]/seconds if seconds else None)
        if audio:
            cursor = (audio[-1]["offset"] + audio[-1]["samples"])/RATE
    for key in ("condition_rows", "text_tokens", "speech_tokens", "speech_dropped"):
        reply[key] = complete_sum(u[key] for u in units)
    reply["speech_position"] = next((u["speech_position"] for u in reversed(units)
                                     if u["speech_position"] is not None), None)
    reply["stop_reason"] = next((u["stop_reason"] for u in reversed(units)
                                 if u["stop_reason"] is not None), None)
    reply["text_chars"] = sum(u["text_chars"] for u in units)
    zero = [u["start"] for u in units if not u["text_chars"] and u["speech_seconds"]]
    reply["zero_text_units"] = len(zero)

    # Spread each unit's characters over its received samples, excluding gaps.
    def interval(lo, hi):
        chars = seconds = 0
        for c in chunks:
            start = c["offset"]/RATE
            overlap = max(0, min(hi, start+c["samples"]/RATE) - max(lo, start))
            seconds += overlap
            if overlap and c["unit"] >= 0:
                chars += overlap * units[c["unit"]]["chars_per_second"]
        for u in units:
            if not u["speech_seconds"] and (lo <= u["start"] < hi or u["start"] == hi == duration):
                chars += u["text_chars"]
        return round(chars, 9), round(seconds, 9)

    def pace(lo, hi):
        chars, seconds = interval(lo, hi)
        return chars/seconds if seconds and units else None

    reply["speech_seconds"] = sum(c["samples"] for c in chunks)/RATE
    reply["chars_per_second"] = pace(0, duration)
    reply["stretches"] = stretches = []
    # Five-second rolling tests, including a partial final clock tick.
    for end in sorted({*range(5, int(duration)+1), duration}):
        if end < 5:
            continue
        chars, seconds = interval(end-5, end)
        if seconds < 5-1e-6:
            continue
        kind = "slow" if chars < 45 else "fast" if chars > 82.5 else None
        if kind:
            if stretches and stretches[-1]["kind"] == kind and stretches[-1]["end"] >= end-5:
                stretches[-1]["end"] = end
            else:
                stretches.append(dict(kind=kind, start=end-5, end=end))

    matches = reply["alignment"]
    times = [t for t, pos in matches]

    def lag(t):
        index = bisect_left(times, t)
        voiced = matches[index-1][1] if index else 0
        # Text arrives as a complete unit, sometimes well ahead of playback.
        emitted = sum(u["text_chars"] for u in units if u["emitted_at"] < t)
        return dict(at=t, emitted_chars=emitted, voiced_chars=voiced,
                    lag_chars=emitted-voiced if units else None)

    curve = reply["lag_curve"] = []
    for window in reply["window_metrics"]:
        point = lag(window["end"])
        if units:
            curve.append(point)
        window.update(chars_per_second=pace(window["start"], window["end"]),
                      lag_chars=point["lag_chars"], voiced_chars=point["voiced_chars"])

    def peak(row, points):
        best = max(points, key=lambda p: p["lag_chars"], default=None)
        rate = reply["chars_per_second"]
        row.update(max_lag_chars=best["lag_chars"] if best else None,
                   max_lag_at=best["at"] if best else None,
                   max_lag_seconds=best["lag_chars"]/rate if best and rate else None)

    peak(reply, curve)
    for b in reply["buckets"]:
        lo = b["start"]
        hi = lo + b["seconds"]
        chars, seconds = interval(lo, hi)
        b.update(chars_per_second=chars/seconds if seconds and units else None,
                 speech_seconds=seconds, zero_text_units=sum(lo <= t < hi for t in zero))
        peak(b, [p for p in curve if lo < p["at"] <= hi])
    for span in reply["spans"]:
        end = span["start"]
        start = max(0, end-10)
        prior = [p["lag_chars"] for p in curve if start < p["at"] < end]
        span.update(prior_chars_per_second=pace(start, end),
                    prior_max_lag_chars=max([*prior, lag(end)["lag_chars"]]) if end and units else None)
