"""Offline English speech scoring. Times are relative to the first reply sample."""
from bisect import bisect_right
import math
import re

import numpy as np
from scipy.signal import resample_poly

from sage_bench.speech import RATE


def windows(audio, seconds=15):
    """Partition without padding or overlap, preferring quiet 20 ms frames."""
    width = round(seconds * RATE)
    if width < RATE:
        raise ValueError("Window must be at least one second")
    frame = RATE // 50
    radius = min(RATE, width // 5)
    start = 0
    while start + width + radius < len(audio):
        target = start + width
        candidates = range(target - radius, target + radius + 1, frame)

        def cost(i):
            x = audio[i-frame//2:i+frame//2].astype(float)
            return x @ x, abs(i-target)

        cut = min(candidates, key=cost)
        yield start, cut
        start = cut
    if start < len(audio):
        yield start, len(audio)


_SMALL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
          "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_UNITS = dict(kg="kilograms", km="kilometers", cm="centimeters", mm="millimeters",
              ml="milliliters", hz="hertz", mhz="megahertz", ms="milliseconds")


def cardinal(n):
    if n < 20:
        return [_SMALL[n]]
    if n < 100:
        return [_TENS[n//10]] + (cardinal(n % 10) if n % 10 else [])
    for scale, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= scale:
            q, r = divmod(n, scale)
            return cardinal(q) + [name] + (cardinal(r) if r else [])


def indexed_tokens(text):
    """Keep original character endpoints through normalization and expansion."""
    chars, ends = [], []
    commas = {m.start() for m in re.finditer(r"(?<=\d),(?=\d{3}\b)", text)}
    for i, char in enumerate(text):
        if i in commas or char in "’'":
            continue
        part = " percent " if char == "%" else char.casefold()
        chars.extend(part)
        ends.extend([i+1] * len(part))
    for match in re.finditer(r"\d+(?:\.\d+)?|[^\W\d_]+", "".join(chars)):
        token = match.group()
        words = []
        if token[0].isdigit():
            integer, _, decimal = token.partition(".")
            words.extend(cardinal(int(integer)))
            if decimal:
                words.append("point")
                words.extend(_SMALL[int(d)] for d in decimal)
        else:
            words.append(_UNITS.get(token, token))
        for word in words:
            yield word, ends[match.end()-1]


def tokens(text):
    return [w for w, _ in indexed_tokens(text)]


def normalize(text):
    return [w for w, _ in simplify([(w, 0) for w in tokens(text)])]


def simplify(timed):
    # Accept both "one hundred and two" and "one hundred two".
    numbers = set(_SMALL + _TENS)
    scales = {"hundred", "thousand", "million", "billion"}
    result = []
    for i, (w, t) in enumerate(timed):
        following = timed[i+1][0] if i+1 < len(timed) else None
        if w == "and" and i and timed[i-1][0] in scales and following in numbers:
            continue
        if w in ("nineteen", "twenty") and following in _TENS[2:] + _SMALL[10:]:
            result.extend((part, t) for part in cardinal(1900 if w == "nineteen" else 2000))
        else:
            result.append((w, t))
    return result


def align(text, heard):
    """Minimum edit path. A free join consumes multiple adjacent text tokens
    only opposite the corresponding heard word. Store one byte per cell.
    """
    path = [bytearray([2] * (len(heard)+1))]
    prev = list(range(len(heard)+1))
    history = {0: prev}
    for i, word in enumerate(text, 1):
        row = bytearray([1])
        costs = [i]
        joins = {''.join(text[i-k:i]): k for k in range(2, min(i, 4)+1)}
        for j, other in enumerate(heard, 1):
            diag = prev[j-1] + (word != other)
            best = min(diag, prev[j]+1, costs[-1]+1)
            op = 0 if diag == best else 1 if prev[j]+1 == best else 2
            k = joins.get(other)
            if k and history[i-k][j-1] < best:
                best, op = history[i-k][j-1], k+1
            costs.append(best)
            row.append(op)
        path.append(row)
        history[i] = prev = costs
        history.pop(i-4, None)

    i, j = len(text), len(heard)
    edits = []
    while i or j:
        op = path[i][j]
        n = op-1 if op > 2 else int(op != 2)
        edits.append(("".join(text[i-n:i]), heard[j-1] if op != 1 else ""))
        i -= n
        j -= op != 1
    return edits[::-1]


def score(text, timed, duration, positions=(), cuts=()):
    """timed is a list of (normalized heard word, start second) pairs."""
    reference = simplify(list(indexed_tokens(text)))
    path = align([w for w, _ in reference], [w for w, _ in timed])
    anchors = [i for i, (_, b) in enumerate(path) if b]
    # Spread missing text through the interval between known timestamps.
    times = np.interp(range(len(path)), [-1, *anchors, len(path)],
                      [0, *(t for _, t in timed), duration]).tolist()
    buckets = [dict(start=i*10, seconds=min(10, duration-i*10), words=0, errors=0,
                    slips=0, derails=0) for i in range(max(1, math.ceil(duration/10)))]

    def bucket(t):
        return buckets[min(int(t//10), len(buckets)-1)]

    metrics = [dict(start=a/RATE, end=b/RATE, words=0, errors=0) for a, b in cuts]
    starts = [m["start"] for m in metrics]
    spans = []
    alignment = []
    cursor = 0
    for i, (a, b) in enumerate(path):
        rows = [bucket(times[i])]
        if metrics:
            rows.append(metrics[bisect_right(starts, times[i])-1])
        for row in rows:
            row["words"] += bool(a)
            row["errors"] += a != b
        # A free join can consume several normalized words.
        remaining = len(a)
        while remaining:
            remaining -= len(reference[cursor][0])
            cursor += 1
        if a == b:
            alignment.append([times[i], reference[cursor-1][1]])
            continue
        if not i or path[i-1][0] == path[i-1][1]:
            spans.append(dict(start=times[i], text=[], heard=[]))
        span = spans[-1]
        if a:
            span["text"].append(a)
        if b:
            span["heard"].append(b)
        end = i+1 == len(path)
        if end or path[i+1][0] == path[i+1][1]:
            span["end"] = duration if end else times[i+1]
            long = max(len(span["text"]), len(span["heard"])) > 8
            kind = "derail" if end or long or span["end"]-span["start"] >= 10 else "slip"
            span["kind"] = kind
            span["speech_position"] = next((p for t, p in reversed(positions) if t <= span["start"]), None)
            bucket(span["start"])[kind+"s"] += 1
    totals = {key: sum(b[key] for b in buckets) for key in ("words", "errors", "slips", "derails")}
    for row in [*buckets, *metrics, totals]:
        row["wer"] = row["errors"]/row["words"] if row["words"] else None
    return dict(**totals, seconds=duration, spans=spans, buckets=buckets, alignment=alignment,
                window_metrics=metrics)


def transcribe(audio, text, model, seconds=15, positions=()):
    raw, cuts = [], []
    for lo, hi in windows(audio, seconds):
        cuts.append([lo, hi])
        samples = resample_poly(audio[lo:hi].astype(np.float32)/32768, 2, 3)
        segments, _ = model.transcribe(samples, language="en", temperature=0,
                                       condition_on_previous_text=False, vad_filter=True,
                                       word_timestamps=True)
        for seg in segments:
            for word in seg.words:
                t = min((hi-1)/RATE, lo/RATE + max(0, word.start))
                raw.append((word.word, t))
    timed = simplify([(w, t) for token, t in raw for w in tokens(token)])
    return dict(text=text, windows=cuts, stt_words=list(map(list, raw)),
                heard=list(map(list, timed)), **score(text, timed, len(audio)/RATE, positions, cuts))
