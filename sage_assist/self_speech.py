"""Match microphone transcription against overlapping, rendered reply units."""
import re
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import groupby


OPENERS = set("so okay well and but hey yes no".split())
STOPWORDS = set("""
    a an the and or but at by for from in of on to with as if so that this these those
    i me my we our you your he she it they them is am are was were be been do does did
    have has had can could would will should what when where how there here then
""".split())


def _word(token):
    return re.sub(r"[^\w]", "", token.casefold())


def _stem(word):
    base = re.sub(r"(?:ing|ed|es|s)$", "", word).removesuffix("e")
    return base if len(base) >= 4 else word


def _phonetic(word):
    word = word.replace("ph", "f").replace("ck", "k")
    return word[:1] + re.sub(r"[aeiouywh]", "", word[1:])


@lru_cache(maxsize=4096)
def _matches(word, other):
    if word == other:
        return True
    if min(len(word), len(other)) < 3:
        return False
    if _stem(word) == _stem(other):
        return True
    similarity = SequenceMatcher(None, word, other).ratio()
    return similarity >= .78 or (similarity >= .65 and min(len(word), len(other)) >= 4
                                 and _phonetic(word) == _phonetic(other))


def _bridge(words, reply, start, i, j):
    # One missing, inserted or substituted word between matching anchors.
    for skip_word, skip_reply in ((0, 1), (1, 0), (1, 1)):
        right = i + skip_word
        k, m = right, j + skip_reply
        while k < len(words) and m < len(reply) and _matches(words[k], reply[m]):
            k += 1
            m += 1
        if k == right:
            continue
        # Preserve interruptions between independently matching phrases.
        if skip_word and not skip_reply and words[i] in {"wait", "stop", "no"}:
            continue
        if skip_word and not skip_reply and i - start >= 2 and k - right >= 2:
            continue
        anchors = words[start:i] + words[right:k]
        content = sum(w not in STOPWORDS for w in anchors)
        if content >= 2 or (content and len(anchors) >= 3):
            yield start, k, j - (i - start), m


def _echo_runs(words, reply, *, require_prefix=False):
    """Yield half-open transcript and reply spans, retaining alignment across gaps."""
    # Scan consecutive words at each possible relative offset.
    for offset in range(1 - len(words), 1 if require_prefix else len(reply)):
        start = max(0, -offset)
        end = min(len(words), len(reply) - offset)
        for i in range(start, end + 1):
            if i < end:
                word, other = words[i], reply[i + offset]
                if _matches(word, other) and (i > 0 or word not in OPENERS or word == other):
                    continue
                if start < i:
                    yield from _bridge(words, reply, start, i, i + offset)
            if i - start >= 2:
                content = sum(w not in STOPWORDS for w in words[start:i])
                # A shared lead-in can introduce a different noun, as
                # in "I think the opposite" or "is in the bag".
                continuation = (start == 0 and i == len(words) - 1 and i < end
                                and content < 2 and words[i] not in STOPWORDS
                                and words[i - 1] in {"a", "an", "the"})
                if not continuation and (content or i - start >= 3):
                    yield start, i, start + offset, i + offset
            if require_prefix:
                break
            start = i + 1


def _seam_match(word, other, *, anchored):
    if word == other:
        return True
    if word in OPENERS:
        return False
    if anchored:
        # A clipped syllable can lose the vowel distinction or the
        # final stop of a reduced conjunction ("and" pronounced /ən/).
        if word == "in" and other == "and":
            return True
        if (len(word) == 2 and word[1] in "aeiou" and other.endswith("ing") and len(other) >= 5
                and other.startswith(word[0]) and other[1] in "aeiou"):
            return True
    if min(len(word), len(other)) < 3:
        return False
    sound = _phonetic(word)
    return (word.startswith(other) or other.startswith(word)
            or (len(sound) >= 2 and sound == _phonetic(other)))


def _put(mapping, key, value):
    mapping[key] = value
    if len(mapping) > 256:
        del mapping[next(iter(mapping))]


class SelfSpeechFilter:
    def __init__(self, rate=24000):
        self.rate = rate
        self.units = {}
        self.spans = {}
        self.reports = {}
        self.clock = 0
        self.owners = {}
        self.onsets = {}
        self.echo_guard = False

    def note_playback(self, report):
        rid = report["reply_id"]
        old = self.reports.get(rid)
        if old and any(report[k] < old[k] for k in ("at_sample", "played_ms")):
            return
        _put(self.reports, rid, report)

    def observe(self, event):
        rid = event.get("reply_id")
        if event["type"] == "sage.unit":
            seq = event["input_seq"]
            span = event.get("client_samples")
            if span:
                start, end = span[0] / self.rate, span[1] / self.rate
                self.clock = end
            elif event.get("source") in ("text", "filler"):
                start = end = self.clock
            else:
                start, end = seq - 1, seq
            _put(self.spans, seq, (start, end))
            # Echo suppression can mask the onset in the preceding unit.
            # Adjust only when voice fills the first detected unit.
            if self.echo_guard and (event.get("voice_ms") or 0) >= 900:
                _put(self.onsets, seq, start - .6)
            self.echo_guard = (event.get("evidence") or {}).get("echo_guard", False)
            if rid and event.get("action") == "speak":
                if rid not in self.owners:
                    _put(self.owners, rid, event.get("utterance_id"))
                _put(self.units, seq, (rid, end, event.get("text", "")))
        elif event["type"] == "sage.reply.done" and rid and event.get("text"):
            if event.get("utterance_id"):
                _put(self.owners, rid, event["utterance_id"])
            if not any(item[0] == rid for item in self.units.values()):
                seq = event.get("last_seq", 0)
                _put(self.units, seq, (rid, self.spans.get(seq, (0, seq))[1], event["text"]))

    def clean(self, text, start_seq, end_seq, *, removed=None, utterance_id=None):
        """Strip overlapping echo and optionally collect the removed phrases."""
        tokens = [m for m in re.finditer(r"\S+", text) if re.search(r"\w", m.group())]
        words = [_word(m.group()) for m in tokens]
        if len(words) < 3:
            return text
        start = self.spans.get(start_seq, (start_seq-1, start_seq))[0]
        end = self.spans.get(end_seq, (end_seq-1, end_seq))[1]
        latest_start = start
        start = self.onsets.get(start_seq, start)
        replies = {}
        for rid, generated, part in self.units.values():
            if utterance_id is not None and self.owners.get(rid) == utterance_id:
                continue
            replies.setdefault(rid, []).append((generated, part))

        remove = set()
        seams = set()
        for rid, units in replies.items():
            reply, require_prefix, onset_words = self._eligible_reply(
                units, self.reports.get(rid), start, end, latest_start)
            if not reply:
                continue
            for left, right, first, last in _echo_runs(words, reply, require_prefix=require_prefix):
                remove.update(range(left, right))
                if left and first and _seam_match(words[left - 1], reply[first - 1], anchored=True):
                    seams.add(left - 1)
                if right < len(words) and last < len(reply) and _seam_match(words[right], reply[last], anchored=True):
                    seams.add(right)
            if not require_prefix and any(_seam_match(words[0], w, anchored=False) for w in onset_words):
                seams.add(0)

        # Require a distinct continuation. Do not grow a seam recursively
        # or let removing one word turn a short line into a full drop.
        if seams:
            kept = [i for i in range(len(words)) if i not in remove and i not in seams]
            content = [i for i in kept if words[i] not in STOPWORDS]
            if len(kept) >= 2 and content:
                remove.update(i for i in seams if i < kept[-2] and i < content[-1])
        if not remove:
            return text
        if not any(i not in remove and w not in STOPWORDS for i, w in enumerate(words)):
            return ""

        # Slice the original so punctuation, casing and internal spacing survive.
        kept = []
        for echo, indices in groupby(range(len(tokens)), key=remove.__contains__):
            run = list(indices)
            phrase = text[tokens[run[0]].start():tokens[run[-1]].end()]
            if not echo:
                kept.append(phrase)
            elif removed is not None:
                removed.append(phrase)
        return " ".join(kept)

    def _eligible_reply(self, units, report, start, end, latest_start):
        origin = when = units[0][0]
        limit = float("inf")
        require_prefix = False
        trim = False
        if report:
            played = report["played_ms"] / 1000
            at = report["at_sample"] / self.rate
            when = at - played
            if report.get("queued_ms") == 0:
                limit = played
                # If playback finished before the generation timestamp,
                # the clocks disagree. Use the reported span for timing
                # without assuming its text occupied a full second.
                trim = at >= origin
            elif report.get("queued_ms") and at > end and when + 1 > end:
                # Only the beginning of a still-queued answer could have
                # echoed. A shared suffix may be the user's own question.
                require_prefix = True

        # Echo arrives 300-600 ms later, with .5 s of onset tolerance.
        # Any audible unit selects the reply as a whole.
        parts = []
        overlaps = False
        for generated, part in units:
            offset = generated - origin
            duration = min(1., limit - offset)
            if duration <= 0:
                continue
            onset = when + offset
            if onset + duration + .6 >= start - .5 and onset + .3 < end:
                overlaps = True
            parts.append((part, duration, onset))
        if not overlaps:
            return [], False, []

        reply = []
        onset_words = []
        for part, duration, onset in parts:
            words = list(filter(None, map(_word, part.split())))
            # A lone word needs actual playback timing. Approximate its
            # slot within the unit, allowing for echo and onset uncertainty.
            if report:
                for i, word in enumerate(words):
                    begin = onset + i / len(words)
                    finish = onset + min(duration, (i + 1) / len(words))
                    # Common openers need a direct time match.
                    tolerance = 0 if word in OPENERS or word in STOPWORDS else .5
                    if (begin < finish and begin + .3 <= latest_start + tolerance
                            and finish + .6 >= start - tolerance):
                        onset_words.append(word)
            if trim and duration < 1:
                words = [w for i, w in enumerate(words) if i / len(words) < duration]
            reply.extend(words)
        return reply, require_prefix, onset_words
