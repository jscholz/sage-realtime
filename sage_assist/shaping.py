"""Shorten an agent's answer to what is worth saying aloud. The full text stays with the integrator."""
import re

_SENTENCE = re.compile(r"(?<=[.!?…])\s+|(?<=[.!?…][\"')\]])\s+|\s*\n+\s*")
_QUESTION = re.compile(r"\?[\"')\]]*$")
# The request itself can ask for a reading, whoever decided to hand it over.
_READING = re.compile(r"\b(read\s+(me|us|it|this|that|them|out|aloud)\b|read\s+\S+(\s+\S+){0,5}?\s+(to\s+(me|us)|aloud|out\s+loud)\b|word[\s-]for[\s-]word|in\s+full\b|"
                      r"the\s+(whole|entire|full)\s+\w+|tell\s+(me|us)\s+(a|the|another)\s+(story|tale|joke)|recite)", re.I)
RESULT_CHARS = 700  # The server cuts a result or an inject at this length, wherever that falls.


def shape(text: str, words: int, note: str = "", *, closing: bool = True, chars: int = RESULT_CHARS) -> tuple[str, str]:
    """Return (spoken, remainder). The spoken part ends at a sentence end within `words` and `chars`; a
    closing question is kept as its last sentence, because the listener is expected to answer it. `note`
    is said where text was left out. `words` 0 means no limit; an answer within the limits is unchanged."""
    text = text.strip()
    if words <= 0 or (len(text.split()) <= words and len(text) <= chars):
        return text, ""
    parts = [part.strip() for part in _SENTENCE.split(text) if part and part.strip()]
    def fits(question):  # A question that would take most of the part is text like any other.
        return len(question.split()) <= words // 2 and len(question) <= chars // 2

    # A text that is read on in further parts keeps its question for the last of them (closing=False).
    last = parts.pop() if closing and len(parts) > 1 and _QUESTION.search(parts[-1]) and fits(parts[-1]) else ""
    tail = ([note] if note else []) + ([last] if last else [])
    budget = max(words - sum(len(part.split()) for part in tail), words // 3)
    room = chars - sum(len(part) + 1 for part in tail)
    kept, used, size = [], 0, 0
    for part in parts:
        if used + len(part.split()) > budget or size + len(part) + 1 > room:
            break
        kept.append(part)
        used, size = used + len(part.split()), size + len(part) + 1
    if not kept:  # One sentence longer than the whole budget: say its beginning.
        first = parts[0].split()
        count = budget
        while count > 1 and len(" ".join(first[:count])) + 2 > room:
            count -= 1
        kept, rest = [" ".join(first[:count]) + "…"], [" ".join(first[count:])] + parts[1:]
    else:
        rest = parts[len(kept):]
    return " ".join(kept + tail), " ".join(rest)


def wants_reading(request: str) -> bool:
    """Whether the words of a request ask for a text to be read or told at length."""
    return bool(_READING.search(request or ""))
