"""Shorten an agent's answer to what is worth saying aloud. The full text stays with the integrator."""
import re

_SENTENCE = re.compile(r"(?<=[.!?…])\s+|(?<=[.!?…][\"')\]])\s+|\s*\n+\s*")
_QUESTION = re.compile(r"\?[\"')\]]*$")


def shape(text: str, words: int, note: str = "") -> tuple[str, str]:
    """Return (spoken, remainder). The spoken part ends at a sentence end within `words`; a closing
    question is kept as its last sentence, because the listener is expected to answer it. `note` is
    said where text was left out. `words` 0 means no limit; an answer within the limit is unchanged."""
    text = text.strip()
    if words <= 0 or len(text.split()) <= words:
        return text, ""
    parts = [part.strip() for part in _SENTENCE.split(text) if part and part.strip()]
    closing = parts.pop() if len(parts) > 1 and _QUESTION.search(parts[-1]) else ""
    budget = max(words - len(closing.split()) - len(note.split()), words // 3)
    kept, used = [], 0
    for part in parts:
        size = len(part.split())
        if used + size > budget:
            break
        kept.append(part)
        used += size
    if not kept:  # One sentence longer than the whole budget: say its beginning.
        first = parts[0].split()
        kept, parts = [" ".join(first[:budget]) + "…"], [" ".join(first[budget:])] + parts[1:]
        rest = parts
    else:
        rest = parts[len(kept):]
    return " ".join(kept + ([note] if note else []) + ([closing] if closing else [])), " ".join(rest)
