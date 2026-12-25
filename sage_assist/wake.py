"""Recognise a name used to address the assistant."""
import re


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _skeleton(word: str) -> str:
    """First letter, then the consonants without h/w/y, doubles collapsed:
    "robin", "robbin" -> "rbn" (speech-to-text respells names)."""
    rest = re.sub(r"[aeiouhwy]", "", word[1:])
    return word[:1] + re.sub(r"(.)\1+", r"\1", rest)


def _near(a: str, b: str) -> bool:
    """Equal, or (for names of 5+ letters) one letter added, missing or changed,
    or the same consonant skeleton."""
    if a == b:
        return True
    if min(len(a), len(b)) < 5:
        return False
    if _skeleton(a) == _skeleton(b) and len(_skeleton(b)) >= 3:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = row
    return previous[-1] <= 1


DISMISSALS = {"thanks thats all", "thats it", "never mind", "nevermind", "stop", "okay thanks"}
MAX_DISMISSAL_WORDS = max(len(phrase.split()) for phrase in DISMISSALS)


def dismissed(text: str) -> bool:
    words = re.findall(r"\w+", text.lower().replace("’", "").replace("'", ""))
    for i, word in enumerate(words):
        if len(words) - i <= MAX_DISMISSAL_WORDS and " ".join(words[i:]) in DISMISSALS:
            return True
        if word not in GREETINGS:
            break
    return False


# English only. Words that rarely end a sentence: a transcript that stops on one was probably cut at a pause.
# "?" and "!" end a sentence whatever its last word, so this depends on a recogniser that punctuates questions.
TRAILING = frozenset("and or but because if when which um uh er hmm a an the my your to of for with about from by at is are".split())


def unfinished(text: str) -> bool:
    """True when the transcript ends on a TRAILING word, less closing punctuation other than "?" and "!"."""
    last = re.search(r"([a-z]+)[^a-z0-9]*$", text.lower())
    return bool(last and last.group(1) in TRAILING and not text.rstrip().endswith(("?", "!")))


GREETINGS = {"hey", "hi", "hello", "ok", "okay", "yo", "so", "oh", "and", "um", "uh", "right", "well"}
NOT_ADDRESS_NEXT = {"is", "was", "isnt", "wasnt", "has", "had", "said", "says", "does", "did", "doesnt", "didnt",
                    "and", "or", "stuff", "thing", "things", "project", "app", "agent", "bot", "s"}


def addressed(text: str, names, form: str = "address") -> bool:
    """Was one of the names said, and (form "address") said TO it?

    Speech-to-text splits and respells unusual names ("Robin" -> "Rob in",
    "Rob Inn", "Robinn"), so runs of one to three words are compared with
    spaces and punctuation removed, allowing one letter's difference for longer
    names. form "mention": any occurrence. form "address": only as a form of
    address: opening a sentence ("Robin, ...", "Hey Robin ...", but not
    "Robin is ...") or closing one after a comma ("what do you think, Robin?").
    Mentions inside a sentence ("the Robin stuff I did") do not count."""
    raw = [w for w in text.split() if _letters(w)]
    words = [_letters(w) for w in raw]
    targets = [_letters(n) for n in names if _letters(n)]
    for i in range(len(words)):
        for k in range(1, 4):
            if i + k > len(words) or (k > 1 and re.search(r"[.,!?;:]$", raw[i + k - 2])):
                break                                   # never join across punctuation ("Rob. In")
            if not any(_near("".join(words[i:i + k]), t) for t in targets):
                continue
            if form == "mention":
                return True
            last = raw[i + k - 1]
            # opening a sentence, perhaps after a greeting
            j = i
            while j > 0 and words[j - 1] in GREETINGS and not re.search(r"[.!?]$", raw[j - 1]):
                j -= 1
            opens = j == 0 or re.search(r"[.!?]$", raw[j - 1])
            following = words[i + k] if i + k < len(words) else ""
            if opens and (re.search(r"[,.!?:]$", last) or (following not in NOT_ADDRESS_NEXT and not last.lower().endswith("'s"))):
                return True
            # closing a sentence after a comma, or set off by commas inside one ("Before we move on, Robin, add ...")
            if i > 0 and raw[i - 1].endswith(",") and (re.search(r"[.!?,]$", last) or i + k == len(words)):
                return True
    return False


# Inside the attention window (no name said), only a question or a request counts as a follow-up for
# the assistant. Other people's statements in a meeting ("The cardboard rocket is ready") do not.
QUESTION_WORDS = {"what", "whats", "when", "whens", "where", "wheres", "who", "whos", "why", "how", "hows", "which",
                  "can", "could", "would", "will", "should", "shall", "do", "does", "did", "is", "isnt", "are", "arent",
                  "was", "were", "have", "has", "any", "anything", "and", "also", "what about", "how about"}
REQUEST_WORDS = {"tell", "give", "show", "find", "check", "look", "remind", "send", "book", "set", "add", "make", "read",
                 "play", "call", "text", "email", "schedule", "cancel", "move", "write", "draft", "search", "list",
                 "explain", "summarise", "summarize", "repeat", "say", "translate", "open", "start", "stop", "let"}


def follow_up(text: str) -> bool:
    """True when an unnamed utterance reads as a question or a request (not a statement)."""
    if text.rstrip().endswith("?"):
        return True
    words = re.findall(r"\w+", text.lower().replace("’", "").replace("'", ""))
    rest = [w for w in words]
    while rest and rest[0] in GREETINGS - {"and"}:
        rest = rest[1:]
    if not rest:
        return False
    if "please" in words:
        return True
    return rest[0] in QUESTION_WORDS or rest[0] in REQUEST_WORDS or " ".join(rest[:2]) in QUESTION_WORDS
