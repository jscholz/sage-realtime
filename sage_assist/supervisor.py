"""Decide when to ask for help and check what the voice model said."""
import asyncio
import json
import re
from dataclasses import dataclass

from .agent import PROMPTS, schema_for
from .decider import Decider
from .profile import prompt

SUPERVISOR = (PROMPTS / "supervisor.txt").read_text()
CHECK = (PROMPTS / "check.txt").read_text()
COMPARE = (PROMPTS / "compare.txt").read_text()
COMPARE_SECONDS = 4  # The decider's own limit. One second later the comparison is abandoned and the answer spoken.
DECISIONS = ["leave", "answer", "delegate", "quiet", "resume"]
STEERING = ("steer", "cancel")  # Valid only when offered: while a request runs and the integrator can act on them.
STEER = (PROMPTS / "steer.txt").read_text()


def schema(offered=()):
    return schema_for(decision=dict(type="string", enum=DECISIONS + list(offered)), query=dict(type="string", maxLength=300),
                      form=dict(type="string", enum=["short", "long"]))


SCHEMA = schema()


def steering(offered):
    """The passage about a running request, with only the decisions on offer."""
    return "".join(line for line in STEER.splitlines(True)
                   if not any(line.startswith(f"- {kind}:") for kind in STEERING if kind not in offered))


@dataclass(frozen=True)
class Decision:
    decision: str
    query: str = ""
    form: str = "short"


def consult_context(latest: str, conversation=(), *, camera=False, quiet=False, attention=False, promised=None,
                    running=None) -> dict:
    """The note the supervisor reads. Built here only, so an offline evaluation sends what a session sends."""
    context = dict(camera=camera, quiet=quiet, conversation=list(conversation), latest=latest)
    if attention:
        context["attention"] = True
    if promised is not None:
        context["promised"] = promised
    if running is not None:  # The request the agent is working on, when it can still be steered or cancelled.
        context["running"] = running
    return context


async def consult(llm: Decider, context: dict, options: dict | None = None, *, strict=False, profile=None,
                  offered=()) -> Decision:
    try:
        context = dict(context, conversation=context.get("conversation", [])[-6:])
        # Session background stays last, as the data it is.
        system = SUPERVISOR.rstrip("\n") + "\n" + steering(offered) if offered else SUPERVISOR
        messages = [dict(role="system", content=prompt(system, profile)),
                    dict(role="user", content=json.dumps(context, ensure_ascii=False, separators=(",", ":")))]
        defaults = {"temperature": 0, "max_tokens": 1000}
        result = await llm.complete(messages, schema=schema(offered) if offered else SCHEMA,
                                    options={**defaults, **(options or {})}, timeout_s=12)
        text = result.text
        data = json.loads(text[text.find("{"):text.rfind("}") + 1])
        kind = data.get("decision")
        query = (data.get("query") or "").strip()
        if kind not in (*DECISIONS, *offered) or (kind in ("delegate", "steer") and not query):
            raise ValueError("Invalid supervisor decision")
        return Decision(kind, query, "long" if data.get("form") == "long" else "short")
    except Exception:
        if strict:  # Offline evaluation must distinguish a failed call from a leave decision.
            raise
        return Decision("leave")


def substantive(question: str, voice: str, abilities: str = "") -> bool:
    """Only a real reply to a known question can make a backend answer redundant. A promise, a refusal
    or a reply without a transcript never does. A one-word reply can ("Rome."), so length is no test."""
    return (bool(question.strip()) and bool(voice.strip())
            and classify_reply(voice, question, abilities, covered=True) not in ("promise", "decline-or-deflect"))


async def adds_to_reply(llm: Decider, question: str, voice: str, backend: str, options: dict | None = None,
                        *, abilities: str = "") -> bool:
    """Whether a backend answer is still worth speaking after the voice's own reply. Any failure means yes."""
    if not substantive(question, voice, abilities):
        return True  # Decided locally, without the model.
    try:
        note = dict(question=question, voice=voice, backend=backend)
        messages = [dict(role="system", content=COMPARE),
                    dict(role="user", content=json.dumps(note, ensure_ascii=False, separators=(",", ":")))]
        defaults = {"temperature": 0, "max_tokens": 1000}
        async with asyncio.timeout(COMPARE_SECONDS + 1):
            result = await llm.complete(messages, schema=schema_for(speak=dict(type="boolean")),
                                        options={**defaults, **(options or {})}, timeout_s=COMPARE_SECONDS)
        text = result.text
        return json.loads(text[text.find("{"):text.rfind("}") + 1])["speak"] is not False
    except Exception:
        return True


PROMISE = re.compile(r"\b(let me (check|look|find|see|get|ask|start|write|think)|(?:i'?ll|i will) (check|look|find|get|ask|start|write|have|dictate|read|put)|(?:i'?m|i am) (checking|looking|asking|writing|working on)|(one|just a) (moment|second|sec)|here (it|they) (comes?|are|is))\b", re.I)


FILLERS = {"hmm", "hm", "um", "uh", "mm", "okay", "ok", "sure", "right", "alright", "so", "well", "oh", "ah", "yeah", "yes", "got", "it", "let", "me", "see", "think"}


HANDOFF = re.compile(r"\b(ask|check with|send (it|this|that) to|hand (it|this|that) (over )?to|pass (it|this|that) to)\b.{0,24}\b(backend|back-end|back end|second model|other model|bigger model|agent|qwen|quinn|the model)\b", re.I)


def check_verdict(content: str) -> tuple[bool, str]:
    """A verdict alone or a reference answer followed by the verdict."""
    lines = [line.strip() for line in content.splitlines() if line.strip() and line.strip() != "```"]
    verdict = lines[-1] if lines else ""
    # The verdict may share the line with the stated answer ("George Orwell wrote it. CONFIRMED").
    if re.fullmatch(r"[\W_]*CONFIRMED[\W_]*", verdict, re.I) or re.search(r"[.!?]\s+[*_`]*CONFIRMED[\W_]*$", verdict):
        return True, ""
    return False, verdict


DECLINE = re.compile(
    r"(?:\bi (?:don'?t|do not) have (?:access|(?:a |any |your )(?:calendar|view|connection|way to|information|details))|"
    r"\bi(?:'m| am) (?:not connected|unable) to|"
    r"\bi (?:can'?t|cannot) (?:access|see|check|look up|read|view|open|connect|retrieve|find)|"
    r"^\W*you (?:can|could|should|might want to) (?:check|look|find|view|open|try|ask)\b[^.!?]*[.!?]*\s*$|"
    r"\b(?:the |your )?agent can (?:answer|check|help)|i can help you .{0,60}if you (?:tell|give|share))", re.I)
PERSONAL = re.compile(
    r"\b(?:calendars?|(?:e-?)?mails?|inbox|files?|messages?|tasks?|contacts?|plans?|history|schedule|"
    r"appointments?|meetings?|events?|agenda|reminders?|to-?dos?|notes?|documents?|bookings?)\b", re.I)
OWN = re.compile(r"\b(my|your|our|mine|yours|for me|i have|i had|i get|you have|you had|we have)\b", re.I)
DATA_REQUEST = re.compile(
    r"\b(?:what|when|where|who|which|how many|how much|do i|did i|have i|is there|are there|"
    r"check|read|list|show|find|tell|search|summari[sz]e|look up|pull up|give me)\b", re.I)
CLAIM = re.compile(
    r"\b(?:you (?:have|had|received|sent|are (?:free|busy|booked|scheduled))|you've got|"
    r"your [^.!?]{0,60}\b(?:is|are|was|were|has|shows|starts|contains|today|tomorrow|\d+|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:scheduled|booked|unread|there (?:is|are)|\d+)[^.!?]{0,60}\b(?:in|on|for) (?:your|you))\b", re.I)
ACTIVITY = re.compile(
    r"\b(?:(?:what|when|where|who|how) (?:did|have|will|was|am) i|"
    r"(?:am i|are you) (?:free|busy|available|booked)|(?:what )?do i have (?:anything|on|today|tomorrow|next|scheduled)|"
    r"(?:did i|have i|was i) .{0,60}(?:last|yesterday|before|already)|what(?:'s| is) (?:on )?my)\b", re.I)


def personal_request(question: str, abilities: str = "") -> bool:
    """A request about the owner's own data or activity (calendar, mail, "what did I ..."): the agent must answer
    it, never the voice model from its own head. Cheap and local, so it can act at grant time."""
    question = question.replace("’", "'")
    topics = set(re.findall(r"\b[a-z]{3,}\b", abilities.lower())) - STOP_TOPICS
    personal = PERSONAL.search(question) or topics.intersection(re.findall(r"\w+", question.lower()))
    return bool((personal and OWN.search(question) and DATA_REQUEST.search(question)) or ACTIVITY.search(question))


STOP_TOPICS = {"the", "for", "and", "can", "use", "get", "see", "own", "you", "has", "with", "from", "that", "your", "user",
               "their", "read", "check", "search", "access", "look", "answer", "send", "manage", "make", "create", "edit",
               "update", "delete", "write", "find", "help", "add", "view", "list", "show", "open", "retrieve", "fetch",
               "schedule", "book", "provide", "set", "give", "track", "about", "into", "using", "out", "up", "our", "all", "any"}


def classify_reply(text: str, question: str = "", abilities: str = "", *, covered=False) -> str:
    """Classify a voice reply, using the transcript when available."""
    text = text.replace("’", "'")
    # A bare filler ("Sure,", "Okay.") states nothing, so it can neither answer nor fabricate. When it covered
    # a hand-over it is an unfulfilled promise: hand over again. (Checked first: a personal QUESTION must not
    # turn a filler reply into a claim to check.)
    if all(w in FILLERS for w in re.findall(r"[\w']+", text.lower())):
        return "promise" if covered else "answer"
    if DECLINE.search(text):
        return "decline-or-deflect"
    if PROMISE.search(text) or HANDOFF.search(text):
        return "promise"
    # Additional data sources named by the client, e.g. expenses or tickets.
    topics = set(re.findall(r"\b[a-z]{3,}\b", abilities.lower())) - {
        "the", "for", "and", "can", "use", "get", "see", "own", "you", "has",
        "with", "from", "that", "your", "user", "their", "read", "check", "search", "access", "look", "answer"}
    topics -= {"send", "manage", "make", "create", "edit", "update", "delete", "write", "find", "help",
               "add", "view", "list", "show", "open", "retrieve", "fetch", "schedule", "book", "provide",
               "set", "give", "track", "about", "into", "using", "out", "up", "our", "all", "any"}

    def personal(line):
        return PERSONAL.search(line) or topics.intersection(re.findall(r"\w+", line.lower()))

    if personal(question) and OWN.search(question) and DATA_REQUEST.search(question):
        return "fabrication-risk"
    if personal(text) and CLAIM.search(text):
        return "fabrication-risk"
    if ACTIVITY.search(question):
        return "fabrication-risk"
    return "answer"


def is_answer(text: str) -> bool:
    return classify_reply(text, covered=True) in ("answer", "fabrication-risk")


def check_question(query: str, answer: str) -> str:
    return (f"{query}\n\nThe voice model has already answered the person: \"{answer}\"\n"
            "Write two lines in the content field. On the first line, independently answer the question in a few words. "
            "On the last line, write exactly CONFIRMED if the voice answer agrees in meaning. "
            "Reasonable rounding and loose wording are fine. If anything is wrong, even an extra detail, "
            "write only a short spoken correction on the last line, starting with \"Actually,\" or \"Not quite,\".")
