"""Single-pass voice audit shared by live sessions and offline evaluation."""
import asyncio
import json
import re

from .agent import PROMPTS, schema_for
from .decider import Completion, OpenAICompatibleDecider
from .supervisor import Decision

PROMPT = (PROMPTS / "audit.txt").read_text()
TOOL = dict(type="function", function=dict(
    name="ask_agent", description="Request verification, lookup or action from the connected agent.",
    parameters=schema_for(query=dict(type="string"))))


def configure(default, auditor):
    if auditor is None or isinstance(auditor, dict):
        config = auditor or {}
        llm = config.get("llm")
        return (OpenAICompatibleDecider(**llm) if llm else default), config.get("options", {})
    return auditor, {}


class AuditParseError(ValueError):
    """The endpoint responded but the decision was malformed."""


def parse(result: Completion) -> Decision:
    text = result.text.strip()
    if result.tool_calls:
        for call in result.tool_calls:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or function.get("name") != "ask_agent":
                continue
            try:
                args = json.loads(function.get("arguments"))
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid audit arguments") from exc
            query = args.get("query") if isinstance(args, dict) else None
            if call.get("type") != "function" or not isinstance(query, str) or not 0 < len(query.strip()) <= 1000:
                raise ValueError("Invalid audit tool call")
            return Decision("tool", query.strip())
        raise ValueError("Missing ask_agent call")
    command = re.fullmatch(r"[^\w]*(leave|quiet|resume)[^\w]*", text, re.I)
    if command:
        return Decision(command[1].lower())
    header, *lines = text.splitlines()
    words = " ".join(line.strip() for line in lines if line.strip())
    if header not in ("say short", "say long") or not words:
        raise ValueError("Invalid audit speech")
    form = header.split()[1]
    correction = words.startswith(("Actually,", "Not quite,"))
    if (len(words) > (180 if form == "short" else 700)
            or correction and (form != "short" or not words.split(",", 1)[1].strip())):
        raise ValueError("Invalid audit form or length")
    return Decision("say", words, "correct" if correction else form)


async def evaluate(llm, context, options):
    import httpx

    messages = [dict(role="system", content=PROMPT),
                dict(role="user", content=json.dumps(context, ensure_ascii=False, separators=(",", ":")))]
    plain = False
    async with asyncio.timeout(12):
        try:
            result = await llm.complete(messages, options={**options, "tools": [TOOL], "tool_choice": "auto"},
                                        timeout_s=12)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 400:
                raise
            plain = True
            instruction = "Tools are unavailable. Return only say short, say long or leave. Leave tool requests."
            messages = [dict(role="system", content=PROMPT + "\n" + instruction), messages[1]]
            options = {k: v for k, v in options.items() if k not in ("tools", "tool_choice")}
            result = await llm.complete(messages, options=options, timeout_s=12)
    try:
        decision = parse(result)
    except ValueError as exc:
        raise AuditParseError(str(exc)) from exc
    if plain and decision.decision != "say":
        return Decision("leave")
    return decision
