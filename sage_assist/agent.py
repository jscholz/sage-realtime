"""The optional reference agent and the shared spoken-answer format."""
import base64
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from .decider import Decider
from .profile import Profile, prompt as render_prompt

PROMPTS = Path(__file__).with_name("prompts")
BACKEND = (PROMPTS / "backend.txt").read_text().replace("{{MAX_CHARS}}", "180").replace("{{MAX_CHARS_LONG}}", "700")


@dataclass(frozen=True)
class Request:
    call_id: str
    query: str
    utterance_id: str | None
    form: str = "short"
    frames: tuple[tuple[int, bytes], ...] = ()  # seconds ago, JPEG
    profile: Profile | None = None


Agent = Callable[[Request], Awaitable[str]]


def schema_for(**properties):
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


async def answer(llm: Decider, request: Request, prompt: str, options: dict | None = None) -> str:
    note = dict(type="delegate", task_id=request.call_id, query=request.query, form=request.form)
    if request.frames:
        note["camera_frames"] = [f"frame {i}: {age} s ago" for i, (age, _) in enumerate(request.frames, 1)]
    content = json.dumps(note, ensure_ascii=False)
    if request.frames:
        content = [dict(type="text", text=content)] + [
            dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + base64.b64encode(jpeg).decode()))
            for _, jpeg in request.frames]
    limit = 700 if request.form == "long" else 180
    result = await llm.complete([dict(role="system", content=render_prompt(prompt, request.profile)), dict(role="user", content=content)],
                                schema=schema_for(content=dict(type="string", minLength=1, maxLength=limit + 160)),
                                options={"temperature": 0.3, "max_tokens": 4096, **(options or {})}, timeout_s=110)
    try:
        text = json.loads(result.text)["content"]
    except (json.JSONDecodeError, KeyError, TypeError):
        text = result.text
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty answer")
    return text.strip()


def reference_agent(llm: Decider, options: dict | None = None) -> Agent:
    """Answer a request in a form the voice model can read aloud."""
    async def ask(request: Request) -> str:
        text = " ".join((await answer(llm, request, BACKEND, options)).split())
        limit = 760 if request.form == "long" else 240
        if len(text) <= limit:
            return text
        head = text[:limit]
        ends = [m.end() for m in re.finditer(r"[.!?。！？](\s|$)", head)]
        return head[:ends[-1]].strip() if ends else head.rsplit(" ", 1)[0].rstrip(",;:") + "…"

    return ask
