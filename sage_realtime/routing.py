"""Catch a delegation request that the model SPEAKS instead of delegating.

Observed with this model (and handled by the original demo too): sometimes a
reply begins with the request envelope as ordinary text —
    {"query":"Check train times to Leeds"}I'll look that up for you.
— instead of the <|delegate|> action. Left alone, the request would be read
aloud and never executed. This router watches the start of each speech turn:
while the text could still become such an envelope it holds the words back;
if it turns out to be one, the request is delegated and those words are not
spoken; otherwise everything held is released unchanged.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass
class Routed:
    action: str                 # "speak" (release `text`), "hold" (say nothing yet), "delegate" (run `query`)
    text: str = ""
    query: str = ""
    end_of_turn: bool = False


class SpokenRequestRouter:
    HEADER = re.compile(r'^\{\s*"query"\s*:')

    def __init__(self, max_characters: int = 6000):
        self.max_characters = max_characters
        self.reset()

    def reset(self) -> None:
        self.mode = "start"     # start | speech | query
        self.text = ""

    def route(self, action: str, text: str, end_of_turn: bool) -> Routed:
        if action != "speak":
            self.reset()
            return Routed(action)
        if self.mode == "speech":
            if end_of_turn:
                self.reset()
            return Routed("speak", text, end_of_turn=end_of_turn)
        self.text += text
        body = self.text.lstrip()
        compact = re.sub(r"\s+", "", body)
        if self.HEADER.match(body):
            self.mode = "query"
        if self.mode != "query":
            if '{"query":'.startswith(compact) and compact and not end_of_turn:
                return Routed("hold")
            released = self.text
            self.reset()
            self.mode = "start" if end_of_turn else "speech"
            return Routed("speak", released, end_of_turn=end_of_turn)
        try:
            value, end = json.JSONDecoder().raw_decode(body)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict) and isinstance(value.get("query"), str) and value["query"].strip():
            rest = body[end:]
            self.reset()
            self.mode = "start" if end_of_turn else "speech"       # words after the envelope are ordinary speech
            return Routed("delegate", text=rest, query=value["query"].strip(), end_of_turn=end_of_turn)
        if end_of_turn or len(self.text) > self.max_characters:
            self.reset()
            return Routed("hold", end_of_turn=True)                 # a broken envelope is dropped, not read aloud
        return Routed("hold")
