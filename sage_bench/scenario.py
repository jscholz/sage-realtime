"""Load built-ins or a JSON file relative to its own directory."""
import json
from pathlib import Path

from sage_assist import Completion


def load(name):
    path = Path(name)
    if not path.is_file():
        path = Path(__file__).parent / "scenarios" / f"{name}.json"
    data = json.loads(path.read_text())
    for entry in [*data["lines"], data["acoustics"]]:
        for key in ("wav", "path"):
            if key in entry:
                entry[key] = str(path.parent / Path(entry[key]).expanduser())
    return data


class ScriptedDecider:
    def __init__(self, lines):
        self.script = {line["text"]: line.get("decision", "leave") for line in lines}

    async def complete(self, messages, **kwargs):
        request = json.loads(messages[-1]["content"])
        if request.get("task_id", "").startswith("check_"):
            return Completion(json.dumps(dict(content="CONFIRMED")))
        text = request["latest"]
        decision = self.script.get(text, "leave")
        return Completion(json.dumps(dict(decision=decision, query=text if decision == "delegate" else "")))
