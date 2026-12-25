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
        self.forms = {line["text"]: line["form"] for line in lines if "form" in line}
        self.compared = []

    async def complete(self, messages, **kwargs):
        request = json.loads(messages[-1]["content"])
        if request.get("task_id", "").startswith("check_"):
            return Completion(json.dumps(dict(content="CONFIRMED")))
        if "backend" in request:
            # A backend answer is compared with the voice's own reply before it is spoken.
            self.compared.append(request)
            return Completion(json.dumps(dict(speak=request["voice"] != request["backend"])))
        text = request["latest"]
        decision = self.script.get(text, "leave")
        return Completion(json.dumps(dict(decision=decision, query=text if decision == "delegate" else "",
                                           form=self.forms.get(text, "short"))))
