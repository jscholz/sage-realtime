"""Generate and check the published sage.2 schemas."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_protocol.schema import schemas

ROOT = Path(__file__).resolve().parents[1] / "docs/protocol"


def documents():
    for direction, events in schemas():
        yield ROOT / f"{direction}.schema.json", {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "sage.2 " + direction, "oneOf": events,
        }


def write():
    for path, schema in documents():
        path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")


def validate(direction, events, invalid=()):
    # Allow the test-only validator to live outside the model environment.
    from importlib.util import find_spec
    if find_spec("jsonschema") is None:
        import subprocess
        subprocess.run(["python3", __file__, direction], check=True, text=True,
                       input=json.dumps([events, invalid]))
        return
    check_events(direction, events, invalid)


def check_events(direction, events, invalid):
    from jsonschema import Draft202012Validator

    path = ROOT / f"{direction}.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert schema == dict(documents())[path], f"Stale schema: {path}"
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for event in events:
        validator.validate(event)
    for event in invalid:
        assert not validator.is_valid(event), event


if __name__ == "__main__":
    if len(sys.argv) == 1:
        write()
    else:
        check_events(sys.argv[1], *json.load(sys.stdin))
