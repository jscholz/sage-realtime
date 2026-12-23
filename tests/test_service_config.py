"""Service settings and packaged configs, without loading models."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # (run as a script, like the other tests)


class ConfigTests(unittest.TestCase):
    def test_migration(self):
        from sage_realtime.server import app

        replacements = {
            "backend": "assist.llm", "supervisor_backend": "assist.supervisor", "ears_uds": "assist.whisper",
            "check_thinking": "assist.check_thinking", "fast_check_extra": "assist.fast_check",
            "supervisor": "sage_assist", "supervisor_prompt": "sage_assist", "backend_prompt": "sage_assist",
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "service.json"
            path.write_text(json.dumps(dict.fromkeys(replacements)))
            with patch.object(sys, "argv", ["server", "--config", str(path)]), self.assertRaises(SystemExit) as error:
                app.main()
            for key, replacement in replacements.items():
                self.assertIn(f"{key} -> {replacement}", str(error.exception))

    def test_whisper_configs(self):
        for name in ("service.docker.json", "demo/service.demo.json", "demo/service.qwen.json"):
            config = json.loads((Path(__file__).resolve().parents[1] / name).read_text())
            self.assertEqual(config["assist"]["whisper"], dict(
                model="/weights/ears/whisper-large-v3-turbo-ct2", device="cpu", compute_type="int8"))


if __name__ == "__main__":
    unittest.main()
