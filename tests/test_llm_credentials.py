"""Exercise CLI credential selection without opening any connections."""
import asyncio
import json
import os
from pathlib import Path
import runpy
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import check_eval
from sage_assist import OpenAICompatibleDecider, audit


@patch.dict(os.environ, OPENAI_API_KEY="dummy-ambient", TEST_LLM_KEY="dummy-selected")
class Credentials(unittest.TestCase):
    def test_cli_opt_in(self):
        class Configured(Exception):
            pass

        def capture(*args, **kwargs):
            raise Configured(OpenAICompatibleDecider(*args, **kwargs))

        for module in ("sage_assist.demo", "sage_assist.replay", "sage_bench.__main__"):
            args = [module, "--llm-url", "https://other.invalid/v1"]
            if module.startswith("sage_assist"):
                args += ["--server", "ws://unused.invalid", "--wav", str(ROOT / "tests/live/ask_plain.wav")]
            for flags, expected in [([], None), (["--llm-key-env", "TEST_LLM_KEY"], "dummy-selected")]:
                with self.subTest(module=module, flags=flags), patch.object(sys, "argv", args + flags), \
                        patch("sage_assist.OpenAICompatibleDecider", capture), self.assertRaises(Configured) as raised:
                    runpy.run_module(module, run_name="__main__")
                self.assertEqual(raised.exception.args[0].api_key, expected)

    def test_override(self):
        llm = dict(base_url="https://original.invalid/v1", model="test", api_key="dummy-literal")
        with TemporaryDirectory() as folder:
            config = Path(folder) / "service.json"
            for key in ("dummy-literal", "dummy-selected"):
                config.write_text(json.dumps({"assist": {"llm": llm}}))
                for flags in ([], ["--base-url", "https://other.invalid/v1"]):
                    argv = ["check_eval", "--from-config", str(config), *flags]
                    with patch.object(sys, "argv", argv), patch.object(check_eval, "evaluate") as evaluate:
                        asyncio.run(check_eval.main())
                    backend = evaluate.await_args.args[0]
                    self.assertEqual(backend.api_key, None if flags else key)
                    self.assertEqual(backend.base_url, flags[-1] if flags else llm["base_url"])
                llm["api_key_env"] = "TEST_LLM_KEY"

    def test_auditor(self):
        llm = dict(base_url="https://audit.invalid/v1", model="test",
                   api_key="dummy-literal", api_key_env="TEST_LLM_KEY")
        self.assertEqual(audit.configure(None, {"llm": llm})[0].api_key, "dummy-selected")
        del os.environ["TEST_LLM_KEY"]
        with self.assertRaises(ValueError):
            audit.configure(None, {"llm": llm})


if __name__ == "__main__":
    unittest.main()
