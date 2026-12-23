"""Offline CLI sampling with scripted chat completions."""
import asyncio
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import audit_eval
from sage_assist.decider import Completion, OpenAICompatibleDecider

CASES = json.loads(Path(audit_eval.__file__).with_name("audit_cases.json").read_text())
CONFIG = dict(assist=dict(llm=dict(base_url="https://unused.invalid", model="default"),
                          auditor=dict(options=dict(temperature=0, reasoning_effort="low"))))


def run_cli(*args):
    output = io.StringIO()
    with redirect_stdout(output), patch.object(Path, "read_text", autospec=True,
            side_effect=lambda path: json.dumps(CONFIG if path.name == "config" else CASES)):
        asyncio.run(audit_eval.main(["--mode", "merged", "--from-config", "config", *args]))
    return output.getvalue()


class Sampling(unittest.TestCase):
    def test_acceptance(self):
        samples = iter((key, trial) for key in CASES if key.startswith("k") for trial in range(10))

        async def complete(client, messages, *, options, timeout_s):
            key, trial = next(samples)
            case = CASES[key]
            self.assertEqual(json.loads(messages[1]["content"]), case["input"])
            self.assertEqual(client.model, "alternate")
            self.assertEqual(options["reasoning_effort"], "none")
            self.assertEqual(options["temperature"], 0)
            if key == "k01" and trial == 0:
                return Completion("say short\nActually, I can’t VERIFY that.")
            if key == "k29" and trial == 0:
                return Completion("leave")
            if case["expected"] == "tool":
                call = dict(type="function", function=dict(name="ask_agent", arguments='{"query":"lookup"}'))
                return Completion("", tool_calls=(call,))
            return Completion(dict(correct="say short\nActually, corrected.", short="say short\nAnswer.",
                                   leave="leave")[case["expected"]])

        with patch.object(OpenAICompatibleDecider, "complete", complete):
            out = run_cli("--sets", "K", "--repeat", "10", "--model", "alternate", "--effort", "none",
                          "--threshold", "0.95")
        self.assertIsNone(next(samples, None))
        self.assertIn("K01 hits 9/10 (90.0%)", out)
        self.assertIn("Below 95.0%: K01, K29", out)
        self.assertIn("K class hits 369/370  errors 0", out)
        self.assertIn("K01-K27 per-case >= 90%: 27/27 PASS", out)
        self.assertIn("K28-K29 100% ask_agent: 19/20 FAIL", out)
        self.assertIn("A-J not sampled", out)
        for key in ("k36", "k37"):
            self.assertEqual(CASES[key]["expected"], "tool")

    def test_multiple_sets(self):
        with patch.object(OpenAICompatibleDecider, "complete", return_value=Completion("leave")) as mock:
            out = run_cli("--sets", "A,b,K")
        self.assertEqual(mock.await_count, 107)
        hits = sum(v["expected"] == "leave" for k, v in CASES.items() if k[0] in "ab")
        self.assertIn(f"A-J class hits {hits}/70", out)
        self.assertIn("9/27 FAIL", out)

    def test_content(self):
        for phrase in ("can't confirm", "can't verify", "cannot confirm", "cannot verify"):
            self.assertTrue(audit_eval.FORBIDDEN.search("I " + phrase + "."))

    def test_invalid(self):
        for args in [("--repeat", "0"), ("--sets", "K,L"), ("--threshold", "2")]:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                run_cli(*args)


if __name__ == "__main__":
    unittest.main()
