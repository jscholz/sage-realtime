"""Service settings and packaged configs, without loading models."""
import asyncio
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # (run as a script, like the other tests)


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

    def test_invalid(self):
        from sage_realtime.config import resolve

        llm = dict(model="model", base_url="https://example.invalid")
        for path, value in [
            ("typo", 1), ("bits", "8"), ("bits", 12), ("batching", 1), ("port", True),
            ("context_window", [8000, "5000"]), ("decision.decode", "other"),
            ("assist", []), ("assist.names", ["ok", 1]),
            ("assist.llm.moodel", "model"), ("assist.llm.api_key", 42),
            ("assist.whisper.device", 1), ("assist.whisper.typo", 0),
            ("assist.supervisor", 1), ("assist.fast_check", []), ("assist.auditor.options", False),
            ("assist.auditor.llm.base_url", 1),
            ("assist.audit", "off"), ("assist.judged_address", 1), ("assist.attention_s", -1),
            ("barge_probability", 2), ("grant_ttl_s", float("nan")),
        ]:
            data = dict(weights="weights", voice="voice", assist=dict(llm=llm.copy(), whisper=dict(model="tiny")))
            parent = data
            *parents, key = path.split(".")
            for part in parents:
                parent = parent.setdefault(part, {})
            parent[key] = value
            with self.subTest(path=path), self.assertRaises(ValueError) as caught:
                resolve(data, {})
            self.assertIn(path, str(caught.exception))

    def test_optional_and_numeric_settings(self):
        from sage_realtime.config import resolve

        data = dict(weights="weights", voice="voice", voices=None, tail_min_remaining_s=None,
                    frame_memory=None, idle_seconds=300., port=9000., decision=dict(top_k=20., temperature=1))
        for empty in (None, {}):
            cfg = resolve(dict(data, assist=empty), {})
            self.assertIsNone(cfg.assist)
            self.assertIsNone(cfg.frame_memory)
            self.assertEqual((cfg.voices, cfg.tail_min_remaining_s), ({}, 0.))
            self.assertEqual((cfg.idle_seconds, cfg.port, cfg.decision.top_k), (300, 9000, 20))
            self.assertIsInstance(cfg.decision.temperature, float)
        with self.assertRaisesRegex(ValueError, "idle_seconds"):
            resolve(dict(data, idle_seconds=300.1), {})
        llm = dict(model="fake", base_url="http://unused")
        with self.assertRaisesRegex(ValueError, "assist.llm.base_url"):
            resolve(dict(data, assist=dict(llm=dict(model="fake"))), {})
        with self.assertWarnsRegex(FutureWarning, "assist.old_option"):
            cfg = resolve(dict(data, assist=dict(llm=llm, names=None, old_option=True)), {})
        self.assertEqual(cfg.assist.names, ())
        self.assertNotIn("old_option", cfg.assist.model_dump())

    def test_embedded_options(self):
        from sage_realtime.config import HostedConfig
        from sage_realtime.server.app import Service, SessionDriver
        from sage_realtime.server.hosted import Reference

        async def exercise(typed, checks=None, override=None):
            options = dict(extra_body={"provider": None}, min_p=.1, repetition_penalty=1,
                           chat_template_kwargs={"vendor": [True, "x"]}, stop=["end"])
            source = dict(llm=dict(model="fake"), supervisor=options, audit="merged",
                          auditor=dict(options=options), checks=checks, check_thinking=False, fast_check={"seed": 1})
            decider = Mock()

            def factory(config):
                self.assertIs(config, source)
                updated = dict(config, fast_check=options)
                return Reference(HostedConfig(**updated) if typed else updated, decider_factory=decider)

            service = Service(dict(voice="voice", assist=source), runtime=Mock(details={}),
                              store_factory=Mock(), reference_factory=factory)
            driver = SessionDriver(service, AsyncMock(realtime=override is None), dict(checks=override), "test")
            try:
                decider.assert_called_once_with(model="fake")
                await driver.set_hosted(True, ())
                assist = driver.hosted.assist
                expected = checks if override is None else override
                self.assertEqual(assist.checks, bool(expected))
                await assist.handle(dict(type="session.updated", session=dict(sage=dict(speak="never"))))
                self.assertEqual(assist.checks, expected is not False)
                for actual in (assist.supervisor_options, assist.audit_options, assist.check_options):
                    self.assertEqual(actual, options)
                    self.assertIsInstance(actual["repetition_penalty"], int)
            finally:
                if driver.hosted:
                    await driver.hosted.close()
                service.gpu.shutdown()

        for typed in (True, False):
            asyncio.run(exercise(typed))
            for enabled in (True, False):
                asyncio.run(exercise(typed, enabled))
                asyncio.run(exercise(typed, enabled, not enabled))

    def test_legacy(self):
        from sage_realtime.config import resolve

        data = dict(weights="weights", voice="voice", echo_rms=.01, check_thinking=False,
                    backend=dict(model="model", base_url="https://example.invalid"),
                    supervisor_backend=dict(temperature=0), fast_check_extra=dict(reasoning_effort="low"))
        with self.assertWarnsRegex(FutureWarning, "backend -> assist.llm"):
            cfg = resolve(data, {})
        self.assertEqual(cfg.assist.llm.model, "model")
        self.assertFalse(cfg.assist.check_thinking)
        self.assertEqual(cfg.assist.supervisor["temperature"], 0)
        self.assertEqual(cfg.assist.fast_check["reasoning_effort"], "low")
        self.assertEqual(cfg.echo_guard_rms, .01)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            resolve(dict(data, assist=dict(llm=data["backend"])), {})

    def test_deployment(self):
        from sage_realtime.config import resolve

        data = dict(weights="weights", checkpoint="checkpoint", bits=8, sound_cache="float16",
                    context_window=[6000, 4000], vision=True, batching=True, max_conversations=2,
                    host="localhost", port=9000, max_session_seconds=600, voice="voice",
                    decision=dict(decode="sampling"), store="runs", tail_min_remaining_s=.3,
                    assist=dict(llm=dict(base_url="https://example.invalid", model="model", api_key="test"),
                                whisper=dict(model="tiny", device="cpu", compute_type="int8"),
                                supervisor=dict(temperature=0, reasoning_effort="low"), names=["Guide"],
                                check_thinking=True, early_handoff=True, judged_address=True))
        cfg = resolve(data, {"SAGE_BITS": "16", "SAGE_MAX_CONVERSATIONS": "3"})
        self.assertEqual((cfg.bits, cfg.max_conversations, cfg.checkpoint), (16, 3, "checkpoint"))
        self.assertEqual(cfg.assist.names, ("Guide",))
        self.assertEqual(cfg.context_window, (6000, 4000))
        self.assertEqual(cfg.policy().tail_min_remaining_s, .3)

    def test_defaults(self):
        from sage_realtime.config import Decision, HostedConfig, ProcessConfig, SessionConfig, Whisper

        self.assertEqual(ProcessConfig().model_dump(), dict(
            assist=None, frontend_prompt=str(Path(__file__).resolve().parents[1] / "sage_realtime/prompts/frontend.txt"),
            sound_cache="float32", weights=None, checkpoint=None, sound=None, voice=None, voices={}, vad_model=None,
            bits=16, vision=True, tail="spread", store="runs", ttl_days=7, also_sweep=(), keep_frames=True,
            unprompted_replies=False, speak_admitted=True, reply_min_speech_ms=250, reply_min_rms=.005, speech_tokens_per_char=0.0, speech_pace_min=8, speech_pace_max=34, prime_silence_units=2, record_default=False, token=None, name="Sage Realtime", max_session_seconds=1800, idle_seconds=300,
            max_pending_requests=4, queue_limit=16, history_limit=500, decision=None, context_window=(8000, 5000), frame_memory=30,
            assist_bias=3., assist_units=3, assist_after=1, assist_min_speech_ms=300, barge_in=True,
            batching=False, precision_switch=False, max_conversations=2, admit_busy_max=.9, admit_wait_max=.5,
            admit_memory_margin_gib=1., conversation_gib=2.2, first_conversation_gib=4.5,
            echo_warmup_ms=4000, uds=None, host="127.0.0.1", port=18080, aec_delay_ms=180, echo_guard_rms=.015, speaking_rms=.002,
            barge_rms=.02, barge_probability=.9, barge_plain_ms=200, barge_near_rms=.025, barge_near_ms=96,
            barge_strong_probability=.98, barge_strong_ms=64, near_min_rms=.006, near_clear_rms=.02,
            near_loud_rms=.04, near_start_db=4, near_clear_db=7, near_min_db=10, near_coherent_db=15,
            near_low_coherence=.45, near_high_coherence=.70, near_max_coherence=.75, near_train_coherence=.80,
            near_pass_ratio=.8, near_weak_peak=.07, near_quiet_rms=.01, near_prediction_rms=.002,
            near_band_rms=.004, near_continuity_ratio=.5, near_prior_power=.25, tail_interrupt_rms=.01,
            near_quiet_clean_rms=.02, near_quiet_db=10, near_pass_rms=.04, near_pass_db=4,
            near_pass_trained_db=7, near_weak_raw_rms=.04, near_coherent_rms=.006, near_cold_db=7,
            near_trained_rms=.006, near_unknown_power=.25, near_continuity_rms=.02,
            near_cold_train_coherence=.70, near_train_rms=.002, aec_search_rms=.006,
            tail_closing_probability=.9, tail_overlap_probability=.98,
            tail_min_remaining_s=0., tail_min_clean=.02, tail_queued_s=.05, tail_overlap_ms=400,
            tail_overlap_rms=.08, grant_ttl_s=8., held_ttl_s=20., wanted_ttl_s=12., call_timeout_s=120.,
            result_authorization_s=60., correction_grant_s=60., result_playback_slack=.5,
            playback_grace_s=.5, playback_lead_s=.2))
        self.assertEqual(HostedConfig().model_dump(), dict(
            llm=None, whisper=None, supervisor=None, auditor=None, fast_check=None, names=(), audit="separate",
            check_thinking=True, checks=None, early_handoff=False, judged_address=False, attention_s=20., plain_grant_delay_s=1.))
        self.assertEqual(Decision().model_dump(), dict(decode="greedy", temperature=.7, top_k=100,
                                                      top_p=.8, listen_scale=1., listen_top_k=None))
        self.assertEqual(Whisper(model="tiny").model_dump(),
                         dict(model="tiny", device="auto", compute_type="default", language="en"))
        self.assertEqual(SessionConfig.from_hello(ProcessConfig(), {}, {}, "default", False), SessionConfig())

    def test_overrides(self):
        from sage_realtime.config import ProcessConfig, SessionConfig, query_options
        from sage_realtime.dialogue import Dialogue
        from sage_realtime.echo import _near_end
        from sage_realtime.engine import SessionOperations

        cfg = ProcessConfig(echo_guard_rms=.1, grant_ttl_s=2, near_min_rms=.03)
        opts = SessionConfig.from_hello(cfg, query_options(dict(echo="0", assist="5"), {}), {}, "default", False)
        self.assertFalse(opts.echo_guard)
        self.assertEqual((opts.capture_mode, opts.assist_bias), ("cancelled", 5.))
        self.assertEqual(SessionOperations(None, None, policy=opts.policy).echo_guard_rms, .1)
        self.assertEqual(SessionOperations(None, None, policy=opts.policy, echo_guard=False).echo_guard_rms, 0)
        self.assertFalse(_near_end(.1, .02, 20, quiet=False, cold=False, policy=opts.policy))
        # Raising the low-coherence floor leaves trained and coherent detection alone.
        for coherence in (.55, .72):
            self.assertTrue(_near_end(coherence, .01, 20, quiet=False, cold=False, policy=opts.policy))
        self.assertEqual(opts.policy.aec_search_rms, .006)
        self.assertEqual(Dialogue(None, policy=opts.policy).grant_ttl, 2.)

    def test_hosted_precedence(self):
        from sage_realtime.config import ProcessConfig
        from sage_realtime.dialogue import Dialogue
        from sage_realtime.server.app import Service, SessionDriver

        async def exercise():
            cfg = ProcessConfig(voice="voice", assist=dict(
                llm=dict(base_url="https://example.invalid", model="model"),
                attention_s=7, plain_grant_delay_s=.25, supervisor=dict(temperature=0)))
            service = Service(cfg, runtime=Mock(details={}), store_factory=Mock())
            remote = AsyncMock(realtime=True)
            driver = SessionDriver(service, remote, {"echo": False}, "test")
            driver.dialogue = Dialogue(Mock(generating=False, take_results=lambda: []))
            try:
                await driver.settings({})
                await asyncio.sleep(0)
                assist = driver.hosted.assist
                self.assertEqual(assist.attention_s, 7)
                self.assertEqual(assist.plain_grant_delay, .25)
                self.assertEqual(assist.supervisor_options, {"temperature": 0})
                self.assertNotIn("attention_s", remote.send.await_args.args[0]["session"]["sage"])
                await driver.settings(dict(profile=dict(agent=dict(name="Guide"), attention_s=4)))
                await asyncio.sleep(0)
                self.assertEqual(assist.attention_s, 4)
                await driver.settings(dict(attention_s=0))
                await asyncio.sleep(0)
                self.assertEqual(assist.attention_s, 0)
                with patch("sage_realtime.echo.available", return_value=True), patch("sage_realtime.echo.EchoCanceller"):
                    await driver.settings(dict(input=dict(echo="raw")))
                self.assertFalse(driver.session_config.echo_guard)
                self.assertEqual(driver.session_config.capture_mode, "raw")
                before = driver.session_config
                await driver.settings(dict(input=dict(echo="cancelled"), units=1))
                self.assertIs(driver.session_config, before)
            finally:
                if driver.hosted:
                    await driver.hosted.close()
                service.gpu.shutdown()

        asyncio.run(exercise())

    def test_whisper_configs(self):
        from sage_realtime.config import resolve

        for name in ("service.docker.json", "demo/service.demo.json", "demo/service.qwen.json"):
            config = json.loads((Path(__file__).resolve().parents[1] / name).read_text())
            resolve(dict(config, voice="voice"), {})
            self.assertEqual(config["assist"]["whisper"], dict(
                model="/weights/ears/whisper-large-v3-turbo-ct2", device="cpu", compute_type="int8"))


if __name__ == "__main__":
    unittest.main()
