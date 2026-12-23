"""Start the app and run a model second without the optional assist package."""
import base64
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient


def test_no_assist():
    with patch.dict(sys.modules, {"sage_assist": None, "faster_whisper": None,
                                  "sage_realtime.server.hosted": None}):
        from protocol_schema import validate
        from trace_harness import Scenario, Second, Service, Session, app, engine

        fake = Service(Scenario([Second("speak", "Hello.", end_of_turn=True)]))
        with TemporaryDirectory() as folder, patch.object(engine.Runtime, "load", return_value=fake.runtime), \
                patch.object(engine, "Session", Session):
            # (no memory check: it would measure this machine's real GPU, which may be busy)
            prompt = Path(folder) / "voice.txt"
            prompt.write_text("Custom prompt")
            server = app.create_app(dict(app.DEFAULTS, voice="fake", store=folder, frontend_prompt=str(prompt),
                                         admit_memory_margin_gib=None))
            assert server.state.service.prompt == "Custom prompt"
            server.state.service.load_figure = lambda: {}  # no CUDA telemetry on CPU
            with TestClient(server) as client:
                health = client.get("/api/health").json()
                assert health["ready"] and not health["supervisor"] and not health["transcribes_listener"]
                valid = dict(agent=dict(name="Guide"), attention_s=12)
                invalid = dict(agent=dict(name="x" * 65), attention_s=3)
                receipts = []
                for initial in (valid, invalid):
                    with client.websocket_connect("/v1/realtime") as ws:
                        assert ws.receive_json()["type"] == "session.created"
                        for index, profile in enumerate((initial, valid, invalid)):
                            key = f"profile-{index}"
                            options = dict(assists="client", profile=profile)
                            ws.send_json(dict(type="session.update", event_id=key, session=dict(sage=options)))
                            event = ws.receive_json()
                            receipts.append(event)
                            if profile is invalid:
                                assert event["type"] == "error"
                                assert event["error"]["code"] == "unsupported_sage_setting"
                                assert event["error"]["event_id"] == key
                            else:
                                assert event["type"] == "session.updated" and event["event_id"] == key
                                settings = event["session"]["sage"]
                                assert settings["assists"] == "client" and settings["profile_set"]
                        ws.send_json(dict(type="session.update", session=dict(sage={})))
                        assert ws.receive_json()["session"]["sage"]["attention_s"] == 12
                validate("server", receipts)
                with client.websocket_connect("/v1/realtime") as ws:
                    assert "assist_hosted" not in ws.receive_json()["session"]["sage"]["capabilities"]
                    for options in ({}, {"assists": "server"}):
                        ws.send_json(dict(type="session.update", session=dict(sage=options)))
                        update = ws.receive_json()
                        assert update["type"] == "session.updated"
                        assert update["session"]["sage"]["assists"] == "none"
                    ws.send_json(dict(type="session.update", session=dict(sage=dict(speak="when_addressed", names=["Robin"]))))
                    assert ws.receive_json()["error"]["code"] == "unsupported_sage_setting"
                    ws.send_json(dict(type="session.update", session=dict(sage={})))
                    assert ws.receive_json()["session"]["sage"]["speak"] == "always"
                    ws.send_json(dict(type="input_audio_buffer.append", audio=base64.b64encode(bytes(48000)).decode()))
                    for _ in range(10):
                        event = ws.receive_json()
                        if event["type"] == "sage.reply.done":
                            break
                    assert event["type"] == "sage.reply.done" and event["text"] == "Hello."


if __name__ == "__main__":
    test_no_assist()
    print("PASS")
