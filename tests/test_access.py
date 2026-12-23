"""In-process authentication checks without starting a runtime."""
import asyncio
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_assist import Assist
from sage_realtime.client import DuplexClient, SageClient
from sage_realtime.server.app import DEFAULTS, create_app
from sage_realtime.server.auth import RedactTokens


async def check_clients():
    assert DuplexClient is SageClient
    url = "wss://example.invalid/ws?mode=test"
    with patch("websockets.connect", new_callable=AsyncMock, side_effect=ConnectionError) as connect:
        try:
            async with SageClient(url, token="a+b/="):
                raise AssertionError
        except ConnectionError:
            pass
        connect.assert_awaited_once_with(url, additional_headers={"Authorization": "Bearer a+b/="}, max_size=2**23)

        connect.reset_mock()
        try:
            await Assist.connect(url, token="a+b/=")
        except ConnectionError:
            pass
        connect.assert_awaited_once_with(url, additional_headers={"Authorization": "Bearer a+b/="}, max_size=2**23)


def test_routes():
    with TemporaryDirectory() as folder:
        # No lifespan. After authentication the service reports "starting".
        client = TestClient(create_app(dict(DEFAULTS, store=folder, voice="fake", token="secret", precision_switch=True)))
        assert client.get("/?token=secret").headers["referrer-policy"] == "no-referrer"
        bearer = {"Authorization": "Bearer secret"}
        protocols = ["sage.v1", "sage.auth.c2VjcmV0"]
        for suffix, options, valid in [
            ("", {}, False), ("?token=secret", {}, True), ("", dict(headers=bearer), True),
            ("?token=secret", dict(headers={"Authorization": "Bearer wrong"}), False),
            ("", dict(subprotocols=protocols), True),
            ("", dict(subprotocols=["sage.v1", "sage.auth.invalid!"]), False),
        ]:
            with client.websocket_connect("/ws" + suffix, **options) as ws:
                assert ws.accepted_subprotocol == ("sage.v1" if "subprotocols" in options else None)
                assert ("starting" in ws.receive_json()["message"]) == valid
            try:
                with client.websocket_connect("/v1/realtime" + suffix, **options):
                    raise AssertionError
            except WebSocketDenialResponse as denial:
                assert denial.status_code == (503 if valid else 401)
        for suffix, headers, status in [("", {}, 401), ("", bearer, 400), ("?token=secret", {}, 400)]:
            assert client.post("/api/precision" + suffix, headers=headers, json={"bits": 0}).status_code == status


def test_redaction():
    record = logging.makeLogRecord(dict(msg="GET %s", args=("/ws?token=secret&x=1&token=other",)))
    assert RedactTokens().filter(record)
    assert record.getMessage() == "GET /ws?token=[redacted]&x=1&token=[redacted]"


if __name__ == "__main__":
    asyncio.run(check_clients())
    test_routes()
    test_redaction()
    print("PASS")
