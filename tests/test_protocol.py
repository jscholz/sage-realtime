"""Validate serialized client messages and negative examples offline."""
import asyncio
import json
from unittest.mock import AsyncMock, patch

import numpy as np
from websockets.exceptions import ConnectionClosedOK

from protocol_schema import validate
from sage_assist import Assist, Profile
from sage_bench.speech import RATE
from sage_bench.transport import SageRealtimeTransport


async def capture():
    sent = []

    async def connect(*args, **kwargs):
        socket = AsyncMock()
        socket.send.side_effect = lambda raw: sent.append(json.loads(raw))
        created = dict(protocol="sage.2", assists=["client", "server"])
        updated = dict(units=True, assists="client", profile_set=True, speak="never")
        socket.recv.side_effect = [
            json.dumps(dict(type="session.created", seq=1, session=dict(sage=created))),
            json.dumps(dict(type="session.updated", seq=2, session=dict(sage=updated))),
            ConnectionClosedOK(None, None),
        ]
        return socket

    with patch("websockets.connect", connect):
        assist = await Assist.connect("ws://example.invalid", profile=Profile(agent=dict(name="Guide")))
        await assist.update_profile(Profile(agent=dict(name="Helper")))
        await assist.reseed([("user", "Hello"), ("assistant", "Welcome")])
        await assist.frame(b"jpeg")
        await assist.append(bytes(48))
        await assist.playback("item", 1, 24)
        await assist._output("call", dict(error="No answer"))
        await assist.link.aclose()

        bench = SageRealtimeTransport("ws://example.invalid")
        await bench.connect(dict(speak="never"))
        await bench.send_audio(np.zeros(24, dtype=np.int16), RATE)
        await bench.send_playback("item", 2, 48, 1)
        await bench.answer_call("call", "Answer")
        await bench.send_control(dict(type="sage.quiet", on=True))
        await bench.close()
    return sent


def test_nullable_fields():
    handover = dict(type="sage.handover", event_id="h", query="question")
    inject = dict(type="sage.inject", event_id="i", query="question", content="answer")
    grant = dict(type="response.create", event_id="r", sage=dict(held_id=None))
    message = dict(type="message", role=None, content=[dict(type="input_text", text="hello")])
    reset = dict(type="sage.input.reset", event_id="reset")
    valid = [
        reset, dict(reset, reason="route change"),
        dict(handover, utterance_id=None, unless_replied_after=None),
        dict(inject, utterance_id=None, call_id=None, correction_of=None),
        grant,
        dict(type="conversation.item.create", event_id=None, item=message),
    ]
    for session in (dict(turn_detection=None), dict(turn_detection=dict(create_response=None)),
                    dict(audio=None), dict(audio=dict(input=None)),
                    dict(audio=dict(input=dict(turn_detection=None, transcription=None))),
                    dict(sage=dict(protocol=None, names=None))):
        valid.append(dict(type="session.update", session=session))
    invalid = [
        dict(reset, event_id=None), dict(reset, reason=1),
        dict(handover, event_id=None), dict(handover, ttl_ms=None), dict(handover, unless_replied=None),
        dict(inject, expires_ms=None), dict(inject, status=None),
        dict(type="session.update", session=dict(sage=dict(profile=None))),
        dict(type="session.update", session=dict(audio=dict(input=dict(turn_detection=False)))),
        dict(type="conversation.item.create", item=dict(type="function_call_output", call_id=None, output="")),
    ]
    for value in ("", 1):
        invalid.extend([dict(handover, unless_replied_after=value), dict(inject, call_id=value),
                        dict(inject, correction_of=value), dict(grant, sage=dict(held_id=value))])
    validate("client", valid, invalid)


def test_protocol():
    sent = asyncio.run(capture())
    assert len(sent) == 13 and all(e["event_id"] for e in sent)
    sent.extend([
        dict(type="session.update", session=dict(sage=dict(protocol="sage.2"), audio=dict(input=dict(
            transcription=dict(model="whisper-1"), turn_detection=dict(create_response=False))))),
        dict(type="conversation.item.truncate", item_id="item", content_index=0, audio_end_ms=1),
        dict(type="input_audio_buffer.commit"), dict(type="input_audio_buffer.clear"),
    ])
    invalid = [
        dict(type="conversation.item.create", item=dict(type="function_call_output", call_id="call")),
        dict(type="conversation.item.create", item=dict(type="message", content=[dict(type="input_image")])),
        dict(type="session.update", session=dict(turn_detection=dict(create_response=1))),
    ]
    for profile in (dict(agent=dict(name="x"*65)), dict(agent=dict(name="a", aliases=["x"]*9)),
                    dict(agent=dict(name="a"), about="x"*1001)):
        invalid.append(dict(type="session.update", session=dict(sage=dict(profile=profile))))
    validate("client", sent, invalid)
    missing = [dict(type=f"response.output_{kind}.delta", seq=1, item_id="i", response_id="r")
               for kind in ("audio", "audio_transcript")]
    error = dict(type="error", seq=1, error=dict(event_id="bad", code="invalid", message="Invalid"))
    validate("server", [error], [*missing, dict(error, error=dict(error["error"], event_id=1))])


if __name__ == "__main__":
    test_nullable_fields()
    test_protocol()
    print("PASS")
