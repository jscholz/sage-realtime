"""JSON Schema definitions for both directions of sage.2."""
from . import events as wire
from .profile import MAX_NAME, MAX_ALIASES, MAX_TEXT

STRING = {"type": "string"}
ID = {"type": "string", "minLength": 1}
OPTIONAL_ID = dict(ID, type=["string", "null"])
NULLABLE = {"type": ["string", "null"]}
BOOL = {"type": "boolean"}
COUNT = {"type": "integer", "minimum": 0}
SEQ = {"type": "integer", "minimum": 1}
SAMPLES = {"type": ["array", "null"], "items": COUNT, "minItems": 2, "maxItems": 2}


def choices(*values):
    return {"enum": list(values)}


def obj(optional=(), **fields):
    result = dict(type="object", properties=fields)
    required = [name for name in fields if name not in optional]
    if required:
        result["required"] = required
    return result


def client(kind, optional=(), **fields):
    event_id = OPTIONAL_ID if "event_id" in optional else ID
    return obj(optional, type={"const": kind}, event_id=event_id, **fields)


def server(event_type, optional=(), **fields):
    return obj(optional, type={"const": event_type}, seq=SEQ, **fields)


def schemas():
    settings = dict(assists=choices("server", "client"), speak=choices("always", "never", "when_addressed"),
                    units=BOOL, mute=BOOL, input={"oneOf": [
                        obj(("cleaned_audio", "echo_verify"), echo={"const": "cancelled"}, echo_verify=BOOL,
                            cleaned_audio={"const": False}),
                        obj(("echo_verify",), echo={"const": "cancelled"}, echo_verify={"const": True},
                            cleaned_audio={"enum": [True, "linear", "aec3"]}),
                        obj(("cleaned_audio", "echo_verify"), echo={"const": "raw"}, echo_verify=BOOL, cleaned_audio={"enum": [False, True, "linear", "aec3"]})]})
    protocol = {"const": wire.PROTOCOL}
    metadata = obj(("reply_id", "command_id"), origin=choices("model", "handover"), utterance_id=NULLABLE,
                   reply_id=ID, command_id=ID)
    call = dict(call_id=ID, name={"const": "ask_agent"}, arguments=STRING, sage=metadata)
    source = {"oneOf": [obj(kind={"const": "model"}), obj(kind={"const": "result"}, call_id=ID),
                        obj(("command_id",), kind={"const": "inject"}, command_id=ID)]}
    seconds = dict(type="number", minimum=0)
    detection = obj(("interrupt_response", "create_response"), interrupt_response=BOOL, create_response={"type": ["boolean", "null"]})
    detection["type"] = ["object", "null"]
    audio_input = obj(("turn_detection", "transcription"), turn_detection=detection,
                      transcription={"oneOf": [obj(model=ID), {"type": "null"}]})
    audio_input["type"] = ["object", "null"]
    audio = obj(("input",), input=audio_input)
    audio["type"] = ["object", "null"]
    short = dict(STRING, maxLength=MAX_NAME)
    text = dict(STRING, maxLength=MAX_TEXT)
    agent = obj(("aliases",), name=dict(short, minLength=1),
                aliases=dict(type="array", items=short, maxItems=MAX_ALIASES))
    user = obj(("name", "role"), name=short, role=short)
    profile = obj(("attention_s", "user", "abilities", "about", "tell_model", "context", "notes"),
                  attention_s=seconds, agent=agent, user=user, abilities=text, about=text,
                  tell_model=choices("none", "seed"), context=choices("call", "meeting"), notes=text)
    for fields in (agent, user, profile):
        fields["additionalProperties"] = False
    part = {"oneOf": [obj(type=choices("input_text", "text", "output_text"), text=STRING),
                      obj(type=choices("input_image"), image_url=ID)]}
    message = obj(("role",), type=choices("message"), role=choices("user", "assistant", "system", None),
                  content=dict(type="array", items=part, minItems=1))
    output = obj(type=choices("function_call_output"), call_id=ID, output=STRING)
    yield "client", [
        client(wire.CONVERSATION_ITEM_CREATE, ("event_id",), item={"oneOf": [message, output]}),
        client(wire.CONVERSATION_ITEM_TRUNCATE, ("event_id",), item_id=ID, content_index=COUNT, audio_end_ms=COUNT),
        client(wire.INPUT_AUDIO_BUFFER_COMMIT, ("event_id",)),
        client(wire.INPUT_AUDIO_BUFFER_CLEAR, ("event_id",)),
        client(wire.INPUT_AUDIO_BUFFER_APPEND, ("event_id",), audio=STRING),
        client(wire.SAGE_PLAYBACK, ("event_id", "queued_ms"), reply_id=ID, at_sample=COUNT,
               played_ms=seconds, queued_ms=seconds),
        client(wire.SAGE_HANDOVER, ("utterance_id", "unless_replied", "unless_replied_after", "ttl_ms"),
               query=ID, utterance_id=NULLABLE, unless_replied=BOOL, unless_replied_after=OPTIONAL_ID, ttl_ms=dict(COUNT, maximum=600000)),
        client(wire.SAGE_INJECT, ("status", "utterance_id", "expires_ms", "call_id", "correction_of"), correction_of=OPTIONAL_ID, query=ID, content=ID, status=STRING,
               utterance_id=NULLABLE, expires_ms=dict(COUNT, maximum=600000), call_id=OPTIONAL_ID),
        client(wire.SAGE_QUIET, on=BOOL), client(wire.SAGE_MUTE, on=BOOL), client(wire.SAGE_CANCEL, target=ID),
        client(wire.SAGE_FRAMES_CLEAR, ("event_id",)), client(wire.SAGE_KEEPALIVE, ("event_id",)),
        client(wire.RESPONSE_CREATE, ("sage", "event_id"), sage=obj(("held_id",), held_id=OPTIONAL_ID)),
        client(wire.RESPONSE_CANCEL, ("event_id",)),
        client(wire.SESSION_UPDATE, ("event_id",), session=obj(("audio", "turn_detection", "sage"),
               audio=audio, turn_detection=detection,
               sage=obj((*settings, "attention_s", "names", "profile", "protocol", "interrupt_response"),
                        protocol=choices(wire.PROTOCOL, None), interrupt_response=BOOL, attention_s=seconds,
                        profile=profile, names=dict(type=["array", "null"], items=STRING), **settings))),
    ]
    probability = dict(type="number", minimum=0, maximum=1)
    detector = dict(playout_offset_ms=dict(type="number"), playout_offset_reports=COUNT,
                    echo_delay_ms=dict(type=["number", "null"]), echo_delay_confidence=probability,
                    render_rms=seconds, echo_fraction=probability, phase_peak=probability, near_end=BOOL,
                    coherence=probability, predicted_residual_rms=seconds, margin_db=dict(type="number"),
                    residual_band=choices("full", "80-300", "300-600"))
    evidence = obj(tuple(detector), **detector,
                   raw_rms=seconds, clean_rms=seconds, speech_probability=probability,
                   plain_probability=probability, plain_ms=COUNT, playing=BOOL,
                   playing_source=choices("report", "estimate"), aec=BOOL, echo_guard=BOOL)
    yield "server", [
        server(wire.SAGE_COMMAND, ("reason", "reply_id", "call_id", "utterance_id", "text"), id=ID, input_seq=COUNT,
               status=choices("queued", "applied", "covered", "admitted", "expired", "rejected", "cancelled"),
               reason=STRING, reply_id=ID, call_id=ID, utterance_id=NULLABLE, text=STRING),
        server(wire.SAGE_INPUT_ECHO_CHANGED, **{"from": choices("cancelled")}, to=choices("raw"),
               reason=choices("claim_failed"), evidence=obj(hits=SEQ, window_s=SEQ, raw_rms=seconds,
                                                           coherence=probability, near_end={"const": False})),
        server(wire.SAGE_UNIT, evidence=evidence, input_seq=SEQ, n=SEQ, source=choices("audio", "filler", "text"), client_samples=SAMPLES,
               voice_measured=BOOL, voice_ms=COUNT, user_speaking=BOOL, utterance_id=NULLABLE, reply_id=NULLABLE,
               action=STRING, text=STRING, end_of_turn=BOOL, speech_done=BOOL, queued_audio_ms=COUNT, quiet=BOOL,
               forced=NULLABLE, admitted=dict(type="array", items=obj(kind=choices("result", "inject"), id=ID))),
        server(wire.OUTPUT_AUDIO_BUFFER_CLEARED, response_id=NULLABLE, epoch=SEQ, reason=STRING),
        server(wire.SAGE_UTTERANCE, ("ended_seq", "source"), source=choices("text"), utterance_id=ID, started_seq=SEQ, ended_seq=SEQ, client_samples=SAMPLES),
        dict(server(wire.SAGE_REPLY_DONE, reply_id=ID, utterance_id=NULLABLE, text=STRING, last_seq=SEQ, source=source),
             oneOf=[dict(obj(reason=choices("completed")), **{"not": {"required": ["cause"]}}),
                    obj(reason=choices("interrupted"), evidence=evidence, cause=choices("barge_in", "model_gave_way", "talked_over_tail")),
                    obj(reason=choices("cancelled"), cause=choices("response_cancel", "mute", "sage_cancel", "speak_withdrawn", "session_closed"))]),
        dict(server(wire.SAGE_REPLY_HELD, held_id=ID, utterance_id=NULLABLE, held_seq=SEQ,
                    expires_ms=dict(type="integer", minimum=1, maximum=20000)),
             oneOf=[dict(obj(kind=choices("model")), **{"not": {"required": ["call_id"]}}),
                    obj(kind=choices("result"), call_id=ID)]),
        server(wire.SAGE_REPLY_DROPPED, held_id=ID, reason=choices("stale", "replaced", "muted", "granted")),
        server(wire.SAGE_FRAMES_CLEARED, dropped=COUNT),
        server(wire.SAGE_CONTEXT_TRIMMED, dropped_items=COUNT, kept_items=COUNT, kept_tokens=COUNT),
        server(wire.SAGE_IDLE_WARNING, seconds_left=COUNT),
        server(wire.SAGE_SESSION_ENDING, reason=choices("idle", "max_seconds")),
        server(wire.SESSION_CREATED, session=obj(sage=obj(protocol=protocol, capabilities=dict(type="array", items=ID),
               assists={"const": ["server", "client"]}, max_session_seconds=COUNT, idle_seconds=COUNT))),
        server(wire.SESSION_UPDATED, ("event_id",), event_id=ID, session=obj(
               audio=obj(input=obj(turn_detection=obj(interrupt_response=BOOL))),
               sage=obj(("attention_s", "hosted_assist", "profile_set"), attention_s=seconds,
               interrupt_response=BOOL, profile_set=BOOL, protocol=protocol, quiet=BOOL, hosted_assist=BOOL,
               **dict(settings, assists=choices("server", "client", "none"))))),
        server(wire.RESPONSE_FUNCTION_CALL_ARGUMENTS_DONE, item_id=ID, response_id=ID, **call),
        server(wire.RESPONSE_OUTPUT_ITEM_DONE, response_id=ID, sage=metadata,
               item=obj(id=ID, type={"const": "function_call"}, **call)),
        dict(server(wire.INPUT_AUDIO_BUFFER_CLEANED, ("audio", "aec", "gap"),
                    client_samples=dict(SAMPLES, type="array"), audio=ID, aec={"const": False}, gap={"const": True}),
             oneOf=[{"required": ["audio"], "not": {"required": ["gap"]}},
                    {"required": ["gap"], "not": {"anyOf": [{"required": ["audio"]}, {"required": ["aec"]}]}}]),
        server(wire.INPUT_AUDIO_BUFFER_SPEECH_STARTED, item_id=ID, audio_start_ms=COUNT),
        server(wire.INPUT_AUDIO_BUFFER_SPEECH_STOPPED, item_id=ID, audio_end_ms=COUNT),
        server(wire.INPUT_AUDIO_BUFFER_COMMITTED, item_id=ID),
        server(wire.RESPONSE_OUTPUT_ITEM_ADDED, response_id=ID, item=obj(id=ID)),
        server(wire.RESPONSE_CREATED, response=obj(id=ID)),
        server(wire.RESPONSE_DONE, response=obj(id=ID)),
        server(wire.ERROR, error=obj(("event_id",), event_id=ID, code=ID, message=STRING)),
        server(wire.RESPONSE_OUTPUT_AUDIO_DELTA, response_id=ID, item_id=ID, delta=STRING),
        server(wire.RESPONSE_OUTPUT_AUDIO_DONE, response_id=ID, item_id=ID),
        server(wire.RESPONSE_OUTPUT_AUDIO_TRANSCRIPT_DELTA, response_id=ID, item_id=ID, delta=STRING),
        server(wire.RESPONSE_OUTPUT_AUDIO_TRANSCRIPT_DONE, response_id=ID, item_id=ID, transcript=STRING),
        server(wire.CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_COMPLETED, item_id=ID, transcript=STRING),
    ]
