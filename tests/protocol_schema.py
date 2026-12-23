"""Write the sage.2 JSON Schemas alongside the example traces."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/protocol"
STRING = {"type": "string"}
ID = {"type": "string", "minLength": 1}
NULLABLE = {"type": ["string", "null"]}
BOOL = {"type": "boolean"}
COUNT = {"type": "integer", "minimum": 0}
SEQ = {"type": "integer", "minimum": 1}
SAMPLES = {"type": ["array", "null"], "items": COUNT, "minItems": 2, "maxItems": 2}


def choices(*values):
    return {"enum": values}


def obj(optional=(), **fields):
    result = dict(type="object", properties=fields)
    required = [name for name in fields if name not in optional]
    if required:
        result["required"] = required
    return result


def client(kind, optional=(), **fields):
    return obj(optional, type={"const": kind}, event_id=ID, **fields)


def server(event_type, optional=(), **fields):
    return obj(optional, type={"const": event_type}, seq=SEQ, **fields)


def schemas():
    settings = dict(assists=choices("server", "client"), speak=choices("always", "never", "when_addressed"),
                    units=BOOL, mute=BOOL, input={"oneOf": [
                        obj(("cleaned_audio",), echo={"const": "cancelled"}, cleaned_audio={"const": False}),
                        obj(("cleaned_audio",), echo={"const": "raw"}, cleaned_audio={"enum": [False, True, "linear", "aec3"]})]})
    protocol = {"const": "sage.2"}
    metadata = obj(("reply_id", "command_id"), origin=choices("model", "handover"), utterance_id=NULLABLE,
                   reply_id=ID, command_id=ID)
    call = dict(call_id=ID, name={"const": "ask_agent"}, arguments=STRING, sage=metadata)
    source = {"oneOf": [obj(kind={"const": "model"}), obj(kind={"const": "result"}, call_id=ID),
                        obj(("command_id",), kind={"const": "inject"}, command_id=ID)]}
    seconds = dict(type="number", minimum=0)
    detection = obj(("interrupt_response",), interrupt_response=BOOL)
    audio = obj(("input",), input=obj(("turn_detection",), turn_detection=detection))
    profile = obj(("attention_s", "user", "abilities", "about", "tell_model", "context", "notes"),
                  attention_s=seconds, agent=obj(("aliases",), name=ID, aliases=dict(type="array", items=STRING)),
                  user=obj(("name", "role"), name=STRING, role=STRING),
                  abilities=STRING, about=STRING, tell_model=choices("none", "seed"),
                  context=choices("call", "meeting"), notes=STRING)
    yield "client", [
        client("input_audio_buffer.append", ("event_id",), audio=STRING),
        client("sage.playback", ("event_id", "queued_ms"), reply_id=ID, at_sample=COUNT,
               played_ms=seconds, queued_ms=seconds),
        client("sage.handover", ("utterance_id", "unless_replied", "unless_replied_after", "ttl_ms"),
               query=ID, utterance_id=NULLABLE, unless_replied=BOOL, unless_replied_after=ID, ttl_ms=dict(COUNT, maximum=600000)),
        client("sage.inject", ("status", "utterance_id", "expires_ms", "call_id", "correction_of"), correction_of=ID, query=ID, content=ID, status=STRING,
               utterance_id=NULLABLE, expires_ms=dict(COUNT, maximum=600000), call_id=ID),
        client("sage.quiet", on=BOOL), client("sage.mute", on=BOOL), client("sage.cancel", target=ID),
        client("sage.frames.clear", ("event_id",)), client("sage.keepalive", ("event_id",)),
        client("response.create", ("sage", "event_id"), sage=obj(("held_id",), held_id=ID)),
        client("response.cancel", ("event_id",)),
        client("session.update", ("event_id",), session=obj(("audio", "turn_detection", "sage"),
               audio=audio, turn_detection=detection,
               sage=obj((*settings, "attention_s", "names", "profile"), attention_s=seconds,
                        profile=profile, names=dict(type="array", items=STRING), **settings))),
    ]
    probability = dict(type="number", minimum=0, maximum=1)
    detector = dict(echo_fraction=probability, phase_peak=probability, near_end=BOOL,
                    coherence=probability, predicted_residual_rms=seconds, margin_db=dict(type="number"),
                    residual_band=choices("full", "80-300", "300-600"))
    evidence = obj(tuple(detector), **detector,
                   raw_rms=seconds, clean_rms=seconds, speech_probability=probability,
                   plain_probability=probability, plain_ms=COUNT, playing=BOOL,
                   playing_source=choices("report", "estimate"), aec=BOOL, echo_guard=BOOL)
    yield "server", [
        server("sage.command", ("reason", "reply_id", "call_id", "utterance_id", "text"), id=ID, input_seq=COUNT,
               status=choices("queued", "applied", "covered", "admitted", "expired", "rejected", "cancelled"),
               reason=STRING, reply_id=ID, call_id=ID, utterance_id=NULLABLE, text=STRING),
        server("sage.unit", evidence=evidence, input_seq=SEQ, n=SEQ, source=choices("audio", "filler", "text"), client_samples=SAMPLES,
               voice_measured=BOOL, voice_ms=COUNT, user_speaking=BOOL, utterance_id=NULLABLE, reply_id=NULLABLE,
               action=STRING, text=STRING, end_of_turn=BOOL, speech_done=BOOL, queued_audio_ms=COUNT, quiet=BOOL,
               forced=NULLABLE, admitted=dict(type="array", items=obj(kind=choices("result", "inject"), id=ID))),
        server("output_audio_buffer.cleared", response_id=NULLABLE, epoch=SEQ, reason=STRING),
        server("sage.utterance", ("ended_seq", "source"), source=choices("text"), utterance_id=ID, started_seq=SEQ, ended_seq=SEQ, client_samples=SAMPLES),
        dict(server("sage.reply.done", reply_id=ID, utterance_id=NULLABLE, text=STRING, last_seq=SEQ, source=source),
             oneOf=[dict(obj(reason=choices("completed")), **{"not": {"required": ["cause"]}}),
                    obj(reason=choices("interrupted"), evidence=evidence, cause=choices("barge_in", "model_gave_way", "talked_over_tail")),
                    obj(reason=choices("cancelled"), cause=choices("response_cancel", "mute", "sage_cancel", "speak_withdrawn", "session_closed"))]),
        dict(server("sage.reply_held", held_id=ID, utterance_id=NULLABLE, held_seq=SEQ,
                    expires_ms=dict(type="integer", minimum=1, maximum=20000)),
             oneOf=[dict(obj(kind=choices("model")), **{"not": {"required": ["call_id"]}}),
                    obj(kind=choices("result"), call_id=ID)]),
        server("sage.reply_dropped", held_id=ID, reason=choices("stale", "replaced", "muted", "granted")),
        server("sage.frames.cleared", dropped=COUNT),
        server("sage.context_trimmed", dropped_items=COUNT, kept_items=COUNT, kept_tokens=COUNT),
        server("sage.idle_warning", seconds_left=COUNT),
        server("sage.session_ending", reason=choices("idle", "max_seconds")),
        server("session.created", session=obj(sage=obj(protocol=protocol, capabilities=dict(type="array", items=ID),
               assists={"const": ["server", "client"]}, max_session_seconds=COUNT, idle_seconds=COUNT))),
        server("session.updated", session=obj(
               audio=obj(input=obj(turn_detection=obj(interrupt_response=BOOL))),
               sage=obj(("attention_s", "hosted_assist", "profile_set"), attention_s=seconds,
               interrupt_response=BOOL, profile_set=BOOL, protocol=protocol, quiet=BOOL, hosted_assist=BOOL,
               **dict(settings, assists=choices("server", "client", "none"))))),
        server("response.function_call_arguments.done", item_id=ID, response_id=ID, **call),
        server("response.output_item.done", response_id=ID, sage=metadata,
               item=obj(id=ID, type={"const": "function_call"}, **call)),
        dict(server("input_audio_buffer.cleaned", ("audio", "aec", "gap"),
                    client_samples=dict(SAMPLES, type="array"), audio=ID, aec={"const": False}, gap={"const": True}),
             oneOf=[{"required": ["audio"], "not": {"required": ["gap"]}},
                    {"required": ["gap"], "not": {"anyOf": [{"required": ["audio"]}, {"required": ["aec"]}]}}]),
        server("input_audio_buffer.speech_started", item_id=ID, audio_start_ms=COUNT),
        server("input_audio_buffer.speech_stopped", item_id=ID, audio_end_ms=COUNT),
        server("input_audio_buffer.committed", item_id=ID),
        server("response.output_item.added", response_id=ID, item=obj(id=ID)),
        server("response.created", response=obj(id=ID)),
        server("response.done", response=obj(id=ID)),
        server("error", error=obj(code=ID, message=STRING)),
        *[server("response.output_" + kind, response_id=ID, item_id=ID)
          for kind in ("audio.delta", "audio.done", "audio_transcript.delta", "audio_transcript.done")],
        server("conversation.item.input_audio_transcription.completed", item_id=ID, transcript=STRING),
    ]


def write():
    for direction, events in schemas():
        schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "sage.2 " + direction,
                  "oneOf": events}
        (ROOT / f"{direction}.schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write()
