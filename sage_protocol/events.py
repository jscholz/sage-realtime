"""sage.2 event names, negotiated capabilities and wire helpers."""
import base64
import json

PROTOCOL = "sage.2"
CAPABILITIES = ["playback_ack", "speak_control", "context_seed", "frames_clear", "idle_warning", "commands", "handover", "quiet", "mute", "inject", "units", "replies", "utterances"]
HOSTED_CAPABILITY = "assist_hosted"
ECHO_CAPABILITIES = ["echo_cancel", "cleaned_audio", "echo_verify"]

CONVERSATION_ITEM_CREATE = "conversation.item.create"
CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_COMPLETED = "conversation.item.input_audio_transcription.completed"
CONVERSATION_ITEM_TRUNCATE = "conversation.item.truncate"
ERROR = "error"
INPUT_AUDIO_BUFFER_APPEND = "input_audio_buffer.append"
INPUT_AUDIO_BUFFER_CLEANED = "input_audio_buffer.cleaned"
INPUT_AUDIO_BUFFER_CLEAR = "input_audio_buffer.clear"
INPUT_AUDIO_BUFFER_COMMIT = "input_audio_buffer.commit"
INPUT_AUDIO_BUFFER_COMMITTED = "input_audio_buffer.committed"
INPUT_AUDIO_BUFFER_SPEECH_STARTED = "input_audio_buffer.speech_started"
INPUT_AUDIO_BUFFER_SPEECH_STOPPED = "input_audio_buffer.speech_stopped"
OUTPUT_AUDIO_BUFFER_CLEARED = "output_audio_buffer.cleared"
RESPONSE_CANCEL = "response.cancel"
RESPONSE_CREATE = "response.create"
RESPONSE_CREATED = "response.created"
RESPONSE_DONE = "response.done"
RESPONSE_FUNCTION_CALL_ARGUMENTS_DONE = "response.function_call_arguments.done"
RESPONSE_OUTPUT_AUDIO_DELTA = "response.output_audio.delta"
RESPONSE_OUTPUT_AUDIO_DONE = "response.output_audio.done"
RESPONSE_OUTPUT_AUDIO_TRANSCRIPT_DELTA = "response.output_audio_transcript.delta"
RESPONSE_OUTPUT_AUDIO_TRANSCRIPT_DONE = "response.output_audio_transcript.done"
RESPONSE_OUTPUT_ITEM_ADDED = "response.output_item.added"
RESPONSE_OUTPUT_ITEM_DONE = "response.output_item.done"
SAGE_CANCEL = "sage.cancel"
SAGE_COMMAND = "sage.command"
SAGE_CONTEXT_TRIMMED = "sage.context_trimmed"
SAGE_FRAMES_CLEAR = "sage.frames.clear"
SAGE_FRAMES_CLEARED = "sage.frames.cleared"
SAGE_HANDOVER = "sage.handover"
SAGE_IDLE_WARNING = "sage.idle_warning"
SAGE_INPUT_ECHO_CHANGED = "sage.input.echo_changed"
SAGE_INJECT = "sage.inject"
SAGE_KEEPALIVE = "sage.keepalive"
SAGE_MUTE = "sage.mute"
SAGE_PLAYBACK = "sage.playback"
SAGE_QUIET = "sage.quiet"
SAGE_REPLY_DONE = "sage.reply.done"
SAGE_REPLY_DROPPED = "sage.reply_dropped"
SAGE_REPLY_HELD = "sage.reply_held"
SAGE_SESSION_ENDING = "sage.session_ending"
SAGE_UNIT = "sage.unit"
SAGE_UTTERANCE = "sage.utterance"
SESSION_CREATED = "session.created"
SESSION_UPDATE = "session.update"
SESSION_UPDATED = "session.updated"


def append_event(pcm: bytes) -> dict:
    return dict(type=INPUT_AUDIO_BUFFER_APPEND, audio=base64.b64encode(pcm).decode())


def playback_event(reply_id, played_ms, at_sample, queued_ms=None):
    report = dict(type=SAGE_PLAYBACK, reply_id=reply_id, played_ms=played_ms, at_sample=at_sample)
    if queued_ms is not None:
        report["queued_ms"] = queued_ms
    return report


def call_request(event, *, required=True):
    """Bench requires a request, while Assist handles missing requests as failed calls."""
    if required:
        return json.loads(event["arguments"])["request"]
    return json.loads(event.get("arguments", "{}")).get("request")


def output_item(call_id, output):
    return dict(type="function_call_output", call_id=call_id, output=json.dumps(output))


def error_id(event):
    detail = event.get("error")
    nested = detail.get("event_id") if isinstance(detail, dict) else None
    return nested or event.get("event_id")
