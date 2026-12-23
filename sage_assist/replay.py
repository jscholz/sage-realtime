"""Replay a recorded call through a client-owned Assist."""
import argparse
import asyncio
import json
from contextlib import nullcontext
from pathlib import Path

from . import Assist, ExternalTranscripts, OpenAICompatibleDecider, Profile, Transcript, WhisperTranscriber, reference_agent
from .observations import TranscriptMatcher
from .demo import read_wav, stream_wav


def timed_transcripts(path, source):
    """Match transcript midpoints in WAV seconds to the server's sample clock."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    matcher = TranscriptMatcher()
    submit = source.submit if isinstance(source, ExternalTranscripts) else source

    def observe(event):
        matched = matcher.observe(event, rows)
        text = " ".join(line["text"] for line in matched)
        if text:
            submit(Transcript(event["utterance_id"], text))

    return observe


async def replay(args, trace):
    def log(event):
        line = json.dumps(event, ensure_ascii=False)
        print(line, flush=True)
        if trace:
            print(line, file=trace, flush=True)

    pcm = read_wav(args.wav)
    profile = Profile(**json.loads(args.profile.read_text())) if args.profile else None
    frames = sorted((float(p.stem), p) for p in args.frames.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg")) if args.frames else []
    if args.whisper and not args.whisper.is_dir():
        raise ValueError("--whisper needs a local model directory")
    stt = WhisperTranscriber(str(args.whisper), device=args.whisper_device, compute_type="int8" if args.whisper_device == "cpu" else "default") if args.whisper else ExternalTranscripts()
    llm = OpenAICompatibleDecider(args.llm_url, args.model, api_key_env=args.llm_key_env) if args.llm_url else None

    feed = timed_transcripts(args.transcripts, lambda t: assist.observe_transcript(t)) if args.transcripts else None

    def observe(event):
        if feed:
            feed(event)
        if event["type"] in ("session.updated", "sage.utterance", "response.function_call_arguments.done",
                             "sage.reply_dropped"):
            log(event)

    assist = await Assist.connect(args.server, stt, llm, profile=profile, camera=bool(frames),
                                  agent=reference_agent(llm) if llm else None,
                                  settings=dict(speak=args.speak), names=None if args.speak == "never" else (),
                                  log=log, on_event=observe)
    await stream_wav(assist, pcm, args.wait, frames)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True)
    p.add_argument("--wav", required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--transcripts", type=Path, help="JSONL with start, end (seconds) and text")
    source.add_argument("--whisper", type=Path, help="local Whisper model directory")
    p.add_argument("--whisper-device", default="auto",
                   help="cpu, cuda or auto; use cpu when the server shares this GPU (its memory guard counts other processes)")
    p.add_argument("--profile", type=Path)
    p.add_argument("--frames", type=Path, help="directory of JPEGs named by seconds from WAV start")
    p.add_argument("--speak", choices=("always", "never"), default="always")
    p.add_argument("--trace", type=Path)
    p.add_argument("--llm-url", help="OpenAI-compatible base URL for supervision, checks and reference answers")
    p.add_argument("--llm-key-env", metavar="NAME", help="read the LLM API key from NAME (default: no key)")
    p.add_argument("--model", default="local")
    p.add_argument("--wait", type=float, default=30)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    with args.trace.open("w") if args.trace else nullcontext() as trace:
        asyncio.run(replay(args, trace))
