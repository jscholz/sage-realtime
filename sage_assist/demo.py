"""Stream a WAV to Sage and print the conversation and client decisions."""
import argparse
import asyncio
from contextlib import suppress

from . import Assist, OpenAICompatibleDecider, WhisperTranscriber, reference_agent


def read_wav(path):
    import numpy as np
    import soundfile as sf

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if rate != 24000:
        mono = np.interp(np.arange(0, len(mono), rate / 24000), np.arange(len(mono)), mono)
    return np.clip(mono * 32768, -32768, 32767).astype("<i2").tobytes()


def show(event):
    kind = event["type"]
    if kind == "sage.reply.done":
        print("Sage:", event["text"], flush=True)
    elif kind == "assist.transcript":
        print("You:", event["text"], flush=True)
    elif kind in ("sage.command", "error", "sage.reply_held") or kind.startswith("assist."):
        print(event, flush=True)


async def main(args):
    pcm = read_wav(args.wav)
    llm = OpenAICompatibleDecider(args.llm_url, args.model, api_key_env=args.llm_key_env)
    stt = WhisperTranscriber(args.whisper, device=args.device, language=args.language)
    assist = await Assist.connect(args.server, stt, llm, agent=reference_agent(llm), names=args.name, log=show)
    await stream_wav(assist, pcm, args.wait)


async def stream_wav(assist, pcm, wait, frames=()):
    link = assist.link

    async def stream():
        # Send a complete last second and a listen unit. Sage supplies filler after that.
        data = pcm + bytes((-len(pcm)) % 48000 + 48000)
        start = asyncio.get_running_loop().time()
        images = iter(frames)
        image = next(images, None)
        for offset in range(0, len(data), 4800):
            while image and image[0] <= offset / 48000:
                await assist.frame(image[1].read_bytes())
                image = next(images, None)
            await assist.append(data[offset:offset + 4800])
            await asyncio.sleep(start + (offset + 4800) / 48000 - asyncio.get_running_loop().time())
        await asyncio.sleep(wait)

    reader = asyncio.create_task(assist.run())
    sender = asyncio.create_task(stream())
    try:
        done, _ = await asyncio.wait([reader, sender], return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in (reader, sender):
            task.cancel()
        await asyncio.gather(reader, sender, return_exceptions=True)
        await link.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="ws://host:port or full Realtime URL")
    parser.add_argument("--llm-url", required=True, help="OpenAI-compatible base URL including /v1")
    parser.add_argument("--model", default="local")
    parser.add_argument("--llm-key-env", metavar="NAME", help="name of an environment variable holding the LLM's API key (kept off the command line)")
    parser.add_argument("--whisper", default="small.en", help="local directory or faster-whisper model name")
    parser.add_argument("--language", default="en", help="Whisper language code")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--name", action="append", default=[], help="only grant replies when addressed")
    parser.add_argument("--wav", required=True)
    parser.add_argument("--wait", type=float, default=30, help="seconds to listen after the recording")
    with suppress(KeyboardInterrupt):
        asyncio.run(main(parser.parse_args()))
