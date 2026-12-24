"""Run a simulated phone or fit a private echo path."""
import argparse
import asyncio
import importlib
import json
import sys

from sage_assist import OpenAICompatibleDecider
from .acoustics import save_ir
from .metrics import failures, table
from .tts import PiperCommand
from .runner import run
from .scenario import load
from .transport import SageRealtimeTransport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="echo_only", help="built-in name or JSON file")
    parser.add_argument("--url", default="ws://127.0.0.1:18080/v1/realtime")
    parser.add_argument("--save-capture", metavar="DIR", help="save private audio and event logs for offline replay")
    parser.add_argument("--transport", help="module:factory accepting url")
    parser.add_argument("--tts-command")
    parser.add_argument("--tts-voice")
    parser.add_argument("--stt-delay", type=float)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--echo", choices=["raw", "cancelled"])
    parser.add_argument("--no-playback-reports", action="store_true")
    parser.add_argument("--ir", help="use a measured .npy including device delay")
    parser.add_argument("--active-assist", action="store_true",
                        help="enable supervision, promises and checks in always mode")
    parser.add_argument("--llm-url")
    parser.add_argument("--llm-key-env", metavar="NAME", help="read the LLM API key from NAME (default: no key)")
    parser.add_argument("--model", default="default")
    parser.add_argument("--estimate", nargs=3, metavar=("MIC", "REFERENCE", "OUTPUT"))
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--stop", type=float)
    args = parser.parse_args()
    if args.estimate:
        mic, reference, output = args.estimate
        save_ir(output, mic, reference, args.start, args.stop)
        return
    case = load(args.scenario)
    if args.stt_delay is not None:
        case["transcript_delay"] = args.stt_delay
    if args.seconds is not None:
        case["seconds"] = args.seconds
    if args.echo:
        case["settings"]["input"]["echo"] = args.echo
    if args.no_playback_reports:
        case["playback_reports"] = False
    if args.ir:
        case["acoustics"].update(mode="measured", path=args.ir, delay=0, gain=1)
    if args.transport:
        module, factory = args.transport.split(":")
        transport = getattr(importlib.import_module(module), factory)(args.url)
    else:
        decider = None
        if args.llm_url:
            decider = OpenAICompatibleDecider(args.llm_url, args.model, api_key_env=args.llm_key_env)
        transport = SageRealtimeTransport(args.url, decider, active_assist=args.active_assist)
    try:
        result = asyncio.run(run(case, transport, tts=PiperCommand(args.tts_command), voice=args.tts_voice,
                                 save_capture=args.save_capture))
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    print(table(result), file=sys.stderr)
    errors = failures(result, case.get("expect", {}))
    if errors:
        raise SystemExit("\n".join(f"FAILED {error}" for error in errors))


if __name__ == "__main__":
    main()
