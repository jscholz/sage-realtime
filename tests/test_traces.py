#!/usr/bin/env python3
"""Replay both transports against tests/traces. See TRACES.md."""
import argparse
import asyncio
import base64
import difflib
import json
from pathlib import Path
from unittest.mock import Mock, patch

import protocol_schema
from trace_harness import Models, Scenario, Second, Service, realtime, replay

TRACES = Path(__file__).with_name("traces")
QUESTION = "What is the capital of France?"
ANSWER = "Paris."
VOICE = Second(user_speaking=True, plain_ms=720)
LISTEN = Second()
AUDIO = (0.0, 0.25, -0.25, 0.0) * 6


def say(text, **kwargs):
    return Second("speak", text, end_of_turn=True, audio=AUDIO, **kwargs)


# Only speaks when a result actually reaches the model.
RESULT = Second("result", end_of_turn=True, audio=AUDIO)


def scenarios():
    return dict(
        direct=Scenario([VOICE, LISTEN, say(ANSWER)], (QUESTION,), (None,)),
        delegate=Scenario([VOICE, LISTEN, LISTEN, RESULT], (QUESTION,), (QUESTION,), (ANSWER,)),
        model_delegate=Scenario([VOICE, Second("delegate", query=QUESTION), RESULT],
                                (QUESTION,), (), (ANSWER,)),
        confirmed=Scenario([VOICE, say(ANSWER), LISTEN, LISTEN], (QUESTION,), (QUESTION,), ("Paris.\nCONFIRMED",)),
        correction=Scenario([VOICE, say("Lyon."), RESULT], (QUESTION,), (QUESTION,), ("Paris.\nActually, it's Paris.",)),
        promise=Scenario([VOICE, LISTEN, say("Let me check."), LISTEN, Second(delay=1.1), RESULT],
                         (QUESTION,), (None, QUESTION), (ANSWER,)),
        held=Scenario([VOICE, say(ANSWER), say(ANSWER, controls=(dict(type="grant"),)), say("Another reply."), LISTEN, LISTEN, LISTEN],
                      (QUESTION,), (None,), speak="never"),
        addressed=Scenario([VOICE, say(ANSWER), say(ANSWER)], ("Hey Robin, " + QUESTION,), (None,),
                           speak="when_addressed", names=("Robin",)),
        noise=Scenario([Second(user_speaking=True, plain_ms=40), LISTEN], ("You",)),
        interrupt=Scenario([say("Here's a story.", speech_done=False),
                            Second(user_speaking=True, plain_ms=650, delay=0.1), LISTEN, say("Okay.")],
                           ("Stop please.",), (None,)),
        controls=Scenario([
            say("Muted.", controls=(dict(type="units", on=True), dict(type="quiet", on=True))),
            say("Ready.", controls=(dict(type="quiet", on=False),)),
            Second(controls=(dict(type="handover", query=QUESTION),)),
            RESULT,
            Second("result", end_of_turn=True, audio=AUDIO, controls=(dict(type="inject", event_id="note", query="note", content="One more thing."),)),
            Second(controls=(dict(type="units", on=False),)),
        ], answers=(ANSWER,)),
    )


def client_cases():
    def client(*steps, **options):
        return Scenario(list(steps), assists="client", **options)

    def hand(key, uid="utt_1", **options):
        return dict(type="handover", event_id=key, query=QUESTION, utterance_id=uid, **options)

    def inject(key, **options):
        return dict(type="inject", event_id=key, content=ANSWER, query=QUESTION, **options)

    def update(**options):
        return dict(type="session.update", session=dict(sage=options))

    quiet = dict(type="quiet", on=True)
    resume = dict(type="quiet", on=False)
    mute = dict(type="mute", on=True)
    unmute = dict(type="mute", on=False)
    grant = dict(type="grant")
    first = dict(grant, held_id="first")
    retry = hand("retry", unless_replied_after="item_2")
    return dict(
        prime_audio=client(VOICE, LISTEN, seeds=("Guide",), speak="never"),
        prime_text=client(Second(typed=QUESTION, delay=0, controls=(
            # A partial append makes Realtime text live without stepping audio.
            dict(type="input_audio_buffer.append", audio=base64.b64encode(bytes(480)).decode()),
        )), say(ANSWER)),
        echo_changed=client(say(ANSWER), *(Second(delay=.1) for _ in range(3))),
        cleaned_audio=client(trailing=(
            update(input=dict(echo="raw", cleaned_audio=True)),
            dict(type="input_audio_buffer.append", audio=base64.b64encode(bytes(482)).decode()),
        )),
        withdrawal=client(Second("speak", "First", audio=AUDIO), Second(controls=(update(speak="never"),)),
                          Second("speak", "Second", audio=AUDIO, controls=(update(speak="always"),))),
        transit=client(VOICE, Second("speak", "It's", audio=AUDIO),
                       say(" Paris.", controls=(hand("check", unless_replied=True),)), LISTEN,
                       Second(controls=(hand("check", unless_replied=True),))),
        promise_retry=client(VOICE, say("Let me check."), Second(controls=(hand("ask", unless_replied=True),)),
                             Second(controls=(retry,)), RESULT, answers=(ANSWER,)),
        later_reply=client(VOICE, say("Let me check."), say(ANSWER), Second(controls=(retry,))),
        native_race=client(VOICE, LISTEN, VOICE, Second("speak", "Checking"),
                           Second("delegate", query=QUESTION, controls=(hand("old"), hand("same", "utt_3"))),
                           RESULT, LISTEN, RESULT, Second(controls=(hand("late", "utt_3"),)),
                           answers=("New.", "Old.")),
        same_query=client(VOICE, Second(controls=(hand("a"), hand("a"), hand("b"))), RESULT, LISTEN,
                          answers=("One.",)),
        mute_queue=client(VOICE, Second("delegate", query=QUESTION),
                          Second(controls=(inject("drop"), mute, hand("wait", None), grant)),
                          say("Silent."), Second("result", end_of_turn=True, controls=(unmute,)),
                          LISTEN, RESULT, answers=("Kept.", "Later.")),
        muted_arrival=client(VOICE, Second("delegate", query=QUESTION), Second(controls=(mute,)), LISTEN,
                             Second("result", end_of_turn=True, controls=(unmute,)), answers=("Kept.",), answer_delay=1.5),
        mute_stale=client(VOICE, Second("delegate", query=QUESTION), Second(controls=(mute,)), VOICE,
                          Second(controls=(unmute,)), answers=("Old.",)),
        mute_reply=client(VOICE, Second("speak", "Stop", audio=AUDIO), say("now", controls=(mute,)),
                          say("Still muted"), say("Back.", controls=(update(mute=False),))),
        quiet_queue=client(VOICE, Second("speak", "Hello"), say(" there.", controls=(quiet,)),
                           Second(controls=(hand("h"), inject("i"), grant)), say("Silent"),
                           Second("result", end_of_turn=True, controls=(resume,)), LISTEN, RESULT, answers=("Later.",)),
        superseded=client(VOICE, LISTEN, Second(user_speaking=True, controls=(inject("old", utterance_id="utt_1"),)),
                          Second(controls=(inject("too_late", utterance_id="utt_1"),))),
        deadlines=client(Second(controls=(quiet, hand("h", None, ttl_ms=400), inject("i", expires_ms=400))),
                         Second(delay=0.6, controls=(resume,))),
        cancel=client(Second("speak", "Stop"), Second(controls=(inject("i"), hand("h", None),
                      dict(type="cancel", target="h"), dict(type="response.cancel"))), RESULT,
                      Second(controls=(dict(type="cancel", target="i"),))),
        cancel_inject=client(Second(defer=True, controls=(inject("wait"),)),
                             Second(controls=(dict(type="cancel", target="wait"),)), LISTEN),
        deferred=client(Second(defer=True, controls=(inject("wait"),)), Second(controls=(mute,)), Second(controls=(unmute,))),
        stale_grant=client(VOICE, say("Held"), say("New", user_speaking=True), say("Silent", controls=(first,)),
                           say("Granted", controls=(grant,)), say("Held again"), Second(controls=(mute,)), speak="never"),
        granted_call=client(VOICE, say("Held"), Second("delegate", query=QUESTION, controls=(first,)), RESULT,
                            say("Needs permission"), answers=(ANSWER,), speak="never"),
        held_result=client(Second("delegate", query=QUESTION), Second(controls=(update(speak="never"),)),
                           Second("result", end_of_turn=True, controls=(first,)), answers=(ANSWER,)),
        settings=client(VOICE, Second(controls=(update(assists="server", mute=True), update(speak="when_addressed"),
                        update(assists="bad"), update(units=True), grant, dict(type="quiet", event_id=None, on=True))),
                        say("Ready."), Second(typed="Hello"), LISTEN),
        before_audio=client(Second(user_speaking=True, controls=(update(assists="server"), update(assists="client", mute=True))),
                            say("Quiet."), say("Ready.", controls=(unmute,))),
        extras=client(Second(controls=(dict(type="keepalive"), dict(type="frames.clear"), dict(type="frames.clear")))),
        duplicate_inject=client(Second("result", end_of_turn=True, controls=(inject("i"), inject("i"))),
                                Second(controls=(inject("i"),))),
        revoke_grant=client(say("Held"), say("No", controls=(grant, mute)), say("Held", controls=(unmute,)), speak="never"),
        held_timeout=client(say("Held"), Second(delay=21, controls=(first,)), speak="never"),
        result_timeout=client(Second("delegate", query=QUESTION), Second(controls=(update(speak="never"),)),
                              Second(delay=21, controls=(first,)), LISTEN, answers=(ANSWER,)),
        alignment=client(VOICE, Second(filler=True, delay=1.6), LISTEN),
    )


def test_warm_up():
    history = dict(type="conversation.item.create", item=dict(
        type="message", content=[dict(type="input_text", text="Earlier note")]))
    update = dict(type="session.update", session=dict(sage=dict(
        profile=dict(agent=dict(name="Robin"), tell_model="seed"))))
    case = Scenario([Second(controls=(history, update)), LISTEN], assists="client",
                    seeds=("Robin", "Earlier note"))
    # The harness checks each forced listen and its position relative to the seeds.
    for count in (0, 1, 4):
        replay(case, "/v1/realtime", cfg=dict(Service.cfg, prime_silence_units=count))


def test_meeting():
    # Grant at second 3. The hosted decider returns just before second 10.
    complete = Models.complete

    async def delayed(model, *args, **kwargs):
        if model.decisions and model.decisions[0] == QUESTION:
            await asyncio.sleep(7.5)
        return await complete(model, *args, **kwargs)

    for owner in ("server", "client"):
        for granted in (True, False):
            hosted = owner == "server"
            grant = dict(type="grant", held_id="first") if hosted else dict(type="grant")
            hand = dict(type="handover", utterance_id="utt_1", query=QUESTION)
            steps = [Second(user_speaking=True, plain_ms=720, controls=(dict(type="units", on=True),)),
                     say("Held") if granted else LISTEN,
                     Second(controls=(grant,) if granted else ())] + [LISTEN] * 6
            steps.append(Second(controls=() if hosted and granted else (hand,)))
            for _ in range(3):
                steps.extend([LISTEN] * 5 + [VOICE, say("Later")])
            steps.extend([LISTEN, LISTEN, Second(delay=1.1, action="result" if granted else "listen",
                                                end_of_turn=True, audio=AUDIO)])
            if not granted:
                steps.extend([VOICE, say("Newest")])
            count = 4 if granted else 5
            case = Scenario(steps, (QUESTION,) * count if hosted else (),
                            ((QUESTION if granted else None,) + (None,) * (count - 1)) if hosted else (),
                            (ANSWER,), speak="never", assists=owner, answer_delay=24)
            with patch.object(Models, "complete", delayed):
                events = replay(case, "/v1/realtime")
            call, = [e for e in events if e["type"] == "response.function_call_arguments.done"]
            assert call["sage"]["origin"] == "handover"
            holds = [e for e in events if e["type"] == "sage.reply_held"]
            assert len([e for e in holds if e["utterance_id"] != "utt_1"]) >= 3
            replies = [e for e in events if e["type"] == "sage.reply.done"]
            admissions = [(e["input_seq"], item) for e in events if e["type"] == "sage.unit" for item in e["admitted"]]
            if granted:
                assert admissions == [(34, dict(kind="result", id=call["call_id"]))]
                reply, = replies
                assert reply["source"] == dict(kind="result", call_id=call["call_id"])
                assert reply["utterance_id"] == "utt_1" and reply["last_seq"] == 34 and reply["text"] == ANSWER
                assert any(e["type"] == "response.output_audio.delta" for e in events)
                assert len([e for e in events if e.get("reason") == "granted"]) == 1
            else:
                assert not replies and not admissions
                offer, = [e for e in holds if e["utterance_id"] == "utt_1"]
                assert offer["held_seq"] == 34
                assert offer["kind"] == "result" and offer["call_id"] == call["call_id"]
                assert not any(e["type"] == "sage.reply_dropped" and e["held_id"] == offer["held_id"] for e in events)


async def hosted_events():
    """Exercise infrequent adapter events without waiting for a real idle timeout."""
    events = []
    link = Mock(offer=events.append)
    service = Service(Scenario([]))
    service.reference = Mock()
    with patch("sage_realtime.echo.available", return_value=True):
        adapter = realtime.LocalEvents(link, service, "example", "default", 24000)
    await adapter.send(dict(type="context_trimmed", dropped_items=1, kept_items=2, kept_tokens=24))
    await adapter.send(dict(type="heard", utterance_id="utt_1", text=QUESTION))
    await adapter.send(dict(type="idle_warning", seconds_left=10))
    await adapter.send(dict(type="bye", reason="idle"))
    return events


def compare(record=False):
    test_warm_up()
    test_meeting()
    ok = True
    if record:
        protocol_schema.write()
    emitted = asyncio.run(hosted_events())
    published = {e["type"] for e in emitted}
    extra = protocol_schema.ROOT / "traces/hosted_events.realtime.jsonl"
    lines = "".join(json.dumps(event, sort_keys=True) + "\n" for event in emitted)
    if record:
        extra.write_text(lines, encoding="utf-8")
    assert extra.read_text(encoding="utf-8") == lines
    for name, case in {**scenarios(), **client_cases()}.items():
        for transport, path in (("ws", "/ws"), ("realtime", "/v1/realtime")):
            if name in ("held_timeout", "result_timeout") and transport == "realtime":
                continue  # the demo can pause input without filler
            if name in ("alignment", "cleaned_audio", "echo_changed") and transport == "ws":
                continue
            file = TRACES / f"{name}.{transport}.jsonl"
            # Keep capability fixtures identical with and without the optional wheel.
            with patch("sage_realtime.echo.available", return_value=True):
                if name in ("cleaned_audio", "echo_changed"):
                    # Deterministic frame passthrough without the optional native module.
                    backend = Mock()
                    backend.rtc.AudioFrame.side_effect = lambda data, *_: Mock(data=data)
                    # Keep native DSP out of the wire fixture. The socket tests
                    # exercise actual detection against convolved speech.
                    def score(clean, raw, remaining, *, observe):
                        return lambda playing: dict(raw_rms=.05, clean_rms=.05, aec=False,
                                                   coherence=.9, near_end=False) if playing else dict(raw_rms=0., clean_rms=0., aec=False)

                    with patch.dict("sys.modules", livekit=backend), patch(
                            "sage_realtime.echo.EchoCanceller.prepare_levels", side_effect=score):
                        events = replay(case, path)
                else:
                    events = replay(case, path)
            if name in ("prime_audio", "prime_text"):
                with patch("sage_realtime.echo.available", return_value=True):
                    for count in (0, 3):
                        cfg = dict(Service.cfg, prime_silence_units=count)
                        assert replay(case, path, cfg=cfg, batched=True) == events
                units = [e for e in events if e["type"] in ("unit", "sage.unit")]
                assert [u["input_seq"] for u in units] == list(range(1, len(case.steps) + 1))
                if name == "prime_audio":
                    assert units[0]["client_samples"] == [0, 24000 if transport == "realtime" else 16000]
                    assert next(e for e in events if e["type"] == "sage.utterance")["started_seq"] == 1
                    if transport == "realtime":
                        assert next(e for e in events if e["type"] == "input_audio_buffer.speech_started")["audio_start_ms"] == 0
                else:
                    assert units[-2]["source"] == "text"
            actual = [json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n" for event in events]
            example = TRACES.parents[1] / "docs/protocol/traces" / file.name
            publish = case.assists == "client" and transport == "realtime"
            if transport == "realtime":
                emitted.extend(events)
                if publish:
                    published.update(e["type"] for e in events)
            if record:
                TRACES.mkdir(exist_ok=True)
                file.write_text("".join(actual), encoding="utf-8")
                if publish:
                    example.parent.mkdir(exist_ok=True)
                    example.write_bytes(file.read_bytes())
                print(f"wrote {file.name}")
                continue
            if publish and file.exists():
                assert example.read_bytes() == file.read_bytes(), example
            expected = file.read_text(encoding="utf-8").splitlines(True) if file.exists() else []
            if actual != expected:
                ok = False
                print("".join(difflib.unified_diff(expected, actual, file.name, "replay")))
    protocol_schema.validate("server", emitted)
    types = {e["properties"]["type"]["const"] for e in dict(protocol_schema.schemas())["server"]}
    assert published == types, published ^ types
    return ok


def test_traces():
    assert compare()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="replace all golden traces")
    if not compare(parser.parse_args().record):
        raise SystemExit(1)
    print("PASS")
