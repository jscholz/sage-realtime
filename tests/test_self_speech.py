import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_assist import Assist, ExternalTranscripts, SelfSpeechFilter, Transcript


TEXT = "Check the weather tomorrow morning"
UNIT = dict(type="sage.unit", input_seq=1, action="speak", reply_id="r",
            text=TEXT, client_samples=[0, 24000])


def test_filter():
    f = SelfSpeechFilter()
    f.observe(dict(UNIT, text="I think the answer is in the book"))
    for text in ("I said the key is", "I the is", "is in the bag", "I think the opposite"):
        assert f.clean(text, 2, 2) == text
    f = SelfSpeechFilter()
    f.observe(UNIT)
    assert f.clean("Check the wether tomorrow morning!", 2, 2) == ""
    assert f.clean("Check the weather wait tomorrow morning", 2, 2) == "wait"
    assert f.clean("tomorrow morning?", 2, 2) == "tomorrow morning?"
    assert f.clean("Wait please, check the weather before leaving home", 2, 2) == "Wait please, before leaving home"
    assert f.clean(TEXT, 10, 10) == TEXT
    f.note_playback(dict(reply_id="r", played_ms=500, at_sample=228000))
    assert f.clean(TEXT, 10, 10) == ""
    assert f.clean(TEXT, 2, 2) == TEXT
    f.observe(dict(type="sage.reply.done", reply_id="other", text="Go right ahead", last_seq=14))
    assert f.clean("Go right ahead", 15, 15) == ""


def test_mixed():
    f = SelfSpeechFilter()
    f.observe(dict(UNIT, text="To make bread, start by measuring the flour."))
    user = "Tell me about ancient Rome."
    mixed = "To make bread, start " + user
    assert f.clean(mixed, 2, 2) == user
    assert f.clean(mixed, 10, 10) == mixed
    assert f.clean(user + " make bread.", 2, 2) == user
    assert f.clean("Tell me by measure about ancient Rome.", 2, 2) == user
    assert f.clean("make bread and the", 2, 2) == ""
    assert f.clean("Make bread?", 2, 2) == "Make bread?"

    f.observe(dict(UNIT, text="The meeting starts at noon."))
    assert f.clean("The meeting stop at", 2, 2) == ""
    assert f.clean("The meeting stop at " + user, 2, 2) == user
    f.observe(dict(UNIT, text="Rome was the capital."))
    assert f.clean("Rome?", 2, 2) == "Rome?"
    assert f.clean("was the answer please", 2, 2) == "was the answer please"
    assert f.clean("Rome was " + user, 2, 2) == user
    f.observe(dict(UNIT, text="It was in Rome."))
    assert f.clean("It was in " + user, 2, 2) == user


def test_barge():
    user = "Tell me about ancient Rome."
    for first, second, prefix in [
        ("Start by", " measuring the flour and water.", "Start by measuring"),
        ("Start by measuring", " the flour and water.", "Start by measuring the flower."),
        ("Measure the", " flour and water.", "Measure the flower"),
        ("To make bread,", " measure flour and water.", "To make bread,"),
        ("Start by", " measuring the flour.", "Start by"),
        ("Mix the flour", " and water.", "Mix the flour and"),
    ]:
        f = SelfSpeechFilter()
        for seq, part in enumerate((first, second), 3):
            f.observe(dict(UNIT, input_seq=seq, client_samples=[(seq-1)*24000, seq*24000],
                           text=part))
        f.note_playback(dict(reply_id="r", played_ms=2000, at_sample=129600))
        # The answer can arrive before STT and echo either end of the question.
        for seq, answer in [(8, "Ancient Rome was a powerful civilization."),
                            (9, "Tell me about the history of Rome.")]:
            f.observe(dict(UNIT, input_seq=seq, client_samples=[(seq-1)*24000, seq*24000],
                           reply_id=str(seq), text=answer))
        removed = []
        assert f.clean(prefix + " " + user, 6, 8, removed=removed) == user
        assert removed == [prefix]
        assert f.clean(user, 6, 8) == user

    # Even an early answer with matching playback must be excluded by owner.
    f = SelfSpeechFilter()
    f.observe(dict(UNIT, utterance_id="u", text="Ancient Rome was a republic."))
    f.note_playback(dict(reply_id="r", played_ms=500, at_sample=156000))
    assert f.clean(user, 6, 8, utterance_id="u") == user
    f.note_playback(dict(reply_id="r", played_ms=500, at_sample=204000))
    assert f.clean(user, 6, 8) == user

    # A flush or a late start leaves the last two words unplayed.
    for played, sample, queued in [(500, 156000, 0), (1000, 204000, 100)]:
        f = SelfSpeechFilter()
        f.observe(dict(UNIT, text="Read about ancient Rome."))
        f.note_playback(dict(reply_id="r", played_ms=played, at_sample=sample, queued_ms=queued))
        assert f.clean(user, 6, 8) == user

    # A saturated first voice unit following echo suppression can be late.
    f = SelfSpeechFilter()
    f.observe(dict(UNIT, text="Start by", input_seq=4, client_samples=[72000, 96000]))
    f.note_playback(dict(reply_id="r", played_ms=3600, at_sample=191040))
    f.observe(dict(type="sage.unit", input_seq=7, evidence=dict(echo_guard=True)))
    f.observe(dict(type="sage.unit", input_seq=8, voice_ms=1000))
    assert f.clean("Start by " + user, 8, 10) == user
    assert f.clean("Start by " + user, 9, 10) == "Start by " + user


def test_seams():
    user = "Explain the new schedule."
    for reply, prefix in [
        ("Steps for making lunch", "Steps for me"),
        ("Mix flour and water", "Mixed flower and"),
        ("Measure the flour and water", "Measure the flower in"),
        ("Schedule another meeting", "Sched another meeting"),
    ]:
        f = SelfSpeechFilter()
        f.observe(dict(UNIT, text=reply))
        removed = []
        assert f.clean(prefix + " " + user, 2, 4, removed=removed) == user
        assert removed == [prefix]

    f = SelfSpeechFilter()
    f.observe(dict(UNIT, text="Start"))
    f.observe(dict(UNIT, input_seq=2, client_samples=[24000, 48000], text="by measuring"))
    f.note_playback(dict(reply_id="r", played_ms=2000, at_sample=72000, queued_ms=0))
    assert f.clean("Start. " + user, 3, 4) == user
    assert f.clean("Start. " + user, 5, 6) == "Start. " + user
    assert f.clean("Start by", 3, 4) == "Start by"
    assert f.clean("Start by me " + user, 3, 4) == user
    assert f.clean("Start by no " + user, 3, 4) == "no " + user

    for opener in "so okay well and but hey yes no wait sorry".split():
        f = SelfSpeechFilter()
        f.note_playback(dict(reply_id="r", played_ms=1000, at_sample=60000))
        line = opener + " " + user
        f.observe(dict(UNIT, text=opener + "s"))
        assert f.clean(line, 3, 4) == line
        f.observe(dict(UNIT, text=opener + "s check weather"))
        assert f.clean(opener + " check weather " + user, 3, 4) == line
        f.observe(dict(UNIT, text=opener))
        assert f.clean(line, 3, 4) == user
        assert f.clean(line, 5, 6) == line


def test_numbers_and_openers():
    f = SelfSpeechFilter()
    user = "And what about gluten free flour?"
    f.observe(dict(UNIT, text="A bicycle uses chainrings at the front and a cassette"))
    assert f.clean("bicycle uses chainrings in the front. " + user, 2, 2) == user
    # Bench shapes that lost the opener: no period before a capitalised "And", and "And" alone at line start.
    f.observe(dict(UNIT, text="A bicycle has chain rings at the front and a cassette at the back"))
    assert f.clean("bicycle has chain rings at the front " + user, 2, 2) == user
    assert f.clean(user, 2, 2) == user
    user = "Can you repeat the first step?"
    for forms in [
        ("eighteen seventy six", "1876", "'18 '76", "18 76", "one thousand eight hundred and seventy-six"),
        ("two thousand and three", "2003"),
        ("nineteen oh five", "1905", "19 05"),
        ("nine hundred fifty two", "952"),
        ("forty two", "42"),
    ]:
        for reply in forms:
            f.observe(dict(UNIT, text="That happened in " + reply))
            for line in forms:
                assert f.clean(line + ".", 2, 2) == ""
                removed = []
                assert f.clean(line + ". " + user, 2, 2, removed=removed) == user
                assert removed == [line + "."]
                assert f.clean(line + ".", 10, 10) == line + "."


def test_reply_window():
    f = SelfSpeechFilter()
    f.observe(dict(UNIT, text="Please check"))
    f.observe(dict(UNIT, input_seq=2, client_samples=[24000, 48000], text="the calendar"))
    echo = "Please check the calendar"
    # Only the first unit overlaps this short line.
    f.observe(dict(type="sage.unit", input_seq=3, client_samples=[26400, 38400]))
    assert f.clean(echo, 3, 3) == ""
    assert f.clean(echo + " wait a minute", 3, 3) == "wait a minute"
    # Only the second unit is still within the echo tolerance.
    assert f.clean(echo, 5, 5) == ""
    assert f.clean(echo, 6, 6) == echo
    f.note_playback(dict(reply_id="r", played_ms=1000, at_sample=48000, queued_ms=0))
    assert f.clean(echo + " wait a minute", 3, 3) == "the calendar wait a minute"

    # The playback clock can place a complete short reply before its
    # generation timestamp.
    f = SelfSpeechFilter()
    f.observe(dict(UNIT, input_seq=0, client_samples=[0, 240000], text=echo))
    f.note_playback(dict(reply_id="r", played_ms=500, at_sample=12000, queued_ms=0))
    assert f.clean(echo, 1, 1) == ""
    assert f.clean(echo + " wait a minute", 1, 1) == "wait a minute"


def test_recognition_gap():
    f = SelfSpeechFilter()
    f.observe(dict(UNIT, text="Measure the flour and water."))
    user = "Tell me about ancient Rome."
    for prefix in ("Measure flour", "Measure all the flour", "Measure some flour"):
        assert f.clean(prefix + " " + user, 2, 2) == user
    assert f.clean("Measure " + user, 2, 2) == "Measure " + user


async def integration():
    # The test reports playback, so an integrator who has not chosen gets the filter in either echo mode.
    for raw, override, drop in [(True, None, True), (False, None, True), (False, False, False), (True, False, False), (False, True, True)]:
        for external in [True, False]:
            link, logs = AsyncMock(), []
            link.settings = {}
            source = ExternalTranscripts() if external else AsyncMock()
            assist = Assist(link, source, self_speech_filter=override, log=logs.append)
            audio = dict(echo="raw" if raw else "cancelled")
            await assist.handle(dict(type="session.updated", session=dict(sage=dict(input=audio))))
            assist.observe_audio(bytes(48000))
            await assist.handle(UNIT)
            await assist.playback("r", 500, 228000)
            link.send.assert_awaited_once_with(dict(type="sage.playback", reply_id="r", played_ms=500, at_sample=228000))
            await assist.handle(dict(type="sage.utterance", utterance_id="u", started_seq=10))
            transcript = Transcript("u", TEXT)
            if external:
                await assist.transcript(transcript)
            else:
                source.transcribe.return_value = transcript
                await assist._listen(assist.turns["u"], None, None)
            assert (logs[-1].get("reason") == "self_speech") == drop, logs
            assert assist.turns["u"].text == ("" if drop else TEXT)
            # An utterance that was only the agent's own echo asked nothing. A promise the voice
            # makes to it ("I'll check that") is not honoured with a hand-over.
            assert assist.turns["u"].echo == drop
            if drop:
                sent = link.send.await_count
                promise = dict(type="sage.reply.done", reply_id="p", utterance_id="u", reason="completed",
                               source=dict(kind="model"), text="I'll check that for you.")
                assist.promise_delay = 0
                await assist.handle(promise)
                await asyncio.sleep(.02)
                assert link.send.await_count == sent, link.send.await_args_list[sent:]
            if drop:
                await assist.transcript(Transcript("u", "Check the weather Wait,  please!"))
                assert assist.turns["u"].text == "Wait,  please!"
                assert not assist.turns["u"].echo
                stripped = [event for event in logs if event["type"] == "assist.stripped"]
                assert [event["text"] for event in stripped] == ["Check the weather"]


if __name__ == "__main__":
    test_filter()
    test_mixed()
    test_barge()
    test_seams()
    test_numbers_and_openers()
    test_reply_window()
    test_recognition_gap()
    asyncio.run(integration())
