"""CPU regression checks. Run with python tests/test_speech_endings.py."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_realtime.engine import closing_options
from sage_realtime.speech_tokens import eos_allowed
from suite.score import score_case


price = "The 14:42 train leaves from platform 9 and costs £37.60."
for off in (0, None):
    assert closing_options(price, ".", 0.15, off, off) == {}
    assert closing_options("the glass.", " the glass.", 0.15, off, off) == {}
assert closing_options(price, ".", 0.15, 0.4, 1.1) == {"repetition_penalty": 1.1}
for text, piece in (("At 3.14.", "."), ("Costs £37.", "."), (price, ".60."), ("Done.", ".")):
    assert closing_options(text, piece, 0.15, 0.4, 1.1) == {}
assert closing_options("Done.", "Done.", 0.5, 0.4, None) == {"end_floor": 0.5}
opts = closing_options("the glass.", " the glass.", 0.15, 0.4, None)
for offset in (0, 26):
    for p, allowed in ((0.266, False), (0.949, True)):
        assert eos_allowed(p, t=28-offset, offset=offset, closing=True, strong=0, **opts) == allowed


def score(text, words):
    with TemporaryDirectory() as directory:
        run = Path(directory)
        units = [dict(type="unit", n=i, context_tokens=0, compute=dict(total=0), action="listen", user_speaking=False)
                 for i in range(5)]
        units[0].update(action="speak", text=text, end_of_turn=True)
        units.insert(1, dict(type="audio", seconds=2))
        (run / "events.jsonl").write_text("\n".join(map(json.dumps, units)))
        heard = [dict(word=w, start=i*0.3, end=i*0.3+0.2) for i, w in enumerate(words.split())]
        (run / "output.words.json").write_text(json.dumps(dict(segments=[dict(words=heard)])))
        result = score_case(dict(utterances=[]), run)
        return result["words_lost"]["count"], result["stray_words"]["count"]


video = "It says 'PLATFORM 9'."
assert score(video, "it says train nine") == (0, 0)
assert score(video, "it says platform 9") == (0, 0)
assert score(video, "it says platform mine") == (1, 0)
assert score(video, "nine platform") == (1, 0)
assert score("Line 9.", "line nine") == (0, 0)
assert score(video, "it says platform") == (1, 0)
assert score(video, "it says train nine and more") == (0, 1)
assert score("the glass.", "the go") == (1, 0)
assert score(price, "costs 37 pounds and pounds and 60") == (0, 1)
print("PASS")
