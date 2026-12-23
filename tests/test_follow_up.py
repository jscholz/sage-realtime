"""Inside the attention window only questions and requests count as follow-ups (meeting statements do not)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_assist.wake import follow_up

FOLLOW_UPS = ["And what about tomorrow?", "When is the next one", "Can you move it to three?", "Remind me at five.",
              "What's the weather like there?", "OK, and how long does it take?", "Please send it to Sam.",
              "Tell me more.", "How about Friday", "Is it in the big room?"]
STATEMENTS = ["The cardboard rocket is ready for the parade.", "We agreed on the budget yesterday.", "We need more flour.",
              "The museum is closed.", "Put the pencils away.", "That was a good meeting.", "Okay.", "Right, so the plan works.",
              "I think we should wait."]


def main():
    wrong = [t for t in FOLLOW_UPS if not follow_up(t)] + [t for t in STATEMENTS if follow_up(t)]
    # "Put the pencils away." is an imperative to people in the room; it must not count.
    assert not wrong, wrong
    print(f"ok: {len(FOLLOW_UPS)} follow-ups, {len(STATEMENTS)} statements")


if __name__ == "__main__":
    main()
