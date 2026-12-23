"""Reply classification regressions from a bridge run (meeting, personal question, voice says only "Sure,")."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_assist.supervisor import classify_reply, personal_request

Q = "Hey, assistant. Please check my calendar for the next meeting."
CASES = [
    ("Sure,", True, "promise"),              # covered a hand-over: unfulfilled promise -> hand over again
    ("Okay.", True, "promise"),
    ("Okay.", False, "answer"),              # a standalone acknowledgement is a complete reply
    ("Sure, I will check your calendar.", True, "promise"),
    ("I am checking now.", True, "promise"),
    ("Your next meeting is at 3 pm.", True, "fabrication-risk"),
]


def main():
    wrong = [(t, c, want, classify_reply(t, Q, covered=c)) for t, c, want in CASES if classify_reply(t, Q, covered=c) != want]
    assert not wrong, wrong
    personal = ["Hey, assistant. Please check my calendar for the next meeting.", "What did I do yesterday?",
                "Do I have anything tomorrow?", "Read my latest email.", "Am I free at three?"]
    general = ["What is the capital of France?", "How do I make bread?", "Tell me about ancient Rome.",
               "What's the weather in London?", "Can you write me a poem about the sea?"]
    wrong = [q for q in personal if not personal_request(q)] + [q for q in general if personal_request(q)]
    assert not wrong, wrong
    print(f"ok: {len(CASES)} replies, {len(personal) + len(general)} requests")


if __name__ == "__main__":
    main()
