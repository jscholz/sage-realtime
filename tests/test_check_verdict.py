#!/usr/bin/env python3
"""Offline answer checks. Run with python tests/test_check_verdict.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_assist.supervisor import check_verdict  # noqa: E402


def test_check_verdict():
    for reply in ("CONFIRMED", " confirmed. ", "> **Confirmed!**", "1989\n\n__confirmed__\n",
                  "Paris\r\n`CONFIRMED`", "```\nParis\nCONFIRMED\n```"):
        assert check_verdict(reply) == (True, ""), reply
    for reply in ("Actually, it's Canberra.", "Not confirmed.", "UNCONFIRMED", "CONFIRMEDLY",
                  "CONFIRMED, but the date is wrong.", "The answer isn't CONFIRMED.", ""):
        assert check_verdict(reply) == (False, reply), reply
    assert check_verdict("Canberra\n Actually, it's Canberra.\n") == (False, "Actually, it's Canberra.")
    assert check_verdict("CONFIRMED\nNot quite, it's 42.") == (False, "Not quite, it's 42.")
    assert check_verdict("George Orwell wrote it. CONFIRMED")[0] is True          # answer and verdict on one line
    assert check_verdict("Machu Picchu is in Peru. **CONFIRMED**")[0] is True
    assert check_verdict("The answer isn't CONFIRMED.")[0] is False


if __name__ == "__main__":
    test_check_verdict()
    print("PASS")
