"""Playback reports on the microphone sample clock."""
from numbers import Integral, Number


def wire_playback(report):
    """Preserve wire values, converting only unsupported device scalars."""
    for key, value in report.items():
        if isinstance(value, Number) and not isinstance(value, (int, float)):
            report[key] = int(value) if isinstance(value, Integral) else float(value)
    return report


def playback_samples(reply_id, played, at_sample, queued, rate=24000):
    """Convert device counts to the arguments of Assist.playback."""
    queue_ms = None if queued is None else float(queued) * 1000 / rate
    return reply_id, float(played) * 1000 / rate, at_sample, queue_ms


def normalize_playback(report):
    """Copy a device report into JSON-native numbers, omitting unknown queue depth."""
    try:
        result = dict(report)
        if not isinstance(result["reply_id"], str) or not result["reply_id"]:
            return None
        at = result["at_sample"]
        if isinstance(at, bool) or not 0 <= at < 2**63:
            return None
        result["at_sample"] = int(at) if isinstance(at, Integral) else float(at)
        if result.get("queued_ms") is None:
            result.pop("queued_ms", None)
        else:
            result["queued_ms"] = float(result["queued_ms"])
        result["played_ms"] = float(result["played_ms"])
        if not all(0 <= ms < 2**31 for ms in (result["played_ms"], result.get("queued_ms", 0))):
            return None
        return result
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def valid_playback(report):
    return normalize_playback(report) is not None
