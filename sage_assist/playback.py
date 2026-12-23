"""Playback reports on the microphone sample clock."""


def playback_samples(reply_id, played, at_sample, queued, rate=24000):
    """Convert device counts to the arguments of Assist.playback."""
    return reply_id, played * 1000 / rate, at_sample, queued * 1000 / rate


def valid_playback(report):
    return (isinstance(report.get("reply_id"), str) and bool(report["reply_id"])
            and type(report.get("at_sample")) is int and report["at_sample"] >= 0
            and all(type(x) in (int, float) and 0 <= x < 2**31
                    for x in (report.get("played_ms"), report.get("queued_ms", 0))))
