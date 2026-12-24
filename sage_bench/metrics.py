"""Times are seconds from the start of the device clock."""
from collections import defaultdict

from .speech import RATE


def summarize(events, lines, played):
    replies = defaultdict(lambda: dict(generated=0, transcript=""))
    cuts, answers, decisions, transcripts = [], {}, [], {}
    calls = {}
    decision_log = []
    held = replaced = granted = 0
    for t, e in events:
        kind = e["type"]
        if kind in ("audio", "transcript", "done", "result"):
            r = replies[e["reply_id"]]
            if kind == "audio":
                r.setdefault("first", t)
                r["generated"] += e["samples"]
            elif kind == "result":
                r.setdefault("call_ids", set()).add(e["call_id"])
            elif kind == "transcript":
                r["transcript"] += e["delta"]
            else:
                r["done"] = e
        elif kind == "played":
            replies[e["reply_id"]]["played_at"] = t
        elif kind == "call":
            calls[e["call_id"]] = t
        elif kind == "cleared":
            cuts.append(dict(time=t, reason=e.get("reason")))
        elif kind == "answered":
            answers[e["call_id"]] = t
        elif kind == "submitted":
            transcripts[e["utterance_id"]] = t, e.get("text")
        elif kind == "decision":
            uid = e["utterance_id"]
            start, text = transcripts.get(uid, (None, None))
            delay = t - start if start is not None else None
            decision_log.append(dict(utterance_id=uid, utterance=text, decision=e["decision"],
                                     reason=e.get("reason"), query=e.get("query", ""), latency=delay))
            if delay is not None and e["decision"] not in ("grant", "held"):
                decisions.append(delay)
        elif kind == "held":
            held += 1
        elif kind == "dropped":
            replaced += e["reason"] == "replaced"
            granted += e["reason"] == "granted"

    attempts = [line for line in lines if line["barge"]]
    caught = set()
    for cut in cuts:
        t = cut["time"]
        cut["false"] = not any(line["start"] <= t and line["end"] > t-1 for line in lines)
        for i, line in enumerate(attempts):
            if line["start"] <= t < line["end"]+1:
                caught.add(i)
                break
    complete, evidence, handover, first = {}, [], {}, []
    for rid, r in replies.items():
        done = r.get("done", {})
        n = r["generated"]
        complete[rid] = dict(played_seconds=played.get(rid, 0)/RATE, generated_seconds=n/RATE,
                             ratio=played.get(rid, 0)/n if n else None, transcript=r["transcript"],
                             transcript_complete=done.get("reason") == "completed"
                             and done.get("text", r["transcript"]) == r["transcript"],
                             reason=done.get("reason"), cause=done.get("cause"))
        if "evidence" in done:
            evidence.append(dict(reply_id=rid, evidence=done["evidence"]))
        if "first" in r:
            ids = set(r.get("call_ids", ()))
            if cid := (done.get("source") or {}).get("call_id"):
                ids.add(cid)
            if "played_at" in r:
                for cid in ids & answers.keys():
                    handover.setdefault(cid, r["played_at"] - answers[cid])
            first.append(r["first"])
    latency = []
    for i, line in enumerate(lines):
        until = lines[i+1]["start"] if i+1 < len(lines) else float("inf")
        latency.append(min((t-line["end"] for t in first if line["end"] <= t < until), default=None))
    waiting_lines = sum(any(start <= line["start"] and line["end"] <= answers.get(cid, -1)
                            for cid, start in calls.items()) for line in lines)
    changes = [dict(event, time=t) for t, event in events if event["type"] == "echo_changed"]
    return dict(echo_changes=changes, replies=sum(n > 0 for n in played.values()), handovers=len(calls),
                waiting_lines=waiting_lines, false_interrupts=sum(c["false"] for c in cuts), cuts=cuts, cut_evidence=evidence,
                barge_ins_caught=len(caught), barge_ins_attempted=len(attempts),
                reply_completeness=complete, time_to_first_audio=latency, decision_latency=decisions,
                decisions=decision_log,
                handover_to_spoken={cid: handover.get(cid) for cid in calls.keys() | answers.keys()}, held=held,
                replaced=replaced, granted=granted, lines=lines)


def table(m):
    return ("replies  false cuts  barges  held  replaced  results spoken\n"
            f"{m['replies']:7}  {m['false_interrupts']:10}  "
            f"{m['barge_ins_caught']:3}/{m['barge_ins_attempted']:<2}  {m['held']:4}  {m['replaced']:8}  "
            f"{sum(t is not None for t in m['handover_to_spoken'].values()):14}")


def failures(metrics, expect):
    errors = []
    for key, limit in expect.items():
        if key == "handover_spoken_within_s":
            actual = metrics["handover_to_spoken"]
            passed = actual and all(t is not None and 0 <= t <= limit for t in actual.values())
        else:
            name, _, bound = key.rpartition("_")
            if bound not in ("min", "max") or name not in metrics or not isinstance(metrics[name], int):
                raise ValueError(f"Unknown expectation {key}")
            actual = metrics[name]
            passed = actual >= limit if bound == "min" else actual <= limit
        if not passed:
            reason = "no reply audio" if key == "replies_min" and not actual else str(actual)
            errors.append(f"{key}={limit}, got {reason}")
    return errors
