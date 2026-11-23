"""Phase A read-only logistics fixture. Serve JSON lines or replay the correction."""

import argparse
import json
import re
import sys
from heapq import heappop, heappush
from pathlib import Path

from .runs import new_run_path

PACK = Path(__file__).resolve().parents[1] / "datasets" / "logistics-v1.json"


IDS = ("A148", "A184")  # Output order of the fixture argument head.


def lookup(pack, request):
    """Answer only bounded reads against the fixture's single permitted scope."""
    if not isinstance(request, dict):
        raise ValueError("expected an object")  # noqa: TRY004 — fixture clients handle validation as ValueError
    op = request.get("op")
    docs = pack["documents"]
    if op == "SEARCH":
        if set(request) != {"op", "scope", "query", "filters", "limit"}:
            raise ValueError("invalid SEARCH fields")
        if request["scope"] != pack["scope"]:
            raise ValueError("scope unavailable")
        query, filters, limit = request["query"], request["filters"], request["limit"]
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 256:
            raise ValueError("query must contain 1 to 256 characters")
        if filters not in ({}, {"source_type": "tracking_record"}):
            raise ValueError("unsupported filter")
        if type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError("limit must be 1 to 10")
        words = set(re.findall(r"[A-Z0-9]+", query.upper()))
        return [
            {"source_id": d["source_id"], "version": d["version"]}
            for d in docs
            if d["code"] in words
        ][:limit]
    if op == "READ":
        if set(request) != {"op", "source_id", "section", "window"}:
            raise ValueError("invalid READ fields")
        window = request["window"]
        if (
            request["section"] != "latest_events"
            or type(window) is not int
            or not 1 <= window <= 3
        ):
            raise ValueError("expected latest_events and a window of 1 to 3 records")
        for doc in docs:
            if doc["source_id"] == request["source_id"]:
                return {
                    "source_id": doc["source_id"],
                    "version": doc["version"],
                    "section": request["section"],
                    "records": doc["latest_events"][-window:],
                }
        raise ValueError("source unavailable")
    raise ValueError("unsupported operation")


def correction_trial(pack, old_delay):
    # Times are simulated milliseconds. At a tie, apply corrections before delivering results.
    events = [(0, 0, "search", "A148"), (200, 0, "correction", "A184")]
    pending = {}
    trace = []
    epoch = 0
    evidence = []
    sequence = 0
    while events:
        now, _, kind, value = heappop(events)
        if kind == "correction":
            epoch += 1
            evidence.clear()
            trace.append({"t_ms": now, "type": kind, "epoch": epoch, "code": value})
            kind = "search"
        if kind == "result":
            issued_epoch, request = pending.pop(value)
            result = lookup(pack, request)
            stale = issued_epoch != epoch
            trace.append(
                {
                    "t_ms": now,
                    "type": "result",
                    "id": value,
                    "epoch": issued_epoch,
                    "stale": stale,
                    "op": request["op"],
                    "result": result,
                }
            )
            if stale:
                continue
            if request["op"] == "READ":
                evidence.append(result)
                continue
            if not result:
                continue
            request = {
                "op": "READ",
                "source_id": result[0]["source_id"],
                "section": "latest_events",
                "window": 1,
            }
            delay = 40
        else:
            request = {
                "op": "SEARCH",
                "scope": "logistics",
                "query": f"shipment {value} status",
                "filters": {"source_type": "tracking_record"},
                "limit": 1,
            }
            delay = old_delay if epoch == 0 else 60
        sequence += 1
        call = f"q{sequence}"
        pending[call] = (epoch, request)
        trace.append(
            {
                "t_ms": now,
                "type": "call",
                "id": call,
                "epoch": epoch,
                "request": request,
            }
        )
        heappush(events, (now + delay, sequence, "result", call))
    expected = [
        {
            "source_id": "shipment_A184",
            "version": 2,
            "section": "latest_events",
            "records": ["Departure moved to 14:30 UTC."],
        }
    ]
    return {
        "clock": "simulated_ms",
        "pack_version": pack["pack_version"],
        "events": trace,
        "visible_evidence": evidence,
        "passed": evidence == expected,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["serve", "correction"])
    p.add_argument("--old-delay-ms", type=int, default=500)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = p.parse_args()
    if args.old_delay_ms < 0:
        p.error("delay must be nonnegative")
    pack = json.loads(PACK.read_text())
    if args.mode == "serve":
        for line in sys.stdin:
            try:
                response = {"status": "ok", "result": lookup(pack, json.loads(line))}
            except ValueError as error:
                response = {"status": "error", "message": str(error)}
            print(
                json.dumps({"pack_version": pack["pack_version"], **response}),
                flush=True,
            )
        return 0
    trial = correction_trial(pack, args.old_delay_ms)
    args.out.mkdir(parents=True)
    (args.out / "report.json").write_text(json.dumps(trial, indent=2) + "\n")
    print(args.out, file=sys.stderr)
    print(json.dumps(trial, indent=2))
    return 0 if trial["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
