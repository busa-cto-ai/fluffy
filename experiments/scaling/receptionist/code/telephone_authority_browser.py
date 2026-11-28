"""Trace the three withdrawn-field errors from the placement study to actual browser playout."""

import argparse
import asyncio
import fcntl
from pathlib import Path

from src.admission import file_hash

from .corpus import ROOT, write_json
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .schedule_voice_calls import roster
from .telephone_browser import replay_editions
from .telephone_views_eval import panels
from .telephone_views_reader import move_status


async def check(run, device):
    report = read(ROOT / "results/telephone-views-reader.json")
    path = run / "reader-weekdays.json"
    if file_hash(path) != report["rows"]:
        raise ValueError("Reader intervention changed")
    misses = set()
    for r in read(path):
        layout = r["layouts"]["moved"]
        if any(
            span and layout["gold"][f] is None
            for span_map in layout["days"].values()
            for f, span in span_map.items()
        ):
            misses.add((r["caller"], r["edit"]))
    if len(misses) != 3:
        raise ValueError(
            "Expected the three recorded withdrawal errors from this study"
        )
    # Each independent handbook has its own scope. Open a session for that scope.
    caller = next(r for r, _ in roster() if r["id"] == "0ade4b6adcf941f0")
    cases = {}
    for _, row, _, edits, _ in panels(True):
        for edit, pack, gold in edits:
            if (row["id"], edit) not in misses:
                continue
            changed, ref = move_status(pack, gold)
            label = row["id"] + "-" + edit
            empty = next(trial for trial in edits if trial[0] == "empty")
            probe = [("original", pack, gold), ("moved", changed, ref), empty]
            played = await replay_editions(
                PARENT_RUN,
                "lexical",
                device,
                [caller],
                probe,
                BASE / "voice.pt",
                run / "authority-playout" / label,
            )
            cases[label] = {"withdrawal": edit, "browser": played}
    write_json(
        ROOT / "results/telephone-views-authority-playout.json",
        {"reader_study": file_hash(path), "cases": cases},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "authority-playout.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        asyncio.run(check(a.run, a.device))
