"""Verify revised hours, missing fields and abstention through the browser's actual playout."""

import argparse
import asyncio
import fcntl
from pathlib import Path

from .corpus import ROOT, write_json
from .hours_data import HUMAN
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, editions
from .telephone_browser import replay_editions


async def check(run, arm, device):
    caller = next(r for r in read(HUMAN)["rows"] if r["id"] == "0ade4b6adcf941f0")
    voice = BASE / "voice.pt" if arm == "parent" else run / arm / "voice.pt"
    report = await replay_editions(
        PARENT_RUN,
        "lexical",
        device,
        [caller],
        list(editions(12000, 0)),
        voice,
        run / "browser" / arm,
        whole=arm != "parent",
    )
    report["rendering"] = "clauses" if arm == "parent" else "whole"
    write_json(ROOT / f"results/schedule-voice-browser-{arm}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("parent", "together"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "browser.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        asyncio.run(check(a.run, a.arm, a.device))
