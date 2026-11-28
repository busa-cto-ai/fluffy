"""Replay named-branch calls across seeds, or a human request for both hours in Chromium."""

import argparse
import asyncio
import fcntl
from pathlib import Path

from .clock_roles_calls import CALLER
from .corpus import FIELDS, ROOT, write_json
from .decision_calls import evaluate, trials
from .decision_factors_fit import ARMS, SEEDS
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .schedule_voice_calls import roster
from .telephone_browser import replay_editions
from .voice_text import UNKNOWN, reply


async def play(run, arm, device):
    person = next(r for r, _ in roster() if r["id"] == CALLER)
    cases = []
    for edit, pack, ref in trials("recombined", 0, 0, 0):
        spans = {k: ref["spans"][k] for k in FIELDS[:2]}
        text = (
            " ".join(reply(i, spans[k]["value"]) for i, k in enumerate(spans))
            if all(spans.values())
            else UNKNOWN
        )
        cases.append((edit, pack, ref | {"spans": spans, "text": text}))
    report = await replay_editions(
        PARENT_RUN,
        "lexical",
        device,
        [person],
        cases,
        BASE / "voice.pt",
        run / "browser" / arm,
        reader=run / arm / "reader.pt",
    )
    write_json(ROOT / f"results/decision-factors-browser-{arm}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=[f"{a}-{s}" for s in SEEDS for a in ARMS])
    p.add_argument("task", choices=("named", "browser"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    name = "browser.lock" if args.task == "browser" else args.arm + "-calls.lock"
    with (args.run / name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.task == "browser":
            asyncio.run(play(args.run, args.arm, args.device))
        else:
            evaluate(args.run, args.arm, args.device)
