"""Replay the established caller and browser batteries with a mixed-notice reader."""

import argparse
import asyncio
import fcntl
from pathlib import Path

from .decision_calls import evaluate
from .decision_replay import play
from .mixed_notices import ARMS, SEEDS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=[f"{a}-{s}" for a in ARMS for s in SEEDS])
    parser.add_argument("task", choices=("named", "browser"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    name = "browser" if args.task == "browser" else args.arm + "-calls"
    with (args.run / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.task == "browser":
            asyncio.run(play(args.run, args.arm, args.device))
        else:
            evaluate(args.run, args.arm, args.device)
