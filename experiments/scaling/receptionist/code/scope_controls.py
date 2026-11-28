"""Replay the original instruction reversals, human calls and paced corrections."""

import argparse
import asyncio
import fcntl
import os
from pathlib import Path

from .field_review import browser_trial
from .inheritance_review import human
from .operator_audio import evaluate
from .scope_evaluation import checkpoint
from .weekday_duplex import audit, replay_browser, trial_name


def verify(run, arm, panel, device):
    reader = checkpoint(run, arm)
    study = "scope-" + arm
    if panel == "human":
        human(run, study, reader, device)
    elif panel == "single":
        # The original replay resolves both weights and outputs by arm under its run root.
        replay = run / "single"
        replay.mkdir(exist_ok=True)
        link = replay / study
        if not link.exists():
            link.symlink_to(
                os.path.relpath(reader.parent.resolve(), replay.resolve()),
                target_is_directory=True,
            )
        if (link / "reader.pt").resolve() != reader.resolve():
            raise ValueError("Mismatched single-instruction checkpoint")
        evaluate(replay, study, device)
    else:
        root = run / "browser" / arm
        options = {"endpoint_grace_ticks": 2, "output_root": root, "reader": reader}
        if not (root / trial_name("parent", 2, None) / "duplex").exists():
            asyncio.run(
                replay_browser(
                    run, "parent", device, prepare_trial=browser_trial, **options
                )
            )
        audit(run, "parent", study=study, **options)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("context", "support", "copy"))
    p.add_argument("panel", choices=("human", "single", "browser"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.arm + "-" + a.panel + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verify(a.run, a.arm, a.panel, a.device)
