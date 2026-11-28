"""Compare evidence readers during the same paced opening-to-closing correction."""

import argparse
import asyncio
from pathlib import Path

from .field_review import browser_trial
from .reasoning_data import BASE
from .weekday_duplex import audit, replay_browser, trial_name


async def compare(run, device):
    for arm in ("parent", "supervised", "augmented"):
        root = run / "browser" / arm
        reader = (BASE if arm == "parent" else run / arm) / "reader.pt"
        options = {"output_root": root, "reader": reader, "endpoint_grace_ticks": 2}
        if not (root / trial_name("parent", 2, None) / "duplex").exists():
            await replay_browser(
                run, "parent", device, prepare_trial=browser_trial, **options
            )
        audit(run, "parent", study=f"governing-rule-{arm}", **options)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    asyncio.run(compare(a.run, a.device))
