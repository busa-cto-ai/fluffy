"""Check general utterance and terminal pitch retention outside schedule sentences."""

import argparse
import fcntl
from pathlib import Path

from src.admission import file_hash

from .confirmation_review import new_utterances
from .corpus import ROOT, write_json
from .reasoning_data import BASE


def assess(run, arm, device):
    weight = BASE / "voice.pt" if arm == "parent" else run / arm / "voice.pt"
    dest = run / "confirmations" / arm
    dest.parent.mkdir(exist_ok=True)
    report = new_utterances(dest, weight, device, control=None)
    if report["inputs"]["voice"] != file_hash(weight) or any(
        file_hash(dest / row["wav"]) != row["sha256"] for row in report["rows"]
    ):
        raise ValueError("Changed confirmation playback")
    write_json(
        ROOT / f"results/schedule-voice-transfer-{arm}.json",
        {
            "inputs": report["inputs"],
            "report": file_hash(dest / "report.json"),
            "scores": report["scores"],
            "utterances": len(report["rows"]),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("parent", "separate", "together"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / ("confirmations-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assess(a.run, a.arm, a.device)
