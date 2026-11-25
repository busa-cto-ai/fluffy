"""Verify and collect the B1 last-block comparison, including individual spoken answers."""

import argparse
from pathlib import Path

from src.admission import file_hash

from .crossed_panel import EXPERIMENT
from .evaluate import write
from .report_onset import panel, quiet_controls, read, read_scores


def collect(run):
    ordinary = read(EXPERIMENT / "results/onset-head-01/report.json")["arms"][
        "ordinary"
    ]
    fit = read(run / "fit/fit.json")
    if (
        fit["parent_sha256"] != ordinary["checkpoint_sha256"]
        or file_hash(run / "fit/last.pt") != fit["sha256"]
    ):
        raise ValueError("Checkpoint identity differs from training")
    manifest = EXPERIMENT / "data/block-confirmation/manifest.jsonl"
    fresh_hash = file_hash(manifest)
    arms = {}
    for name, checkpoint in (
        ("baseline", fit["parent_sha256"]),
        ("adapted", fit["sha256"]),
    ):
        root = run / name
        fresh = read_scores(root / "fresh")
        if (fresh["asr_model"], fresh["asr_revision"]) != (
            ordinary["asr_model"],
            ordinary["asr_revision"],
        ):
            raise ValueError("Fresh and archived results require the same scorer")
        controls = quiet_controls(root / "controls", checkpoint)
        if sorted(c["session"] for c in controls) != ["awb-listen", "silence-heldout"]:
            raise ValueError("Incomplete quiet controls")
        training = ordinary["training"]
        if name == "adapted":
            scored = read_scores(root / "training")
            if (scored["asr_model"], scored["asr_revision"]) != (
                fresh["asr_model"],
                fresh["asr_revision"],
            ):
                raise ValueError("Training and fresh results require the same scorer")
            training = panel(scored, checkpoint, training["manifest_sha256"])
        arms[name] = {
            "checkpoint_sha256": checkpoint,
            "fresh": panel(fresh, checkpoint, fresh_hash),
            "training": training,
            "controls": controls,
        }
    return {
        "fit": fit,
        "asr_model": ordinary["asr_model"],
        "asr_revision": ordinary["asr_revision"],
        "arms": arms,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    write(args.out, collect(args.run))
