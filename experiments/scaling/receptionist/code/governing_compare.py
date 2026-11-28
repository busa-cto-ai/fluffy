"""Add the matched wording fit to the study scorecard and run the same acoustic comparison."""

import argparse
import fcntl
from pathlib import Path

from src.admission import file_hash

from .corpus import ROOT, write_json
from .governing_audio import run_panel, summarize
from .listener_review import read


def compare(run, device):
    results = ROOT / "results"
    index = results / "governing-rule-training.json"
    arms = read(index)
    coverage = read(results / "governing-rule-language.json")
    if arms["supervised"]["reader"] != coverage["supervised"]["reader"]:
        raise ValueError("Wording study used a different control reader")
    arm = coverage["augmented"]
    if arm["reader"] != file_hash(run / "augmented/reader.pt"):
        raise ValueError("Wording checkpoint differs from the scored artifact")
    arms["augmented"] = {
        **{k: arm[k] for k in ("reader", "updates", "development", "retention")},
        "trainable": arms["supervised"]["trainable"],
        "fit": arm["provenance"],
        "extra_vocabulary_evaluation": "governing-rule-language.json",
    }
    tmp = index.with_suffix(".partial")
    write_json(tmp, arms)
    tmp.replace(index)
    score = {}
    for panel in ("weekdays", "human"):
        score.update(summarize(run_panel(run, "augmented", panel, device)))
    write_json(results / "governing-rule-spoken-augmented.json", score)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "augmented-audio.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        compare(a.run, a.device)
