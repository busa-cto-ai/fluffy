"""Replay the original 12,000-step voice with the exact same receptionist components."""

import argparse
import fcntl
from pathlib import Path

from src.admission import file_hash

from .acoustic_code_review import VOICE, replay_selected_voice
from .clause_data import FOLDER
from .corpus import ROOT, write_json
from .depth_review import FACT_REFS, score_revision_values
from .listener_review import read
from .long_voice import evaluate
from .phrase_exposure import FIT
from .pitch_session import pitch_score


def assess(run, device):
    cfg = read(FIT)
    step = cfg["step"]
    control = Path(cfg["control_run"])
    src = control / "training" / f"voice-step-{step:06d}.pt"
    old = read(ROOT / "results/paired-carrier-development.json")
    matches = [r for r in old["calibration"] if r["step"] == step]
    if len(matches) != 1 or file_hash(src) != matches[0]["weight"]:
        raise ValueError("Expected the registered original endpoint")
    folder = run / "control-endpoint"
    model_dir = folder / "training"
    model_dir.mkdir(exist_ok=True, parents=True)
    weight = model_dir / src.name
    if not weight.exists():
        weight.hardlink_to(src)
    h = file_hash(src)
    if file_hash(weight) != h:
        raise ValueError("Comparator checkpoint changed")
    with (folder / "replay.log").open("a") as log:
        facts = evaluate(folder, step, FACT_REFS, device, log, FOLDER)
        pitch = pitch_score(
            folder / "development-pitch",
            weight,
            "development",
            VOICE / "pitch-confirmations/report.json",
            device,
            log,
        )["metrics"]
        replay = replay_selected_voice(folder, step, h, device, log)
    numbers = score_revision_values(
        {
            "candidate_05": Path("runs/receptionist-candidate-05"),
            "paired_endpoint": folder,
        },
        "paired_endpoint",
        replay,
    )
    write_json(
        ROOT / "results/voice-phrase-control-replay.json",
        {
            "weight": h,
            "canonical": facts,
            "pitch": pitch,
            "ordinary": replay,
            "numeric": numbers,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assess(a.run, a.device)
