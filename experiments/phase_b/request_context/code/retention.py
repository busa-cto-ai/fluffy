"""Probe whether one bounded running summary preserves a request/mention distinction."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.owned_duplex.code.model import DIM, FRAME, WINDOW, features
from experiments.phase_b.owned_duplex.code.session import load
from experiments.runs import new_run_path

from .panel import CANDIDATE, SPEC, stimuli


@torch.inference_mode()
def summarize(model, pcm):
    frames = torch.from_numpy(np.pad(pcm, (0, -len(pcm) % FRAME)).copy()).view(
        -1, FRAME
    )
    silence = torch.zeros(1, FRAME, dtype=torch.int16)
    history = torch.zeros(1, WINDOW, 120)
    previous = torch.zeros(1, WINDOW, dtype=torch.long)
    total = torch.zeros(DIM)
    count = 0
    for frame in torch.cat([silence.expand(4, -1), frames, silence.expand(2, -1)]):
        history = torch.cat([history[:, 1:], features(frame)[None, None]], 1)
        state = model.core(history, previous)[0]
        if frame.float().square().mean().sqrt().item() > 90:
            total += state
            count += 1
    return {"rolling": state.double(), "running_mean": (total / max(1, count)).double()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    model, _, _ = load(CANDIDATE)
    encodings = {}
    for voice, other in (SPEC["voices"], SPEC["voices"][::-1]):
        for c in stimuli(voice, other):
            if c.category in ("request", "mention", "paired_request", "paired_mention"):
                encodings[(voice, c.name)] = summarize(model, c.pcm)
    folds = []
    for fit_voice, test_voice in (SPEC["voices"], SPEC["voices"][::-1]):
        for fit_word, test_word in (("alpha", "bravo"), ("bravo", "alpha")):
            for rep in ("rolling", "running_mean"):
                # Fit two centroids on a pair from the other voice AND other shipment.
                # Use a fixed tie rule (abstain) when the rolling states coincide.
                yes, no = [
                    encodings[(fit_voice, f"{fit_word}-paired-{label}")][rep]
                    for label in ("request", "mention")
                ]
                direction, center = yes - no, (yes + no) / 2
                for kind in ("paired-", ""):
                    outcomes = {}
                    for label in ("request", "mention"):
                        sample = encodings[(test_voice, f"{test_word}-{kind}{label}")][
                            rep
                        ]
                        margin = float(torch.dot(sample - center, direction))
                        outcomes[label] = {
                            "predicted_request": margin > 0,
                            "margin": margin,
                        }
                    folds.append(
                        {
                            "training_voice": fit_voice,
                            "training_word": fit_word,
                            "test_voice": test_voice,
                            "test_word": test_word,
                            "representation": rep,
                            "panel": "matched" if kind else "intact",
                            "correct_pair": outcomes["request"]["predicted_request"]
                            and not outcomes["mention"]["predicted_request"],
                            "outcomes": outcomes,
                        }
                    )
    report = {
        "checkpoint": hashlib.sha256(CANDIDATE.read_bytes()).hexdigest(),
        "extra_state_floats": DIM,
        "extra_count": 1,
        "assistant_history": "silence",
        "folds": folds,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for kind in ("matched", "intact"):
        for rep in ("rolling", "running_mean"):
            print(
                kind,
                rep,
                sum(
                    r["correct_pair"]
                    for r in folds
                    if r["panel"] == kind and r["representation"] == rep
                ),
                "/ 4",
            )


if __name__ == "__main__":
    main()
