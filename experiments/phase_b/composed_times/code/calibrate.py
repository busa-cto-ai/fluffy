"""Calibrate acoustic novelty rejection using only training voices and command labels."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.phase_b.owned_duplex.code.model import FRAME, features
from experiments.phase_b.owned_duplex.code.train import DATA as OLD_DATA
from experiments.phase_b.owned_duplex.code.train import utterance
from experiments.runs import new_run_path

from .model import signature
from .train import DATA


def calibrate(checkpoint, out):
    split = json.loads(DATA.read_text())
    panel = json.loads((DATA.parent / "gate_panel.json").read_text())
    voices = json.loads(OLD_DATA.read_text())["train_voices"]
    vectors, labels, speakers = [], [], []
    for voice in voices:
        negatives = (
            ["hello", "thanks"]
            if voice in ("nova", "echo")
            else split["training_negatives"] + panel["extra_reference_negatives"]
        )
        for word in ["alpha", "bravo", *negatives]:
            audio = utterance(word, voice).flatten()
            for offset in (0, FRAME // 2):
                shifted = F.pad(
                    audio, (offset, -(len(audio) + offset) % FRAME)
                ).reshape(-1, FRAME)
                vectors.append(F.normalize(signature(features(shifted)), dim=0))
                labels.append(word)
                speakers.append(voice)
    references = torch.stack(vectors)
    positive = torch.tensor([w in ("alpha", "bravo") for w in labels])
    sims = references @ references.T
    margins = []
    for i, word in enumerate(labels):
        other = torch.tensor([v != speakers[i] for v in speakers])
        # An unknown negative must be rejected even without its own word in the bank.
        neg = ~positive & other & torch.tensor([w != word for w in labels])
        margins.append(sims[i, positive & other].max() - sims[i, neg].max())
    margins = torch.stack(margins)
    thresholds = torch.arange(-0.05, 0.201, 0.005)

    def score(t):
        rec = (margins[positive] >= t).float().mean().item()
        spec = (margins[~positive] < t).float().mean().item()
        return min(rec, spec), (rec + spec) / 2

    threshold = max(thresholds.tolist(), key=score)
    ckpt = torch.load(checkpoint, weights_only=True, map_location="cpu")
    ckpt["gate_support"] = (references[positive], references[~positive], threshold)
    torch.save(ckpt, out / "policy.pt")
    report = {
        "base_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "normalized_cosine_margin": threshold,
        "training_voices": voices,
        "reference_count": len(labels),
        "held_voice_command_recall": float(
            (margins[positive] >= threshold).float().mean()
        ),
        "held_voice_and_negative_word_specificity": float(
            (margins[~positive] < threshold).float().mean()
        ),
    }
    (out / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    calibrate(args.checkpoint, args.out)
