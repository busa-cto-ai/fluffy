"""Compare matched readouts by book and verify what each learned on its own training corpus."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.admission import file_hash

from .authority_attention_fit import ARMS
from .corpus import ROOT, write_json
from .evidence import SpanPolicy
from .listener_review import read
from .weekday_states import load


@torch.inference_mode()
def training_scores(run, arm):
    corpus = arm.split("-")[0]
    data = load(run / (corpus + ".pt"))
    model = SpanPolicy.from_bundle(load(run / arm / "reader.pt")).eval()
    correct = []
    losses = 0.0
    for x, n, y in zip(
        data["x"].split(128),
        data["lengths"].split(128),
        data["y"].split(128),
        strict=True,
    ):
        mask = torch.arange(x.size(1))[None, None, :] < n[:, None, None]
        logits = model.binding.status(model.binding.pool_authority(x.float(), mask))[
            :, 0
        ]
        losses += float(F.cross_entropy(logits, y, reduction="sum"))
        correct.append(logits.argmax(-1) == y)
    z = torch.cat(correct).view(-1, 4, 3)
    return {
        "sentences": z.numel(),
        "correct": int(z.sum()),
        "mean_cross_entropy": losses / z.numel(),
        "books": len(z),
        "all_four_target_statuses": int(z[:, :, 0].all(1).sum()),
    }


def effects(rows):
    rng = np.random.default_rng(93490)
    summary = {}
    for panel in dict.fromkeys(r["panel"] for r in rows):
        units = defaultdict(list)
        for r in rows:
            if r["panel"] == panel:
                units[r["book"]].append(
                    [r["predicted"][arm] == r["gold"] for arm in ARMS]
                )
        per_book = np.asarray([np.mean(edits, axis=0) for edits in units.values()])
        rate = np.concatenate(
            (
                per_book.mean(axis=0)[None],
                per_book[rng.integers(len(per_book), size=(5000, len(per_book)))].mean(
                    axis=1
                ),
            )
        )
        pm, pa, cm, ca = rate.T
        delta = {
            "attention_on_plain": pa - pm,
            "attention_on_composed": ca - cm,
            "curriculum_with_mean": cm - pm,
            "curriculum_with_attention": ca - pa,
            "interaction": (ca - cm) - (pa - pm),
        }
        summary[panel] = {
            k: {
                "difference_pp": float(v[0] * 100),
                "book_resample_95": (np.quantile(v[1:], [0.025, 0.975]) * 100).tolist(),
            }
            for k, v in delta.items()
        }
    return summary


def review(run):
    path = ROOT / "results/authority-attention-written.json"
    src = run / "decisions.json"
    if file_hash(src) != read(path)["decisions"]:
        raise ValueError("Source scores differ")
    write_json(
        ROOT / "results/authority-attention-comparison.json",
        {
            "written": file_hash(path),
            "code": file_hash(Path(__file__)),
            "training": {a: training_scores(run, a) for a in ARMS},
            "effects": effects(read(src)),
            "interval": "5000 paired draws of complete books; one training seed",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    review(a.run)
