"""Compare linear color readouts before and after the frozen audio depth projection."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from src.admission import Admission, file_hash
from src.codec import MimiCodec
from src.replay import load_policy

from .color_readout import classify, states, summarize
from .crossed_panel import EXPERIMENT
from .evaluate import write


def by_voice(predictions, rows):
    speakers = {row["session_id"]: row["speaker"] for row in rows}
    return {
        voice: summarize([r for r in predictions if speakers[r["session"]] == voice])
        for voice in sorted(set(speakers.values()))
    }


def measure(sets, feature):
    train = sets["training"]
    results = {}
    for panel, rows in sets.items():
        results[panel] = by_voice(classify(train, rows, feature), rows)
    held = []
    for voice in sorted({r["speaker"] for r in train}):
        fitting = [r for r in train if r["speaker"] != voice]
        held.extend(
            classify(fitting, [r for r in train if r["speaker"] == voice], feature)
        )
    results["leave_training_voice_out"] = by_voice(held, train)
    return results


@torch.inference_mode()
def run(args):
    results = EXPERIMENT / "results"
    ordinary = json.loads((results / "onset-head-01/report.json").read_text())["arms"][
        "ordinary"
    ]
    prior = json.loads((results / "code-trace-01/readout.json").read_text())
    checkpoint_hash = file_hash(args.checkpoint)
    if checkpoint_hash != ordinary["checkpoint_sha256"]:
        raise ValueError("Expected the ordinary head-only checkpoint")
    model = load_policy(SimpleNamespace(checkpoint=args.checkpoint, device="cuda"))
    codec = MimiCodec("cuda")
    weights = model.depth_start.weight.double().cpu()
    left, singular, basis = torch.linalg.svd(weights, full_matrices=False)
    if int(torch.linalg.matrix_rank(weights)) != weights.shape[0]:
        raise ValueError(
            "The retained-space control assumes independent projection rows"
        )
    admission = Admission()
    sets = {}
    inputs = set()
    report = {
        "checkpoint_sha256": checkpoint_hash,
        "input_manifests": {},
        "dimensions": {"speech": weights.shape[1], "projected": weights.shape[0]},
        "singular_value_range": [float(singular.min()), float(singular.max())],
        "cutoffs": {},
    }
    points = ("statement_end", "response_onset")
    for panel, root, expected_hash in (
        ("training", args.data, ordinary["training"]["manifest_sha256"]),
        (
            "onset-confirmation",
            EXPERIMENT / "data/onset-confirmation",
            ordinary["fresh"]["manifest_sha256"],
        ),
        (
            "reserved-phrasing",
            EXPERIMENT / "data/reserved-phrasing",
            prior["manifest_sha256"]["evaluation"],
        ),
    ):
        manifest = root / "manifest.jsonl"
        if file_hash(manifest) != expected_hash:
            raise ValueError(f"Unexpected {panel} manifest")
        report["input_manifests"][panel] = expected_hash
        training = panel == "training"
        rows = []
        for line in manifest.read_text().splitlines():
            row = json.loads(line)
            review = admission.source(
                root,
                row,
                {"paired"} if training else {"input"},
                {"train"} if training else {"evaluation"},
            )
            if review["input_sha256"] in inputs:
                raise ValueError("Duplicate audio across probe recordings")
            inputs.add(review["input_sha256"])
            features = states(
                model,
                codec,
                root / row.get("user_wav", row.get("wav")),
                row,
                include_projection=True,
            )
            for point in points:
                retained = basis @ features[point]
                rebuilt = (
                    left @ (singular * retained) + model.depth_start.bias.double().cpu()
                )
                torch.testing.assert_close(
                    rebuilt, features[point + "_projected"], atol=5e-5, rtol=1e-5
                )
                features[point + "_retained"] = retained
            rows.append(row | features)
        sets[panel] = rows
    for point in points:
        report["cutoffs"][point] = {
            name: measure(sets, point + suffix)
            for name, suffix in (
                ("speech", ""),
                ("projected", "_projected"),
                ("retained", "_retained"),
            )
        }
        # Quiet feedback and the frozen core also let us independently reproduce
        # the historical pre-projection classifier on the earlier reserved panel.
        before = prior["cutoffs"][point]["reserved"]["cases"]
        current = report["cutoffs"][point]["speech"]["reserved-phrasing"]
        predicted = {
            r["session"]: r for group in current.values() for r in group["cases"]
        }
        assert set(predicted) == {r["session"] for r in before}
        for r in before:
            other = predicted[r["session"]]
            assert (
                other["predicted"] == r["predicted"]
                and abs(other["score"] - r["score"]) < 1e-4
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("runs/b1-onset-01/fit/ordinary.pt")
    )
    p.add_argument("--data", type=Path, default=Path("work/b1-phrasing/clean-train"))
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
