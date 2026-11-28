"""Select the clause refinement using the registered development criteria and verify its tensors."""

import argparse
import json
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, write_json
from .measure import tokens


def morning_times(panel, voice_hash):
    result = json.loads((panel / "report.json").read_text())
    if result["split"] != "development" or result["voice_sha256"] != voice_hash:
        raise ValueError("Mismatched opening or closing time evaluation")
    examples = [r for r in result["phrases"] if r["text"].endswith("a.m.")]
    transcripts = [tokens(r["conditions"]["generated"]["transcript"]) for r in examples]
    return {
        "utterances": len(examples),
        "transcribed_a_m": sum(t[-2:] == ["ay", "em"] for t in transcripts),
        "exact_utterance": sum(
            t == tokens(r["text"]) for t, r in zip(transcripts, examples, strict=True)
        ),
    }


def select(run, parent, factual):
    protocol = ROOT / "data/clause-refinement.json"
    progress = json.loads((run / "progress.json").read_text())
    curve = progress["curve"]
    if progress["status"] != "budget_reached" or [r["step"] for r in curve] != [
        3000,
        6000,
        9000,
        12000,
    ]:
        raise ValueError("Expected the complete four-checkpoint comparison")
    start = json.loads(factual.read_text())["runs"]["candidate"]
    parent_hash = file_hash(parent)
    controls = json.loads((run / "clauses-parent/report.json").read_text())
    if (
        start["voice_sha256"] != parent_hash
        or controls["voice_sha256"] != parent_hash
        or start["exact"] != 48
    ):
        raise ValueError("Development controls do not match the registered parent")
    baseline = progress["clause_parent"]
    if baseline != controls["scores"]["candidate"]:
        raise ValueError("Calibration baseline changed")
    eligible = []
    for row in curve:
        weight = run / "training" / f"voice-step-{row['step']:06}.pt"
        row["morning_times"] = morning_times(
            run / f"dev-{row['step']:06}", row["voice_sha256"]
        )
        if file_hash(weight) != row["voice_sha256"]:
            raise ValueError(f"Checkpoint differs from scored audio: {weight}")
        if (
            row["exact"] >= start["exact"]
            and row["abstention_passed"]
            and row["median_aligned_mel_db"] <= start["median_aligned_mel_db"] + 0.10
            and row["clauses"]["exact"] >= baseline["exact"]
            and row["clauses"]["median_aligned_mel_db"]
            < baseline["median_aligned_mel_db"]
        ):
            eligible.append(row)
    best = min(
        eligible,
        key=lambda r: (r["clauses"]["median_aligned_mel_db"], r["step"]),
        default=None,
    )
    path = run / "training" / f"voice-step-{best['step']:06}.pt" if best else parent
    old = torch.load(parent, map_location="cpu", weights_only=True)
    new = torch.load(path, map_location="cpu", weights_only=True)
    if any(
        old[k] != new[k] for k in ("voice", "language", "lexicon", "timing_residual")
    ):
        raise ValueError("Fixed pronunciation, voice or timing architecture changed")
    changed = [
        k for k, v in new["weights"].items() if not torch.equal(v, old["weights"][k])
    ]
    if (
        new["weights"].keys() != old["weights"].keys()
        or any(
            not k.startswith(("phase.", "frame.", "acoustic.", "out.", "semantic."))
            for k in changed
        )
        or bool(changed) != bool(best)
    ):
        raise ValueError("Unexpected tensor changes")
    report = {
        "protocol_sha256": file_hash(protocol),
        "parent_sha256": parent_hash,
        "parent_facts": {
            k: start[k] for k in ("exact", "held_out_phrases", "median_aligned_mel_db")
        },
        "parent_clauses": baseline,
        "parent_morning_times": morning_times(factual.parent, parent_hash),
        "curve": curve,
        "eligible_steps": [r["step"] for r in eligible],
        "selected_step": best["step"] if best else 0,
        "selected_voice": str(path),
        "selected_sha256": file_hash(path),
        "changed_tensors": changed,
        "unchanged_tensors": len(old["weights"]) - len(changed),
        "final_evaluation": "sealed",
    }
    write_json(run / "selection.json", report)
    print("Selected", report["selected_step"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--factual-comparison", type=Path, required=True)
    a = p.parse_args()
    select(a.run, a.parent, a.factual_comparison)
