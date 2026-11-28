"""Verify evidence ordering, exact spans and generated speech for both matched fits."""

import argparse
import fcntl
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.admission import file_hash
from src.evidence import asset_dir
from src.model_store import verify_release

from .corpus import ROOT, WORK, write_json
from .fact_rank_data import DESIGN, load_bank
from .fact_rank_fit import ALIGNMENT, PARENT, REHEARSAL, rival_labels
from .listener_review import read
from .long_voice import command
from .reasoning_data import BASE
from .reasoning_review import microphone
from .status_abstention import rank, summarize
from .voice import CODEC


def weights_for(run):
    selections = {}
    weights = {"parent": PARENT}
    original = torch.load(PARENT, map_location="cpu", weights_only=True)["weights"]
    if file_hash(PARENT) != read(DESIGN)["parent"]:
        raise ValueError("Unexpected baseline reader")
    for arm in ("listwise", "contrastive"):
        selection = read(run / arm / "selection.json")
        path = Path(selection["path"])
        training = read(run / arm / "calibration.json")
        params = torch.load(path, map_location="cpu", weights_only=True)
        if (
            file_hash(path) != selection["sha256"]
            or params["fact_ranking_step"] != selection["evaluated"]["step"]
            or training["provenance"]["design"] != file_hash(DESIGN)
            or training["history"][-1]["step"] != read(DESIGN)["steps"]
            or any(
                not torch.equal(t, params["weights"][name])
                for name, t in original.items()
            )
        ):
            raise ValueError("Checkpoint identity or frozen weights changed")
        selections[arm] = {
            **selection,
            "training": training["provenance"],
            "completed_steps": training["history"][-1]["step"],
        }
        weights[arm] = path
    if (
        selections["listwise"]["training"]["banks"]
        != selections["contrastive"]["training"]["banks"]
    ):
        raise ValueError("Training examples differed between arms")
    return weights, selections


def pairs(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r["key"])].append(r)
    by_episode = defaultdict(Counter)
    for (ep, _), pair in grouped.items():
        if (
            len(pair) != 2
            or {r["revision"] for r in pair} != {0, 1}
            or pair[0]["supported"] != pair[1]["supported"]
        ):
            raise ValueError("Expected the same request under both polarity swaps")
        if pair[0]["supported"]:
            s = by_episode[ep]
            s["pairs"] += 1
            s["ordered"] += sum(r["ordered"] for r in pair)
            s["ordered_both"] += all(r["ordered"] for r in pair)
            s["forced_both"] += all(r["exact"] for r in pair)
    return by_episode


def measure(rows):
    return {
        "natural": summarize(rows, 0),
        "forced": summarize(rows, float("-inf"))["supported"],
        "ordering": dict(sum_counters(pairs(rows).values())),
    }


def sum_counters(counts):
    total = Counter()
    for c in counts:
        total.update(c)
    return total


def paired_interval(cases, marker_groups):
    # Resample handbooks within each of the eight fixed wording families.
    totals = {arm: pairs(rows) for arm, rows in cases.items()}
    ids = sorted(totals["parent"])
    rng = np.random.default_rng(18037)
    groups = [
        [i for i, ep in enumerate(ids) if marker_groups[ep] == group]
        for group in sorted(set(marker_groups.values()))
    ]
    draws = np.concatenate(
        [rng.choice(group, size=(4000, len(group))) for group in groups], axis=1
    )
    denom = np.array([totals["parent"][ep]["pairs"] for ep in ids])
    result = {}
    for a, b in (
        ("contrastive", "listwise"),
        ("contrastive", "parent"),
        ("listwise", "parent"),
    ):
        delta = np.array(
            [totals[a][ep]["forced_both"] - totals[b][ep]["forced_both"] for ep in ids]
        )
        sampled = 100 * delta[draws].sum(1) / denom[draws].sum(1)
        result[a + "_minus_" + b] = {
            "difference_points": float(100 * delta.sum() / denom.sum()),
            "interval_95_points": np.quantile(sampled, [0.025, 0.975]).tolist(),
        }
    return result


def text_panel(run, weights, layout, device):
    rows = load_bank(run, "fresh", layout, device)
    rivals = [
        neg
        for a, b in zip(rows[::2], rows[1::2], strict=True)
        for neg in rival_labels(a, b)
    ]
    groups = {r["episode"]: r["marker_group"] for r in rows}
    choices = {arm: rank(w, rows, device, rivals=rivals) for arm, w in weights.items()}
    for arm in ("listwise", "contrastive"):
        if any(
            (a["margin"] <= 0) != (b["margin"] <= 0)
            or (a["key"], a["revision"]) != (b["key"], b["revision"])
            for a, b in zip(choices[arm], choices["parent"], strict=True)
        ):
            raise ValueError("The support decision or trial changed")
    trace = run / f"decisions-{layout}.json"
    write_json(trace, choices)
    return {
        "handbooks": len(groups),
        "passages": len(rows),
        "bank_sha256": file_hash(run / f"fresh-{layout}.pt"),
        "trace_sha256": file_hash(trace),
        "scores": {arm: measure(decisions) for arm, decisions in choices.items()},
        "per_family": [
            {
                "markers": markers,
                "scores": {
                    arm: measure([r for r in decisions if groups[r["key"][0]] == i])
                    for arm, decisions in choices.items()
                },
            }
            for i, markers in enumerate(read(DESIGN)["fresh"]["markers"])
        ],
        "forced_both_paired_intervals": paired_interval(choices, groups),
    }


def review(run, device):
    verify_release(BASE.name, BASE)
    for name, info in read(BASE.parents[1] / (BASE.name + ".json"))["files"].items():
        path = BASE / name
        if name.startswith("bert/"):
            path = asset_dir() / path.name
        elif name.startswith("modernbert/"):
            path = WORK / "modernbert-base" / path.name
        elif name == "mimi.safetensors":
            path = CODEC
        if file_hash(path) != info["sha256"]:
            raise ValueError(f"Effective inference asset changed: {name}")
    weights, selections = weights_for(run)
    text_scores = {
        layout: text_panel(run, weights, layout, device)
        for layout in ("block", "interleaved")
    }
    write_json(run / "text.json", text_scores)
    fresh_parent = run / "parent-interleaved"
    audio = {}
    with (run / "audio.log").open("a") as log:
        if not fresh_parent.exists():
            with TemporaryDirectory(dir=run) as tmp:
                out = Path(tmp) / "audio"
                command(
                    "evaluate",
                    [
                        out,
                        "--panel",
                        "interleaved-rules",
                        "--reader-query",
                        "top1",
                        "--speech-folder",
                        "speech-meridiem-v2",
                        "--device",
                        device,
                        "--listener",
                        BASE / "listener.pt",
                        "--retrieval",
                        BASE / "retrieval.pt",
                        "--reader",
                        PARENT,
                        "--voice",
                        BASE / "voice.pt",
                    ],
                    log,
                )
                out.rename(fresh_parent)
        for arm in ("listwise", "contrastive"):
            panels = {"interleaved-rules": fresh_parent}
            if arm == "contrastive":
                panels.update(
                    {
                        "weekdays": REHEARSAL / "weekdays",
                        "wording-transfer": ALIGNMENT / "wording-transfer-rehearsal",
                    }
                )
            audio[arm] = {
                panel: microphone(
                    run / arm,
                    panel,
                    weights[arm],
                    device,
                    log,
                    previous=prior,
                    previous_reader=PARENT,
                )
                for panel, prior in panels.items()
            }
    write_json(
        ROOT / "results/fact-ranking-development.json",
        {
            "scope": "Matched single-seed fits. The 96 fresh handbook identities are shared between physical layouts. Each has two status revisions and 15 text-side requests. Interleaved microphone trials use 48 existing development recordings paired with fresh passages. Speech scores use generated WAVs and local Whisper.",
            "design_sha256": file_hash(DESIGN),
            "parent_sha256": file_hash(PARENT),
            "selections": selections,
            "text": text_scores,
            "microphone": audio,
            "parent_interleaved_trace_sha256": file_hash(fresh_parent / "traces.jsonl"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        review(a.run, a.device)
