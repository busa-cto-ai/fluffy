"""Measure teacher-forced primary-code likelihood under matched evidence swaps."""

import argparse
import json
from pathlib import Path

import torch
from fluffy.model import Config, Policy
from fluffy.runs import new_run_path
from fluffy.train import ROOT, chunks, digest
from fluffy.trajectory import compile_session, read_spans
from torch.nn import functional as F


@torch.inference_mode()
def score_pair(model, left, right):
    if (
        not torch.equal(left["user"], right["user"])
        or left["actions"] != right["actions"]
    ):
        raise ValueError("Pair requires identical user codes and action labels")
    changes = []
    for first, second in zip(left["events"], right["events"], strict=True):
        if first != second:
            if first["kind"] != "evidence" or {
                k: v for k, v in first.items() if k != "text"
            } != {k: v for k, v in second.items() if k != "text"}:
                raise ValueError("Only the text of one evidence publication may differ")
            changes.append((first, second))
    if len(changes) != 1:
        raise ValueError("Expected one changed publication")

    result = {}
    for sample, other in ((left, right), (right, left)):
        batch = compile_session(sample, model.c)
        alternative = compile_session({**sample, "events": other["events"]}, model.c)
        sums = dict.fromkeys(("matching", "swapped", "closed"), 0.0)
        count = 0
        cache = None
        device = model.book_offsets.device
        for (offset, chunk), (_, alternate) in zip(
            chunks(batch, 64, device), chunks(alternative, 64, device), strict=True
        ):
            state, cache = model.core(
                chunk["user"],
                chunk["previous"],
                chunk["status"],
                chunk["handles"],
                offset,
                cache,
            )

            # Score only voiced ticks where changing the accepted record actually
            # changed visible memory. An expired or superseded record contributes zero.
            def visible(spans):
                return [records for a, b, records in spans for _ in range(b - a)]

            changed = [
                a != b
                for a, b in zip(
                    visible(chunk["spans"]), visible(alternate["spans"]), strict=True
                )
            ]
            mask = chunk["active"].bool() & torch.tensor(changed, device=device)
            targets = chunk["assistant"][mask]
            if not len(targets):
                continue
            count += len(targets)
            for name, conditioned in (
                ("matching", read_spans(model, state, chunk["spans"])),
                ("swapped", read_spans(model, state, alternate["spans"])),
                ("closed", state),
            ):
                _, books = model.speech(conditioned[mask], targets)
                sums[name] += F.cross_entropy(
                    books[:, 0], targets[:, 0], reduction="sum"
                ).item()
        if not count:
            raise ValueError(
                "Pair needs voiced output while the changed evidence is visible"
            )
        mean = {name: total / count for name, total in sums.items()}
        result[sample["session_id"]] = {
            "voiced_ticks": count,
            "primary_nll_nats": mean,
            "swapped_minus_matching_nats": mean["swapped"] - mean["matching"],
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "datasets/fixture")
    p.add_argument("--pair", nargs=2, default=["original", "swap"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--untrained-smoke", action="store_true")
    args = p.parse_args()
    torch.manual_seed(71)
    torch.set_num_threads(1)
    index = json.loads((args.data / "index.json").read_text())
    entries = {row["session_id"]: row for row in index["sessions"]}
    samples = []
    for name in args.pair:
        row = entries[name]
        path = args.data / row["file"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Changed sample {name}")
        sample = torch.load(path, map_location="cpu", weights_only=True)
        if sample["codec"] != index["codec"] or sample["session_id"] != name:
            raise ValueError("Session or codec mismatch")
        samples.append(sample)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["provenance"]["codec"] != index["codec"]:
            raise ValueError("Checkpoint and data codecs differ")
        model = Policy(Config(**checkpoint["provenance"]["config"]))
        model.load_state_dict(checkpoint["policy"])
    else:
        model = Policy(Config(source_keys=True))
    report = {
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "pair": score_pair(model.eval().to(args.device), *samples),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
