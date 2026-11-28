"""Assess all four handbook variants through the deployed reader's exact-span path."""

import argparse
import fcntl
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, write_json
from .evidence import SpanPolicy
from .listener_review import read
from .paraphrase_audio import audit, endpoints
from .paraphrase_data import DESIGN
from .paraphrase_fit import load


@torch.inference_mode()
def assess(run, name, device, *, path=None):
    matched = path is None
    path = path or endpoints(run)[name]
    weight_hash = file_hash(path)
    bundle = torch.load(path, weights_only=True, map_location="cpu")
    if matched and name != "original":
        curve = read(run / name / "curve.json")
        if (curve["weights"], curve["provenance"], curve["history"][-1]["step"]) != (
            weight_hash,
            bundle["paraphrase"],
            read(DESIGN)["steps"],
        ):
            raise ValueError("Expected the fixed final training checkpoint")
    reader = SpanPolicy.from_bundle(bundle).eval().to(device)
    days = torch.eye(len(DAYS), device=device)
    fields = torch.eye(len(FIELDS), device=device)
    cached = load(run, "development")
    records = []
    for r, entry in zip(cached["rows"], cached["manifest"], strict=True):
        if hashlib.sha256(r["body"].encode()).hexdigest() != entry["sha256"]:
            raise ValueError("Passage text differs from inventory")
        state = reader.publish(r["x"].float().to(device)[None], r["g"].to(device)[None])
        groups = {a: int(i) for (a, _), i in zip(r["offsets"], r["g"], strict=True)}
        for n, (target, left, right) in enumerate(r["labels"].tolist()):
            d, f = divmod(n, len(FIELDS))
            pred = reader.extract(
                state,
                days[None, d : d + 1],
                fields[None, f : f + 1],
                r["body"],
                r["offsets"],
            )
            span = pred["span"] if pred else None
            expected = (
                [r["offsets"][left][0], r["offsets"][right][1]] if target >= 0 else None
            )
            chosen = groups[span[0]] if pred else -1
            records.append(
                {
                    "episode": r["episode"],
                    "view": r["view"],
                    "revision": r["revision"],
                    "marker": r["marker_group"],
                    "day": d,
                    "field": f,
                    "target": target,
                    "chosen": chosen,
                    "obsolete": chosen >= 0 and bool(r["stale"][chosen]),
                    "span": span,
                    "expected": expected,
                }
            )
    folder = run / name
    folder.mkdir(exist_ok=True)
    tmp = folder / "written.tmp"
    write_json(
        tmp,
        {
            "weights": weight_hash,
            "bank": file_hash(run / "development.pt"),
            "trials": records,
        },
    )
    tmp.replace(folder / "written.json")


def by_book(report):
    groups = {}
    for r in report["trials"]:
        key = (r["episode"], r["day"], r["field"])
        variants = groups.setdefault(key, {})
        pair = r["view"], r["revision"]
        if pair in variants:
            raise ValueError("Duplicate written condition")
        variants[pair] = r
    scores = {}
    for (ep, _, _), variants in groups.items():
        rows = [variants[v, e] for v in range(2) for e in range(2)]
        first = rows[0]
        present = first["target"] >= 0
        if any((r["target"] >= 0) != present for r in rows) or [
            r["target"] for r in rows[:2]
        ] != [r["target"] for r in rows[2:]]:
            raise ValueError("A paraphrase changed the expected sentence or support")
        if present and rows[0]["target"] == rows[1]["target"]:
            raise ValueError("Edition swap failed to change the applicable sentence")
        s = scores.setdefault(ep, Counter())
        kind = "supported" if present else "missing"
        s[kind] += 1
        s[kind + "_all_four_exact"] += all(r["span"] == r["expected"] for r in rows)
        s[kind + "_individual_exact"] += sum(r["span"] == r["expected"] for r in rows)
        if present:
            s["obsolete"] += sum(r["obsolete"] for r in rows)
            s["supported_null"] += sum(r["chosen"] < 0 for r in rows)
            s["supported_answered_all_four"] += all(r["chosen"] >= 0 for r in rows)
            for e in (0, 1):
                a, b = variants[0, e], variants[1, e]
                s["wording_changed_sentence"] += a["chosen"] != b["chosen"]
                s["same_wrong_sentence_or_null"] += (
                    a["chosen"] == b["chosen"] != a["target"]
                )
    return scores


def summarize(run):
    cfg = read(DESIGN)
    paths = endpoints(run)
    groups, scores, provenance = {}, {}, {}
    markers = {}
    bank = file_hash(run / "development.pt")
    for name, path in paths.items():
        trace = run / name / "written.json"
        report = read(trace)
        if report["bank"] != bank or report["weights"] != file_hash(path):
            raise ValueError("Written comparisons require the same data and endpoint")
        groups[name] = by_book(report)
        scores[name] = dict(sum(groups[name].values(), Counter()))
        if len(report["trials"]) != cfg["development"]["count"] * 4 * len(DAYS) * len(
            FIELDS
        ):
            raise ValueError("Incomplete written evaluation")
        markers.update(
            {r["episode"]: r["marker"] for r in report["trials"] if r["view"] == 0}
        )
        provenance[name] = {"weights": report["weights"], "trace": file_hash(trace)}
    audio = audit(run)
    counts = {k: v["scores"] for k, v in audio.items()}
    comparisons = {}
    rng = np.random.default_rng(23861)
    ids = sorted(markers)
    # Keep whole books together and condition the interval on the eight first-view descriptions.
    draws = np.concatenate(
        [
            rng.choice(ix, (4000, len(ix)))
            for m in sorted(set(markers.values()))
            if (ix := [i for i, ep in enumerate(ids) if markers[ep] == m])
        ],
        axis=1,
    )
    denom = np.array([groups["original"][ep]["supported"] for ep in ids])
    curves = {}
    for seed in cfg["seeds"]:
        name = f"agreement-{seed}"
        control = f"supervised-{seed}"
        ps = [read(run / n / "curve.json") for n in (name, control)]
        if (
            ps[0]["provenance"]["banks"] != ps[1]["provenance"]["banks"]
            or ps[0]["provenance"]["seed"] != ps[1]["provenance"]["seed"]
        ):
            raise ValueError("Unmatched training data or minibatch seed")
        for key, obj in zip((name, control), ps, strict=True):
            curves[key] = {
                "sha256": file_hash(run / key / "curve.json"),
                "step": obj["history"][-1]["step"],
                "parameters": obj["provenance"]["parameters"],
                "calibration_all_four_exact": [
                    r["all_four_supported_exact"] for r in obj["history"]
                ],
            }
        for other in ("original", control):
            diff = np.array(
                [
                    groups[name][ep]["supported_all_four_exact"]
                    - groups[other][ep]["supported_all_four_exact"]
                    for ep in ids
                ]
            )
            contrast = 100 * diff[draws].sum(1) / denom[draws].sum(1)
            comparisons[f"{name} vs {other}"] = {
                "written_delta_pp": float(100 * diff.sum() / denom.sum()),
                "paired_book_interval_95_pp": np.quantile(
                    contrast, [0.025, 0.975]
                ).tolist(),
                "more_exact_written": bool(diff.sum() > 0),
                "more_exact_spoken": counts[name]["supported_all_four_spoken_correct"]
                > counts[other]["supported_all_four_spoken_correct"],
                "retained_missing_and_empty": all(
                    counts[name][k] >= counts[other][k]
                    for k in ("missing_all_four_spoken_correct", "empty_spoken")
                ),
            }
    write_json(
        ROOT / "results/paraphrase-agreement.json",
        {
            "design": file_hash(DESIGN),
            "development_bank": bank,
            "weights_and_traces": provenance,
            "training": curves,
            "written": scores,
            "audio": audio,
            "comparisons": comparisons,
            "met_criteria": all(
                c[k]
                for c in comparisons.values()
                for k in (
                    "more_exact_written",
                    "more_exact_spoken",
                    "retained_missing_and_empty",
                )
            ),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / f"written-{a.arm}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.arm == "summary":
            summarize(a.run)
        else:
            assess(a.run, a.arm, a.device)
