"""Cross old and new edition wording on the same unseen handbooks after training."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, SERVICES, schedule, write_json
from .evidence import SpanPolicy, TextWorker, label_bank
from .fact_rank_data import interleave
from .fact_rank_fit import PARENT, Bank, score
from .listener_review import read
from .passage_context import status_pair
from .reasoning_data import BASE
from .wording_scale_data import DESIGN, passages
from .wording_scale_review import shape


def supported_errors(cases, traces):
    # The span and stale labels are used after inference to classify each error.
    lookup = {
        (r["episode"], r["revision"]): (
            {a: int(g) for (a, _), g in zip(r["offsets"], r["g"], strict=True)},
            r["stale"].tolist(),
        )
        for r in cases
    }
    outcomes = {}
    for name, records in traces.items():
        counts = Counter()
        for r in records:
            target, chosen = r["expected_span"], r["selected_span"]
            if target is None:
                continue
            group, stale = lookup[r["episode"], r["revision"]]
            if chosen == target:
                reason = "exact"
            elif chosen is None:
                reason = "null"
            elif stale[group[chosen[0]]]:
                reason = "obsolete_rule"
            elif group[chosen[0]] == group[target[0]]:
                reason = "wrong_span_inside_applicable_rule"
            else:
                reason = "different_current_sentence"
            counts[reason] += 1
        outcomes[name] = dict(counts)
    return outcomes


def relabel(case, i, marker_pair, spec):
    ep, revision, group, site, text, *_ = case
    # Preserve every literal and sentence position. Change only the two descriptions.
    body, gold = schedule(
        "development", ep, 1, site, omit_exception_field=bool(i // 4 % 2)
    )
    suffix = f"({spec['markers'][group][0]})" in text
    edited = list(
        status_pair("development", ep, body, gold, markers=marker_pair, suffix=suffix)
    )[revision]
    updated = (ep, revision, 0, site, *interleave(ep, *edited))
    if shape(case, spec["markers"]) != shape(updated, [marker_pair]):
        raise ValueError("Rewording moved or changed a fact")
    return updated


@torch.inference_mode()
def study(run, device):
    cfg = read(DESIGN)
    training = read(ROOT / "results/wording-scale-development.json")
    paths = {
        "original": Path(cfg["reader"]),
        **{k: run / k / "reader.pt" for k in ("narrow", "varied")},
    }
    if {k: file_hash(p) for k, p in paths.items()} != training["weights"]:
        raise ValueError("Reader endpoint changed")
    base = (
        SpanPolicy.from_bundle(
            torch.load(PARENT, weights_only=True, map_location="cpu")
        )
        .eval()
        .to(device)
    )
    models = {
        k: SpanPolicy.from_bundle(torch.load(p, weights_only=True, map_location="cpu"))
        .eval()
        .to(device)
        for k, p in paths.items()
    }

    def grade(rows):
        bank = Bank(base, {"revision": rows}, device)
        ids = bank.indices["revision"]
        result = {}
        for name, model in models.items():
            values = score(bank.logits(model, ids), bank, ids, paired=True)
            result[name] = {
                k: values[k]
                for k in (
                    "exact_both",
                    "forced_exact_both",
                    "ordered_both",
                    "abstain_both",
                )
            }
        result["supported_pairs"] = int((bank.target[::2] >= 0).sum())
        result["missing_pairs"] = int((bank.target[::2] < 0).sum())
        return result

    # Four handbooks per varied training description, balanced over its sixteen repetitions.
    train_n = cfg["fit"]["count"]
    keep = {cfg["fit"]["first"] + i for i in range(train_n) if (i // 24) % 4 == 0}
    fit = {}
    for name in ("narrow", "varied"):
        data = torch.load(run / (name + ".pt"), weights_only=True, map_location="cpu")
        fit[name] = grade([r for r in data["rows"] if r["episode"] in keep])
    spec = cfg["development"]
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    rows = {k: [] for k in ("narrow_wording", "extra_wording", "reserved_wording")}
    original = torch.load(
        run / "development.pt", weights_only=True, map_location="cpu"
    )["rows"]
    for index, case in enumerate(passages("development")):
        i = index // 2
        if i >= 60:
            break
        ep, rev, _group, site, *_ = case
        rows["reserved_wording"].append(original[index])
        for key, n, offset in (("narrow_wording", 4, 0), ("extra_wording", 20, 4)):
            # Consecutive cycles rotate the description against the fixed reserved family.
            j = (i + i // n) % n
            replaced = relabel(case, i, cfg["training_markers"][offset + j], spec)
            text, answers, stale = replaced[4:]
            x, g, bounds = worker.encode(
                text, title=f"{SERVICES[site].capitalize()} visitor schedule"
            )
            row = label_bank(text, answers, x, g, bounds)
            starts = [
                a for t, (a, _) in enumerate(bounds) if t == 0 or g[t] != g[t - 1]
            ]
            row.update(
                episode=ep,
                revision=rev,
                marker_group=j,
                family="revision",
                stale=torch.tensor([any(a <= s < b for a, b in stale) for s in starts]),
            )
            rows[key].append(row)
    for key, n in (
        ("narrow_wording", 4),
        ("extra_wording", 20),
        ("reserved_wording", 6),
    ):
        counts = Counter(r["marker_group"] for r in rows[key])
        if (
            len(counts) != n
            or len(set(counts.values())) != 1
            or sum(counts.values()) != 120
        ):
            raise ValueError("Incomplete or unbalanced descriptions")
    scores = {k: grade(v) for k, v in rows.items()}
    # Cross-check the feature-bank score against the primary direct extraction on the same requests.
    details = read(run / "development-traces.json")
    eps = {r["episode"] for r in rows["reserved_wording"]}
    for name, records in details.items():
        pairs = Counter()
        for r in records:
            if r["episode"] in eps and r["expected_span"] is not None:
                pairs[r["episode"], r["day"], r["field"]] += (
                    r["expected_span"] == r["selected_span"]
                )
        if scores["reserved_wording"][name]["exact_both"] != sum(
            v == 2 for v in pairs.values()
        ):
            raise ValueError(
                "Compact scoring disagrees with the deployed extraction path"
            )
    write_json(
        ROOT / "results/wording-scale-transfer.json",
        {
            "design": file_hash(DESIGN),
            "scorer": file_hash(Path(__file__)),
            "weights": training["weights"],
            "scope": "Post-training diagnostic, one seed. The first 60 development handbooks retain their draw of times, rooms, day exceptions, slot support and physical sentence order. The only edit is the pair of status descriptions. Training scores use 96 identical training identities under both training corpora.",
            "in_sample": fit,
            "held_out_books": scores,
            "reserved_supported_extractions": supported_errors(original, details),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    study(a.run, a.device)
