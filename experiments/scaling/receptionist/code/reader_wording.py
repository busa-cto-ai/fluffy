"""Hold handbook values and exceptions fixed while changing only sentence-status wording."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, SERVICES, schedule, write_json
from .evidence import TextWorker, label_bank
from .listener_review import read
from .passage_context import status_pair
from .reader_rehearsal import REHEARSAL
from .reasoning_data import BASE
from .reasoning_review import fresh, revision_pairs


def run(directory, device):
    card = read(ROOT / "results/reader-rehearsal-development.json")
    source = directory / "rehearsal-banks/confirmation.pt"
    decisions = directory / "confirmation-decisions.json"
    if (file_hash(source), file_hash(decisions)) != (
        card["confirmation"]["bank_sha256"],
        card["confirmation"]["trace_sha256"],
    ):
        raise ValueError("Expected the original confirmation passages and decisions")
    weights = {
        "parent": BASE / "reader.pt",
        "challenger": Path(card["selection"]["path"]),
    }
    if file_hash(weights["challenger"]) != card["reader_sha256"]:
        raise ValueError("Changed rehearsal reader")
    source_rows = torch.load(source, weights_only=True)["rows"]
    recipe = read(REHEARSAL)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    by_episode = defaultdict(list)
    for row in source_rows:
        if row["family"] == "revision":
            by_episode[row["episode"]].append(row)
    replaced = []
    descriptions = {}
    for ep, pair in by_episode.items():
        i = ep - recipe["confirmation"]["start"]
        site = ep % len(SERVICES)
        body, keys = schedule(
            "development", ep, 1, site, omit_exception_field=bool((i // 4) % 2)
        )
        markers = next(
            p
            for p in recipe["confirmation_markers"]
            if all(m in pair[0]["body"] for m in p)
        )
        suffix = "(" + markers[0] + ")" in pair[0]["body"]
        descriptions[ep] = markers[0]
        control = ("Current", "Superseded")
        arms = status_pair(
            "development", ep, body, keys, markers=control, suffix=suffix
        )
        for (new, gold, _), old in zip(
            arms, sorted(pair, key=lambda r: r["revision"]), strict=True
        ):
            if (
                new.replace(control[0], markers[0]).replace(control[1], markers[1])
                != old["body"]
            ):
                raise ValueError("The rewrite changed more than the two status phrases")
            x, g, offsets = worker.encode(
                new, title=f"{SERVICES[site].capitalize()} visitor schedule"
            )
            item = label_bank(new, gold, x, g, offsets)
            for target, (sent, l, r) in zip(
                gold.values(), old["labels"].tolist(), strict=True
            ):
                value = (
                    None
                    if sent < 0
                    else old["body"][old["offsets"][l][0] : old["offsets"][r][1]]
                )
                if value != (target["value"] if target else None):
                    raise ValueError(
                        "The wording substitution changed the expected answer"
                    )
            item.update(episode=ep, revision=old["revision"], family="revision")
            replaced.append(item)
    dest = directory / "wording"
    dest.mkdir(exist_ok=True)
    cache = dest / "standardized.pt"
    tmp = cache.with_suffix(".tmp")
    torch.save(
        {
            "provenance": {"part": cache.stem, "design": file_hash(REHEARSAL)},
            "rows": replaced,
        },
        tmp,
    )
    tmp.replace(cache)
    trace = dest / "decisions.json"
    standard = fresh(trace, cache, REHEARSAL, weights, device)
    results = {}
    for arm, records in (("original", read(decisions)), ("standardized", read(trace))):
        results[arm] = {}
        for name in weights:
            rows = [r for r in records[name] if r["family"] == "revision"]
            results[arm][name] = {
                "all": revision_pairs(rows),
                **{
                    phrase: revision_pairs(
                        [r for r in rows if descriptions[r["episode"]] == phrase]
                    )
                    for phrase in sorted(set(descriptions.values()))
                },
            }
    write_json(
        ROOT / "results/reader-wording-development.json",
        {
            "scope": "Post-hoc wording intervention on the 96 conflicting-edition handbooks from confirmation. Standardized wording uses the previously trained labels Current and Superseded. The audio listener is bypassed. Both readers receive the intended day and field.",
            "source_sha256": file_hash(source),
            "reader_sha256": card["reader_sha256"],
            "original_trace_sha256": file_hash(decisions),
            "standardized": standard,
            "paired": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    run(args.run, args.device)
