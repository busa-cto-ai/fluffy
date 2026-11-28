"""Change only the number of status descriptions used on otherwise identical schedules."""

import hashlib
import random

from .corpus import ROOT, SERVICES, partition, schedule
from .fact_rank_data import interleave
from .listener_review import read
from .passage_context import VALUE, status_pair
from .status_alignment_audio import paired_calls

DESIGN = ROOT / "data/wording-scale.json"


def passages(part, arm=None):
    cfg = read(DESIGN)
    spec = cfg[part]
    if (part == "fit") != (arm in ("narrow", "varied")):
        raise ValueError("Choose a training arm only for the fit partition")
    markers = cfg["training_markers"] if arm else spec["markers"]
    split = "development" if part == "development" else "train"
    for i in range(spec["count"]):
        ep = spec["first"] + i
        cycle, index = divmod(i, len(markers))
        # Rotate the fit wording across independently sampled layouts and schedules.
        order = list(range(len(markers)))
        if arm:
            random.Random(f"wording-scale/{cycle}").shuffle(order)
        group = order[index]
        if arm == "narrow":
            group %= 4
        site = (i + cycle) % len(SERVICES)
        suffix = bool(cycle % 2) if not arm else bool(i % 2)
        layout = "interleaved" if part != "fit" or (i // 2) % 2 else "block"
        original, gold = schedule(
            split, ep, 1, site, omit_exception_field=bool(i // 4 % 2)
        )
        for rev, (text, keys, stale) in enumerate(
            status_pair(
                split, ep, original, gold, markers=markers[group], suffix=suffix
            )
        ):
            if layout == "interleaved":
                text, keys, stale = interleave(ep, text, keys, stale)
            if any(partition(v) != split for v in VALUE.findall(text)):
                raise ValueError("A fact crossed the whole-value split")
            yield ep, rev, group, site, text, keys, stale


def manifest_row(case):
    ep, rev, group, site, text, _, _ = case
    return {
        "episode": ep,
        "revision": rev,
        "marker_group": group,
        "site": site,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def audio_cases(split):
    yield from paired_calls(
        split, passages("development"), read(DESIGN)["development"]["markers"]
    )


def prepare(run, part, arm, worker):
    import torch

    from src.admission import file_hash

    from .evidence import label_bank
    from .reasoning_data import BASE
    from .refine_voice import atomic_save

    name = arm or part
    dest = run / f"{name}.pt"
    provenance = {
        "design": file_hash(DESIGN),
        "part": part,
        "arm": arm,
        "encoder": file_hash(BASE / "modernbert/model.safetensors"),
        "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
        "code": {
            s: file_hash(ROOT / f"code/{s}.py")
            for s in (
                "wording_scale_data",
                "fact_rank_data",
                "evidence",
                "passage_context",
                "corpus",
            )
        },
    }
    if dest.exists():
        cached = torch.load(dest, map_location="cpu", weights_only=True)
        if cached["provenance"] != provenance:
            raise ValueError("Passage cache differs from the requested curriculum")
        return
    rows, manifest = [], []
    for case in passages(part, arm):
        ep, rev, group, site, text, keys, stale = case
        x, g, offsets = worker.encode(
            text, title=f"{SERVICES[site].capitalize()} visitor schedule"
        )
        row = label_bank(text, keys, x, g, offsets)
        starts = [a for j, (a, _) in enumerate(offsets) if not j or g[j] != g[j - 1]]
        row.update(
            episode=ep,
            revision=rev,
            family="revision",
            marker_group=group,
            stale=torch.tensor([any(a <= s < b for a, b in stale) for s in starts]),
        )
        rows.append(row)
        manifest.append(manifest_row(case))
    if len(rows) != 2 * read(DESIGN)[part]["count"]:
        raise ValueError("Incomplete curriculum")
    atomic_save({"provenance": provenance, "rows": rows, "manifest": manifest}, dest)


if __name__ == "__main__":
    import argparse
    import fcntl
    from pathlib import Path

    from .evidence import TextWorker
    from .reasoning_data import BASE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.run.mkdir(exist_ok=True, parents=True)
    with (args.run / "cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker = TextWorker("modern", args.device, directory=BASE / "modernbert")
        for part, arm in (
            ("fit", "narrow"),
            ("fit", "varied"),
            ("calibration", None),
            ("development", None),
        ):
            prepare(args.run, part, arm, worker)
