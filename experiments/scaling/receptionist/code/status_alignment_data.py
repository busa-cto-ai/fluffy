"""Pair naturally worded status revisions with a canonical training-only teacher view."""

import json
import random
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, SERVICES, partition, schedule
from .evidence import SpanPolicy, TextWorker, label_bank
from .passage_context import VALUE, status_pair
from .reasoning_data import BASE

DESIGN = ROOT / "data/status-alignment.json"


def passage_pairs(part):
    recipe = json.loads(DESIGN.read_text())[part]
    split = "development" if part == "confirmation" else "train"
    for i in range(recipe["episodes"]):
        ep = recipe["start"] + i
        group = i % len(recipe["markers"])
        cycle = i // len(recipe["markers"])
        site = (group + cycle) % len(SERVICES)
        rng = random.Random(ep)
        words = {
            "actor": rng.choice(
                ("the desk", "the staff", "the front office", "reception")
            ),
            "entry": rng.choice(("notice", "rule", "entry", "schedule")),
        }
        markers = tuple(s.format(**words) for s in recipe["markers"][group])
        body, gold = schedule(
            split, ep, 1, site, omit_exception_field=bool((cycle // 2) % 2)
        )

        suffix = bool(cycle % 2)
        variants = status_pair(split, ep, body, gold, markers=markers, suffix=suffix)
        controls = status_pair(
            split, ep, body, gold, markers=("Current", "Superseded"), suffix=suffix
        )
        for rev, (variant, canonical) in enumerate(
            zip(variants, controls, strict=True)
        ):
            text, targets, stale = variant
            clean, answers, _ = canonical
            if (
                clean.replace("Current", markers[0]).replace("Superseded", markers[1])
                != text
            ):
                raise ValueError("The teacher view must differ only in status wording")
            if any(partition(v) != split for v in VALUE.findall(text)):
                raise ValueError("Factual inventory crossed partitions")
            if any(
                (t and t["value"]) != (a and a["value"])
                for t, a in zip(targets.values(), answers.values(), strict=True)
            ):
                raise ValueError("The wording intervention changed a target")
            yield ep, rev, group, site, text, targets, stale, clean, answers


@torch.inference_mode()
def cache(run, part, weight, device):
    dest = run / f"{part}.pt"
    provenance = {
        "part": part,
        "design": file_hash(DESIGN),
        "generator": file_hash(Path(__file__)),
        "parent": file_hash(weight),
        "encoder": file_hash(BASE / "modernbert/model.safetensors"),
        "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
        "schedule": file_hash(ROOT / "code/corpus.py"),
        "status": file_hash(ROOT / "code/passage_context.py"),
    }
    if provenance["parent"] != json.loads(DESIGN.read_text())["parent_sha256"]:
        raise ValueError("Expected the frozen rehearsal reader")
    if dest.exists():
        if torch.load(dest, weights_only=True)["provenance"] != provenance:
            raise ValueError("Cache identity changed")
        return
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    teacher = (
        SpanPolicy.from_bundle(
            torch.load(weight, map_location="cpu", weights_only=True)
        )
        .eval()
        .to(device)
    )
    day = torch.eye(len(DAYS), device=device).repeat_interleave(len(FIELDS), 0)[None]
    field = torch.eye(len(FIELDS), device=device).repeat(len(DAYS), 1)[None]
    rows = []
    for ep, rev, group, site, body, gold, stale, clean, answers in passage_pairs(part):
        title = f"{SERVICES[site].capitalize()} visitor schedule"
        x, g, offsets = worker.encode(body, title=title)
        row = label_bank(body, gold, x, g, offsets)
        starts = [a for j, (a, _) in enumerate(offsets) if j == 0 or g[j] != g[j - 1]]
        row.update(
            episode=ep,
            revision=rev,
            family="revision",
            marker_group=group,
            stale=torch.tensor([any(a <= s < b for a, b in stale) for s in starts]),
        )
        if part == "fit":
            cx, cg, coff = worker.encode(clean, title=title)
            other = label_bank(clean, answers, cx, cg, coff)
            if not torch.equal(other["labels"][:, 0], row["labels"][:, 0]) or int(
                cg.max()
            ) != int(g.max()):
                raise ValueError("Teacher and student sentence indices differ")
            bank = teacher.publish(cx[None].to(device).float(), cg[None].to(device))
            row["teacher"] = teacher(bank, day, field)[0][0].cpu()
        rows.append(row)
    temp = dest.with_suffix(".tmp")
    torch.save({"provenance": provenance, "rows": rows}, temp)
    temp.replace(dest)
