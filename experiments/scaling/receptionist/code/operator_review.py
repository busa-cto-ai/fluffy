"""Verify spoken multi-field retention and combine independently trained readouts."""

import argparse
import asyncio
import fcntl
import random
import re
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, SERVICES, inventory, write_json
from .default_rule_fit import HASHES, REHEARSAL
from .evidence import SpanPolicy, TextWorker, label_bank
from .field_review import browser_trial
from .governing_fit import assess
from .inheritance_review import human
from .operator_audio import evaluate as spoken
from .operator_fit import PARENT
from .ordinary_fields_fit import assess_fields
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_duplex import audit, replay_browser, trial_name
from .weekday_states import load


def combine(run):
    path = run / "enhanced"
    path.mkdir(exist_ok=True)
    expanded = load(run / "transfer/factored/reader.pt")
    ordinary = load(run / "combined/reader.pt")
    seed = load(PARENT)["weights"]
    if any(
        not torch.equal(bank["weights"][k], v)
        for bank in (expanded, ordinary)
        for k, v in seed.items()
    ):
        raise ValueError("The readouts do not share the same frozen parent")
    expanded["ordinary_fields"] = True
    expanded["weights"].update(
        {k: v for k, v in ordinary["weights"].items() if k.startswith("ordinary.")}
    )
    if set(expanded["weights"]) != set(ordinary["weights"]):
        raise ValueError("Different module definitions")
    SpanPolicy.from_bundle(expanded)
    dest = path / "reader.pt"
    if dest.exists():
        old = load(dest)
        if any(
            not torch.equal(v, old["weights"][k])
            for k, v in expanded["weights"].items()
        ):
            raise ValueError("Combined export changed")
    else:
        atomic_save(expanded, dest)


def remap(row, selected):
    body = row["body"]
    gold = {}
    for i in range(3):
        _, a, b = row["labels"][i].tolist()
        span = None
        if a >= 0:
            start, end = row["offsets"][a][0], row["offsets"][b][1]
            old = body[start:end]
            value = selected[i] if i < 2 else old
            if len(old) != len(value):
                raise ValueError("Unmatched value width")
            body = body[:start] + value + body[end:]
            span = {"value": value, "span": [start, end]}
        for d in range(5):
            gold[d, i] = span
    return body, {(d, i): gold[d, i] for d in range(5) for i in range(3)}


def same_meridiem(rows, device):
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    choices = {}
    for i in sorted({r["episode"] for r in rows}):
        stale = set()
        for r in (r for r in rows if r["episode"] == i and r["edit"] == "complete"):
            active = []
            for _, a, b in r["labels"][:2].tolist():
                active.append(r["body"][r["offsets"][a][0] : r["offsets"][b][1]])
            stale.update(set(re.findall(r"\b\d\d:\d\d\b", r["body"])) - set(active))
        pool = [
            t
            for t in inventory("development", "opening")
            if (t < "12:00") == bool(i % 2) and t not in stale
        ]
        times = random.Random(f"same-meridiem/{i}").sample(pool, 4)
        choices[i] = [sorted(times[:2]), sorted(times[2:])]
    shifted = []
    for r in rows:
        body, keys = remap(r, choices[r["episode"]][r["edition"]])
        x, g, offsets = worker.encode(
            body, SERVICES[r["episode"] % 3].capitalize() + " visitor schedule"
        )
        shifted.append(
            {
                **label_bank(body, keys, x, g, offsets),
                **{k: r[k] for k in ("episode", "edition", "edit")},
            }
        )
    return shifted


@torch.inference_mode()
def retention(run, device):
    original = load(run / "ordinary-confirmation.pt")["rows"]
    shifted = same_meridiem(original, device)
    if file_hash(REHEARSAL / "confirmation.pt") != HASHES["confirmation"]:
        raise ValueError("Changed earlier-domain confirmation")
    older = load(REHEARSAL / "confirmation.pt")["rows"]
    free = load(Path("runs/receptionist-inheritance-01/wording/confirmation.pt"))[
        "rows"
    ]
    out = {}
    for name, p in (
        ("parent", PARENT),
        ("factored", run / "factored/reader.pt"),
        ("combined", run / "combined/reader.pt"),
        ("enhanced", run / "enhanced/reader.pt"),
    ):
        m = SpanPolicy.from_bundle(load(p)).eval().to(device)
        out[name] = {
            "reader": file_hash(p),
            "shifted": assess_fields(m, shifted, device),
            "original": assess_fields(m, original, device),
            "earlier": assess(m, older, device)["all"],
            "prose": assess(m, free, device)["all"],
        }
    write_json(ROOT / "results/operator-retention.json", out)


async def paced(run, device):
    reader = run / "enhanced/reader.pt"
    root = run / "browser"
    options = {"endpoint_grace_ticks": 2, "reader": reader, "output_root": root}
    if not (root / trial_name("parent", 2, None) / "duplex").exists():
        await replay_browser(
            run, "parent", device, prepare_trial=browser_trial, **options
        )
    audit(run, "parent", study="operator-enhanced", **options)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "task",
        choices=(
            "combine",
            "retention",
            "factored-human",
            "enhanced-human",
            "enhanced-audio",
            "paced",
        ),
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.task + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.task == "combine":
            combine(a.run)
        elif a.task == "retention":
            retention(a.run, a.device)
        elif a.task == "enhanced-audio":
            spoken(a.run, "enhanced", a.device)
        elif a.task == "paced":
            asyncio.run(paced(a.run, a.device))
        else:
            arm = a.task.split("-")[0]
            human(a.run, "operator-" + arm, a.run / arm / "reader.pt", a.device)
