"""Counterfactual handbook editions that change which instruction applies."""

import argparse
import fcntl
import random
from pathlib import Path

from src.admission import file_hash

from .corpus import ROOT
from .evidence import TextWorker
from .listener_review import read
from .operator_data import DESIGN as BASE_DESIGN
from .operator_data import handbook
from .operator_transfer import EXTRA
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

DESIGN = ROOT / "data/instruction-scope.json"
PREVIOUS = Path("runs/receptionist-operator-01")


def editions(part, index, config, vocab):
    if part not in ("fit", "confirmation"):
        raise ValueError(part)
    rng = random.Random(f"scope/{part}/{index}")
    axis = ("edition", "audience")[index % 2]
    positive, negative = rng.choice(config[part + "_markers"][axis])
    rows = list(handbook("fit" if part == "fit" else "familiar", index, vocab))
    rule = rows[0]["sentence"]
    # Both positions contain the same verb with opposite modifiers. Balance position and polarity.
    verb = rng.randrange(2)
    variants = [r for r in rows[:-1] if r["op"] == verb]
    rng.shuffle(variants)
    prefix = variants[0]
    background = prefix["body"].removesuffix(".").split(". ")
    del background[rule]
    slots = sorted(rng.sample(range(len(background) + 2), 2))
    for name, active, explicit in (
        ("first", 0, False),
        ("second", 1, False),
        ("neither", None, False),
        ("explicit", None, True),
    ):
        parts = background.copy()
        if explicit:
            target = next(i for i, line in enumerate(parts) if " exception: " in line)
            form = ("doors open at {}", "doors close at {}", "visit room {}")[
                prefix["field"]
            ]
            # Reuse the withdrawn value in an explicit live exception. Only its live occurrence is supported.
            old = next(
                s for s in parts if s.startswith("Withdrawn schedule: ")
            ).split()[-1]
            parts[target] += ", " + form.format(old)
        for j, (slot, r) in enumerate(zip(slots, variants, strict=True)):
            instruction = r["body"].removesuffix(".").split(". ")[rule]
            parts.insert(
                slot, (positive if j == active else negative) + ": " + instruction
            )
        body = ". ".join(parts) + "."
        allow = variants[active]["allow"] if active is not None else None
        value = old if explicit else prefix["value"] if allow else None
        span = None
        if value:
            owner = next(
                s
                for s in parts
                if (
                    " exception: " in s
                    if explicit
                    else s.startswith("Normal weekday timetable: ")
                )
            )
            a = body.index(owner) + owner.index(value)
            span = {"value": value, "span": [a, a + len(value)]}
        yield {
            "episode": index,
            "edit": name,
            "axis": axis,
            "day": prefix["day"],
            "field": prefix["field"],
            "service": prefix["service"],
            "body": body,
            "sentence": slots[active] if active is not None else -1,
            "allow": allow,
            "gold": span,
        }


def vocab():
    cfg = read(BASE_DESIGN)
    return {
        **cfg,
        "fit_modifiers": cfg["fit_modifiers"] + read(EXTRA)["additional_modifiers"],
    }


def prepare(run, device):
    config = read(DESIGN)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    words = vocab()
    for part in ("fit", "confirmation"):
        bank = run / (part + ".pt")
        signature = {
            "split": part,
            "files": {
                p.name: file_hash(p)
                for p in (
                    DESIGN,
                    BASE_DESIGN,
                    EXTRA,
                    Path(__file__),
                    ROOT / "code/operator_data.py",
                    BASE / "modernbert/model.safetensors",
                    BASE / "modernbert/tokenizer.json",
                )
            },
        }
        if bank.exists():
            if load(bank)["provenance"] != signature:
                raise ValueError("Changed scope corpus")
            continue
        records = []
        for i in range(config[part + "_schedules"]):
            for r in editions(part, config[part + "_start"] + i, config, words):
                x, g, offsets = worker.encode(
                    r["body"], r["service"].capitalize() + " visitor schedule"
                )
                records.append({**r, "x": x, "g": g, "offsets": offsets})
        atomic_save({"provenance": signature, "rows": records}, bank)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(a.run, a.device)
