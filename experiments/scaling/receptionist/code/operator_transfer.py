"""Train varied modifier constructions and test the learned composition on new quartets."""

import argparse
import fcntl
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, write_json
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .operator_data import DESIGN, handbook
from .operator_fit import train
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

EXTRA = ROOT / "data/operator-transfer.json"


def changed_words(phrase, other):
    words = phrase.split()
    opposite = other.split()
    lo = 0
    while lo < min(len(words), len(opposite)) and words[lo] == opposite[lo]:
        lo += 1
    hi = len(words)
    j = len(opposite)
    while hi > lo and j > lo and words[hi - 1] == opposite[j - 1]:
        hi -= 1
        j -= 1
    if hi == lo:
        lo = max(0, lo - 1)
        hi = lo + 1
    start = sum(len(w) + 1 for w in words[:lo])
    return start, start + len(" ".join(words[lo:hi]))


def encode(run, folder, device):
    cfg = read(DESIGN)
    extra = read(EXTRA)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    for part in ("fit", "confirmation"):
        path = folder / (part + ".pt")
        prov = {
            "study": file_hash(DESIGN),
            "split": part,
            "variants": file_hash(EXTRA),
            "source": file_hash(Path(__file__)),
            "base_generator": file_hash(ROOT / "code/operator_data.py"),
            "encoder": file_hash(BASE / "modernbert/model.safetensors"),
            "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
        }
        if path.exists():
            if load(path)["provenance"] != prov:
                raise ValueError("Changed transfer design")
            continue
        fit = part == "fit"
        opts = {
            **cfg,
            "fit_modifiers": cfg["fit_modifiers"] + extra["additional_modifiers"],
            "fresh_modifiers": extra["confirmation_modifiers"],
            "fresh_verbs": extra["confirmation_verbs"],
        }
        rows = []
        for i in range(cfg["fit_books"] if fit else cfg["evaluation_books"]):
            idx = i if fit else extra["confirmation_start"] + i
            group = list(handbook("fit" if fit else "both", idx, opts))
            for n, row in enumerate(group):
                x, g, off = worker.encode(
                    row["body"], row["service"].capitalize() + " visitor schedule"
                )
                for key in ("verb", "modifier"):
                    a, b = row.get(key + "_chars", (-1, -1))
                    if key == "modifier" and a >= 0:
                        lo, hi = changed_words(row[key], group[n ^ 1][key])
                        a, b = a + lo, a + hi
                    mask = torch.tensor([i < b and j > a for i, j in off])
                    if mask.any() != (row["sentence"] >= 0):
                        raise ValueError("Unmatched token target")
                    row[key + "_mask"] = mask
                row.update(x=x, g=g, offsets=off)
                rows.append(row)
        if fit:
            orig = load(run / "fit.pt")["rows"]
            for old, new in zip(orig, rows, strict=True):
                if old["body"].replace(old.get("modifier", "___"), "MOD", 1) != new[
                    "body"
                ].replace(new.get("modifier", "___"), "MOD", 1):
                    # A decoy can contain the same modifier; replace only the annotated span.
                    def strip(r):
                        if r["sentence"] < 0:
                            return r["body"]
                        a, b = r["modifier_chars"]
                        return r["body"][:a] + "MOD" + r["body"][b:]

                    if strip(old) != strip(new):
                        raise ValueError("Changed factual or lexical content")
        atomic_save({"rows": rows, "provenance": prov}, path)


@torch.inference_mode()
def measure(model, rows, device):
    quartets = {}
    versions = seen = mode = correct = 0
    negative = off = 0
    by_phrase = {}
    for r in rows:
        x = r["x"][None].float().to(device)
        g = r["g"][None].to(device)
        loc, _, perm, _ = model.operator(x, g)
        if r["sentence"] < 0:
            negative += 1
            off += int(loc.argmax(-1) == 0)
            continue
        versions += 1
        seen += int(loc.argmax(-1) == r["sentence"] + 1)
        direction = bool(
            loc.argmax(-1) == r["sentence"] + 1 and perm.argmax(-1) == r["allow"]
        )
        mode += direction
        bank = model.publish(x, g)
        z = model.extract(
            bank,
            torch.eye(5, device=device)[r["day"]].view(1, 1, 5),
            torch.eye(3, device=device)[r["field"]].view(1, 1, 3),
            r["body"],
            r["offsets"],
        )
        a = r["body"].index(r["value"])
        wanted = (a, a + len(r["value"])) if r["allow"] else None
        hit = (tuple(z["span"]) if z else None) == wanted
        correct += hit
        pair = quartets.setdefault(r["episode"], [True, True])
        pair[0] &= direction
        pair[1] &= hit
        metric = by_phrase.setdefault(r["modifier"], [0, 0])
        metric[0] += direction
        metric[1] += 1
    return {
        "editions": versions,
        "located": seen,
        "mode": mode,
        "exact_span": correct,
        "quartets": len(quartets),
        "all_modes": sum(v[0] for v in quartets.values()),
        "all_spans": sum(v[1] for v in quartets.values()),
        "controls": negative,
        "adapter_off": off,
        "by_modifier": by_phrase,
    }


def compare(run, folder, device):
    out = {}
    for arm, p in (
        ("direct", run / "direct/reader.pt"),
        ("factored", run / "factored/reader.pt"),
        ("expanded", folder / "factored/reader.pt"),
    ):
        model = SpanPolicy.from_bundle(load(p)).eval().to(device)
        vals = {}
        for name, bank in (
            ("familiar", run / "familiar.pt"),
            ("verbs", run / "verbs.pt"),
            ("modifiers", run / "modifiers.pt"),
            ("both", run / "both.pt"),
            ("replay", run / "replay.pt"),
            ("confirmation", folder / "confirmation.pt"),
        ):
            vals[name] = measure(model, load(bank)["rows"], device)
        out[arm] = {"reader": file_hash(p), "results": vals}
    write_json(ROOT / "results/operator-transfer.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    folder = a.run / "transfer"
    folder.mkdir(exist_ok=True)
    with (folder / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        encode(a.run, folder, a.device)
        train(folder, "factored", a.device)
        compare(a.run, folder, a.device)
