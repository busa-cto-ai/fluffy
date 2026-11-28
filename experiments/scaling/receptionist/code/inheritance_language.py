"""Vary the language of the instruction while matching the original training facts."""

import argparse
import fcntl
import random
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, write_json
from .default_rule_fit import HASHES, REHEARSAL
from .evidence import SpanPolicy, TextWorker, collate, label_bank
from .governing_fit import assess
from .inheritance_data import DESIGN, LANGUAGE, pair
from .inheritance_diagnosis import audit
from .inheritance_fit import train
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

FORMS = ROOT / "data/inheritance-language.json"


def wording(forms, index):
    rng = random.Random(f"inheritance-language/{index}")
    setting = rng.choice(forms["settings"])
    source = rng.choice(forms["sources"])
    return [
        setting + ", " + s.format(source=source) for s in rng.choice(forms["policies"])
    ]


def prepare(run, folder, device):
    cfg = read(DESIGN)
    forms = read(FORMS)
    lang = read(LANGUAGE)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    for part in ("fit", "confirmation"):
        path = folder / (part + ".pt")
        prov = {
            "design": file_hash(DESIGN),
            "wordings": file_hash(FORMS),
            "training_facts": file_hash(run / "fit.pt"),
            "dataset": file_hash(ROOT / "code/inheritance_data.py"),
            "source": file_hash(Path(__file__)),
            "encoder": file_hash(BASE / "modernbert/model.safetensors"),
            "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
        }
        if path.exists():
            if load(path)["provenance"] != prov:
                raise ValueError("Changed matched wording banks")
            continue
        rows = []
        n = cfg["train_schedules"] if part == "fit" else forms["confirmation_schedules"]
        for i in range(n):
            idx = i if part == "fit" else forms["confirmation_start"] + i
            split = "fit" if part == "fit" else "development"
            alt = cfg
            if part == "confirmation":
                alt = {**cfg, split: forms["confirmation"]}
            elif i % 4 != 3:
                alt = {**cfg, split: [wording(forms, i)] * len(cfg[split])}
            for layout in ("inline", "paragraph"):
                for body, gold, info in pair(split, idx, layout, alt, lang):
                    x, g, offsets = worker.encode(
                        body, title=info["site"].capitalize() + " visitor schedule"
                    )
                    rows.append({**label_bank(body, gold, x, g, offsets), **info})
        if part == "fit":
            orig = load(run / "fit.pt")["rows"]
            for a, b in zip(orig, rows, strict=True):
                if not all(
                    torch.equal(a[k], b[k]) for k in ("anchors", "pointers", "flips")
                ) or not torch.equal(a["labels"][:, 0], b["labels"][:, 0]):
                    raise ValueError(
                        "Different rule memberships in wording-matched study"
                    )
                a_sent = a["body"].rstrip(".").split(". ")
                b_sent = b["body"].rstrip(".").split(". ")
                a_sent.pop(a["policy_sentence"] - 1)
                b_sent.pop(b["policy_sentence"] - 1)
                if a_sent != b_sent:
                    raise ValueError("Wording change altered facts")
        atomic_save({"rows": rows, "provenance": prov}, path)


@torch.inference_mode()
def compare(run, folder, device):
    if file_hash(REHEARSAL / "confirmation.pt") != HASHES["confirmation"]:
        raise ValueError("Changed retention data")
    record = {}
    for arm, path in (
        ("parent", BASE / "reader.pt"),
        ("original", run / "reader.pt"),
        ("wording", folder / "reader.pt"),
    ):
        model = SpanPolicy.from_bundle(load(path)).eval().to(device)
        score = {"reader": file_hash(path)}
        for name, p in (
            ("development", run / "development.pt"),
            ("confirmation", folder / "confirmation.pt"),
            ("retention", REHEARSAL / "confirmation.pt"),
        ):
            rows = load(p)["rows"]
            score[name] = assess(model, rows, device)["all"]
            if name == "retention":
                continue
            mode = hits = target = 0
            episode = {}
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                outcomes = []
                for r in (a, b):
                    x, g, y, days, fields = collate([r], device)
                    bank = model.publish(x, g)
                    if arm != "parent":
                        h, v, *_ = model.context(x, g)
                        directive, perm, *_ = model.policy(h, v)
                        mode += int(
                            directive.argmax(-1) > 0 and perm.argmax(-1) == r["permit"]
                        )
                    status = []
                    for i in r["flips"].nonzero().flatten().tolist():
                        z = model.extract(
                            bank,
                            days[:, i : i + 1],
                            fields[:, i : i + 1],
                            r["body"],
                            r["offsets"],
                        )
                        _, l, u = y[0, i].tolist()
                        expected = (
                            None if l < 0 else [r["offsets"][l][0], r["offsets"][u][1]]
                        )
                        status.append((list(z["span"]) if z else None) == expected)
                    outcomes.append(status)
                if outcomes[0]:
                    good = [u and v for u, v in zip(*outcomes, strict=True)]
                    target += len(good)
                    hits += sum(good)
                    episode[a["episode"]] = episode.get(a["episode"], True) and all(
                        good
                    )
            score[name].update(
                pairs=target,
                both=hits,
                physical_schedules=len(episode),
                all_changes_both_layouts=sum(episode.values()),
            )
            if arm != "parent":
                score[name]["mode_correct"] = mode
        record[arm] = score
    write_json(ROOT / "results/inheritance-language.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    folder = a.run / "wording"
    folder.mkdir(exist_ok=True)
    with (folder / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(a.run, folder, a.device)
        train(folder, a.device)
        compare(a.run, folder, a.device)
        audit(a.run, a.device, folder)
