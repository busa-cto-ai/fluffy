"""Place the same sentences in separate or mixed READ passages before training a routing gate."""

import argparse
import fcntl
import hashlib
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .authority_attention_data import notices
from .clock_roles_data import inventory_for
from .clock_roles_pooling import boundaries
from .corpus import ROOT, SERVICES, write_json
from .decision_factors_fit import SEEDS, lookup
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

SOURCE = Path("runs/receptionist-decision-factors-01")
ARMS = ("grouped", "mixed")
BOOKS = 384
UPDATES = 10000
EXPLICIT = {
    "The decision to revoke this notice was reversed",
    "The decision to revoke this notice was upheld",
    "The desk declined to renew this notice",
    "Cancellation of this listing was denied",
    "Cancellation of this listing was granted",
}


def passages(split, index, arm, edition=None):
    book = (1600000 if split == "train" else 1700000) + 2 * index
    rows = [
        list(notices(split, book, c))[index % 4 if edition is None else edition]
        for c in ("plain", "composed")
    ]
    order = rows[0]["order"]
    if order != rows[1]["order"] or rows[0]["current"] != rows[1]["current"]:
        raise ValueError("Unmatched source handbooks")
    lines = [r["body"].removesuffix(".").split(". ") for r in rows]
    words = [
        r["body"][slice(*reg["notice"])] for r in rows for reg in boundaries(r["body"])
    ]
    plain = {
        s
        for pair in inventory_for("broad" if split == "train" else "fresh")[0]
        for s in pair
    }
    if not set(words[:3]) <= plain or not set(words[3:]) <= lookup(split).keys():
        raise ValueError("Unknown routing label")
    # Complementary layouts give each book exactly the same six sentences.
    focus = order.index(rows[0]["target"])
    for half in range(2):
        origin = [half ^ int(arm == "mixed" and j == focus) for j in range(3)]
        body = ". ".join(lines[src][j] for j, src in enumerate(origin)) + "."
        keys = [3 * src + j for j, src in enumerate(origin)]
        gold = []
        for span in rows[0]["gold"]:
            if span is None:
                gold.append(None)
                continue
            v = span["value"]
            if body.count(v) != 1:
                raise ValueError("Ambiguous value")
            a = body.index(v)
            gold.append({"span": [a, a + len(v)], "value": v})
        yield {
            "body": body,
            "keys": keys,
            "route": [k >= 3 or words[k] in EXPLICIT for k in keys],
            "status": rows[0]["current"],
            "order": order,
            "target": rows[0]["target"],
            "gold": gold,
            "book": book,
            "half": half,
            "title": SERVICES[(index // 3) % 3].capitalize() + " visitor schedule",
        }


def prepare(run, device):
    dest = run / "banks.pt"
    sources = {
        k: file_hash(p)
        for k, p in {
            "code": Path(__file__),
            "generator": ROOT / "code/authority_attention_data.py",
            "clock_generator": ROOT / "code/clock_roles_data.py",
            "encoder": BASE / "modernbert/model.safetensors",
            "tokenizer": BASE / "modernbert/tokenizer.json",
            **{
                n: ROOT / ("data/" + n + ".json")
                for n in (
                    "clock-roles",
                    "authority-attention",
                    "field-binding",
                    "authority-placement",
                )
            },
        }.items()
    }
    if dest.exists():
        if load(dest)["sources"] != sources:
            raise ValueError("Cached training inputs changed")
        return
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    result = {"sources": sources}
    for arm in ARMS:
        bank = torch.empty((BOOKS, 6, worker.width))
        labels = torch.empty((BOOKS, 6))
        hashes = []
        cues = Counter()
        for i in range(BOOKS):
            for r in passages("train", i, arm):
                x, g, _ = worker.encode(r["body"], r["title"])
                if g.unique().tolist() != [0, 1, 2]:
                    raise ValueError("Wrong sentence boundaries")
                bank[i, r["keys"]] = torch.stack(
                    [x[g == j].float().mean(0) for j in range(3)]
                )
                labels[i, r["keys"]] = torch.tensor(r["route"]).float()
                hashes.append(hashlib.sha256(r["body"].encode()).hexdigest())
                for k, role in zip(r["keys"], r["route"], strict=True):
                    cues["explicit_in_plain" if k < 3 and role else "other"] += 1
        if "labels" in result and not torch.equal(result["labels"], labels):
            raise ValueError("Unequal labels across layouts")
        result.update(
            {arm: bank, arm + "_bodies": hashes, "labels": labels, "cues": dict(cues)}
        )
    atomic_save(result, dest)


def fit(run, arm, seed, device):
    path = SOURCE / f"factors-{seed}/reader.pt"
    parent = load(path)
    init = file_hash(path)
    if (
        init
        != read(ROOT / f"results/decision-factors-fit-factors-{seed}.json")["reader"]
    ):
        raise ValueError("Unexpected parent reader")
    model = SpanPolicy.from_bundle(parent).eval()
    gate = model.binding.decision.gate.to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.0003, weight_decay=0.005)
    bank = load(run / "banks.pt")
    x, y = bank[arm].to(device), bank["labels"].to(device)
    prov = {
        "parent": init,
        "data": file_hash(run / "banks.pt"),
        "code": file_hash(Path(__file__)),
        "seed": seed,
        "arm": arm,
        "updates": UPDATES,
    }
    folder = run / f"{arm}-{seed}"
    folder.mkdir(exist_ok=True)
    ck = folder / "last.pt"
    step0 = restore_checkpoint(ck, gate, opt, prov) if ck.exists() else 0
    for step in range(step0 + 1, UPDATES + 1):
        rng = torch.Generator().manual_seed(seed * 100000 + step)
        ids = torch.randint(len(x), (24,), generator=rng).to(device)
        loss = F.binary_cross_entropy_with_logits(gate(x[ids]).squeeze(-1), y[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.00003 + 0.00027 * (1 - step / UPDATES)
        opt.step()
        if step % 500 == 0:
            save_checkpoint(ck, gate, opt, step, prov)
    with torch.no_grad():
        correct = int(((gate(x).squeeze(-1) >= 0) == y.bool()).sum())
    weights = parent["weights"] | {
        "binding.decision.gate." + k: v for k, v in gate.cpu().state_dict().items()
    }
    dest = folder / "reader.pt"
    if not dest.exists():
        atomic_save(parent | {"weights": weights}, dest)
    exported = SpanPolicy.from_bundle(load(dest)).state_dict()
    if exported.keys() != weights.keys() or any(
        not torch.equal(v, exported[k]) for k, v in weights.items()
    ):
        raise ValueError("Reader export mismatch")
    write_json(
        ROOT / f"results/mixed-notices-fit-{arm}-{seed}.json",
        {
            "provenance": prov,
            "reader": file_hash(dest),
            "completed": load(ck)["step"],
            "trainable": sum(p.numel() for p in gate.parameters()),
            "train_correct": correct,
            "train_sentences": y.numel(),
            "corrected_rehearsal_labels": bank["cues"]["explicit_in_plain"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("prepare", *ARMS))
    p.add_argument("--seed", type=int, choices=SEEDS, default=37)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (
        a.run / (a.arm + ("-" + str(a.seed) if a.arm != "prepare" else "") + ".lock")
    ).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.arm == "prepare":
            prepare(a.run, a.device)
        else:
            fit(a.run, a.arm, a.seed, a.device)
