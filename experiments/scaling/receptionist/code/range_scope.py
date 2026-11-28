"""Extend the same trained clock pointer with paired in-scope and out-of-scope facts."""

import argparse
import fcntl
import hashlib
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import DAYS, ROOT, write_json
from .evidence import SpanPolicy, TextWorker
from .range_data import spelling
from .range_fit import STEPS
from .range_reader import CLOCK, features
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

RESERVE = ROOT.parents[2] / "datasets/receptionist-v1/service-notices-availability.json"


def support_examples(split, i):
    rng = random.Random(f"availability/{split}/{i}")
    names = rng.sample(list(DAYS), 3)
    source = rng.choice(["desk", "counter", "building", "branch"])

    def bounds():
        a = rng.randrange(96) * 15
        return [
            spelling(a, rng.randrange(5)),
            spelling((a + rng.randrange(2, 50) * 15) % 1440, rng.randrange(5)),
        ]

    a, b = bounds()
    e, f = bounds()
    day = DAYS.index(names[0])
    other = DAYS.index(names[1])
    # These indices refer to printed clock occurrences. Each paired edition reuses the same values.
    name = names[0]
    daily = f"{name}: {a} to {b}"
    interval = f"{a} until {b}"
    kind = i % 7
    if kind == 0:
        left = f"On {name} the {source} welcomes visitors from {interval}."
        right = f"On {name} the {source} is unavailable from {interval} for repairs."
        cases = [(left, [0, 1]), (right, [None, None])]
    elif kind == 1:
        left = f"Public visiting times on {name} are {interval}."
        right = f"Courier collections on {name} run from {interval}. Public access hours are unconfirmed."
        cases = [(left, [0, 1]), (right, [None, None])]
    elif kind == 2:
        left = f"{daily}. This schedule is in effect."
        right = f"{daily}. These advertised hours have been cancelled; a new schedule will follow."
        cases = [(left, [0, 1]), (right, [None, None])]
    elif kind == 3:
        prefix = f"Every weekday the {source} normally operates from {a} to {b}. "
        cases = [
            (prefix + f"On {name} instead the hours are {e} through {f}.", [2, 3]),
            (prefix + f"The {source} is closed all day on {name}.", [None, None]),
        ]
    elif kind == 4:
        # A dated row may contain other numbers or omit both times.
        label = f"{name} {rng.randrange(1, 28)} {rng.choice(['April', 'June', 'August', 'November'])}"
        cases = [
            (f"{label} – {a} to {b}", [0, 1]),
            (f"{label} – closed (maintenance)", [None, None]),
        ]
    elif kind == 5:
        cases = [
            (
                f"Following maintenance, the {source} reopens to the public at {a} on {name}.",
                [0, None],
            ),
            (f"The {source} will shut to visitors at {a} on {name}.", [None, 0]),
        ]
    else:
        cases = [
            (
                f"{daily} (public hours). Outside deliveries take place from {e} to {f}.",
                [0, 1],
            ),
            (
                f"{name}: {a} to {b} (deliveries). Public hours run from {e} to {f}.",
                [2, 3],
            ),
        ]
    # The unaffected row can precede or follow the edit. Its clock may duplicate a nearby value.
    sibling = f"{names[1]}: {e}–{f}"
    first = rng.choice([True, False])
    for text, idx in cases:
        order = [sibling, text] if first else [text, sibling]
        body = "\n".join(order)
        allspans = [
            {"span": list(m.span()), "value": m.group()} for m in CLOCK.finditer(body)
        ]
        n = len(allspans) - 2
        gold = [None] * 10
        for field, j in enumerate(idx):
            if j is not None:
                gold[2 * day + field] = allspans[j + 2 * first]
        for field in range(2):
            gold[2 * other + field] = allspans[field + (0 if first else n)]
        # Weekday defaults cover the remaining days when no specific exception applies.
        if kind == 3:
            for d in set(range(5)) - {day, other}:
                gold[2 * d : 2 * d + 2] = allspans[2 * first : 2 * first + 2]
        yield body, gold


def prepare(run, device):
    dest = run / "availability.pt"
    prov = {
        "code": file_hash(Path(__file__)),
        "range_bank": file_hash(run / "training.pt"),
    }
    if dest.exists():
        if load(dest)["conditions"] != prov:
            raise ValueError("Availability bank changed")
        return
    w = TextWorker("modern", device, directory=BASE / "modernbert")
    vs, ys, ns, hashes = [], [], [], []
    for i in range(640):
        for body, gold in support_examples("train", i):
            x, _, off = w.encode(body, "Library visitor schedule")
            v, spans = features(body, off, x.float())
            vs.append(v.half())
            ns.append(len(v))
            ys.append([spans.index(s) + 1 if s else 0 for s in gold])
            hashes.append(hashlib.sha256(body.encode()).hexdigest())
    atomic_save(
        {
            "x": pad_sequence(vs, batch_first=True),
            "y": torch.tensor(ys),
            "n": torch.tensor(ns),
            "bodies": hashes,
            "conditions": prov,
        },
        dest,
    )


def fit(run, device):
    path = run / "ranges/reader.pt"
    bundle = load(path)
    model = SpanPolicy.from_bundle(bundle)
    head = model.ranges.to(device)
    head.gate.requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in head.parameters() if p.requires_grad], lr=0.0002, weight_decay=0.01
    )
    base = load(run / "training.pt")
    add = load(run / "availability.pt")
    n = int(base["route"].sum())
    width = max(base["x"].size(1), add["x"].size(1))
    x = torch.cat(
        [F.pad(v, (0, 0, 0, width - v.size(1))) for v in (base["x"][:n], add["x"])]
    ).to(device)
    y = torch.cat((base["y"][:n], add["y"])).to(device)
    length = torch.cat((base["n"][:n], add["n"])).to(device)
    ck = run / "availability-last.pt"
    cfg = {
        "seed": 37,
        "steps": STEPS,
        "starting": file_hash(path),
        "base": file_hash(run / "training.pt"),
        "additional": file_hash(run / "availability.pt"),
        "reserved": file_hash(RESERVE),
        "code": file_hash(Path(__file__)),
    }
    step0 = restore_checkpoint(ck, head, opt, cfg) if ck.exists() else 0
    pos = torch.arange(width, device=device)[None]
    torch.set_float32_matmul_precision("high")
    for step in range(step0 + 1, STEPS + 1):
        rng = torch.Generator().manual_seed(579000 + step)
        ids = torch.cat(
            (
                torch.randint(n, (16,), generator=rng),
                n + torch.randint(len(x) - n, (16,), generator=rng),
            )
        ).to(device)
        pred = head(x[ids].float()).masked_fill(
            (pos >= length[ids, None])[..., None], -1e4
        )
        loss = F.cross_entropy(F.pad(pred, (0, 0, 1, 0)), y[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.00002 + 0.00018 * (1 - step / STEPS)
        opt.step()
        if step % 500 == 0:
            save_checkpoint(ck, head, opt, step, cfg)
    final = run / "availability/reader.pt"
    final.parent.mkdir(exist_ok=True)
    result = bundle | {"weights": head.cpu().state_dict()}
    if not final.exists():
        atomic_save(result, final)
    saved = load(final)
    if any(
        not torch.equal(v, saved["weights"][k]) for k, v in result["weights"].items()
    ):
        raise ValueError("Export changed")
    write_json(
        ROOT / "results/clock-range-availability-fit.json",
        {
            "conditions": cfg,
            "reader": file_hash(final),
            "completed": load(ck)["step"],
            "paired_books": 640,
            "trainable": sum(p.numel() for p in head.parameters() if p.requires_grad),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "availability-fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(a.run, a.device)
        fit(a.run, a.device)
