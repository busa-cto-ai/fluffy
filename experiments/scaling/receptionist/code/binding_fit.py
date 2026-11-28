"""Train separate sentence-level field and status decisions with frozen token pointers."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .binding_reader import BindingHead
from .corpus import ROOT
from .evidence import SpanPolicy, label_bank
from .field_binding_data import CONFIG, EDITS, PRIOR
from .refine_voice import atomic_save
from .scope_reader import sentence_means
from .weekday_states import load


def features(run, device):
    rows = load(run / "authority-fit.pt")["rows"]
    positive, fields, roles = [], [], []
    for i in range(0, len(rows), 4):
        book = rows[i : i + 4]
        if (
            tuple(r["edit"] for r in book) != EDITS
            or len({r["episode"] for r in book}) != 1
        ):
            raise ValueError("Unpaired training book")
        # Recover the values even in withdrawn editions from the all-current labels.
        values = [s["value"] for s in book[0]["spans"]]
        for row in book:
            body, x, g, off = (row[k] for k in ("body", "x", "g", "offsets"))
            targets = {}
            for j, v in enumerate(values):
                if body.count(v) != 1:
                    raise ValueError("Value moved outside the edition")
                a = body.index(v)
                targets[j] = {"value": v, "span": [a, a + len(v)]}
            label = label_bank(body, targets, x, g, off)["labels"][:, 0]
            means, valid = sentence_means(x.float()[None], g[None])
            if sorted(label.tolist()) != [0, 1, 2] or valid.sum().item() != 3:
                raise ValueError("Expected three distinct field sentences")
            positive.append(means[0, label])
            fields.extend(range(3))
            roles.extend(1 if s else 2 for s in row["spans"])
    negative = load(PRIOR / "features.pt")
    background = negative["raw"][negative["valid"]]
    return (
        torch.cat(positive).to(device),
        background.to(device),
        torch.tensor(fields, device=device),
        torch.tensor(roles, device=device),
    )


def fit(run, device):
    parent = run / "copy/reader.pt"
    bundle = load(parent)
    torch.manual_seed(63837)
    head = BindingHead(bundle["inputs"]).to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.005)
    prov = {
        k: file_hash(p)
        for k, p in {
            "source": parent,
            "config": CONFIG,
            "training": run / "authority-fit.pt",
            "background": PRIOR / "features.pt",
            "head": ROOT / "code/binding_reader.py",
            "trainer": Path(__file__),
        }.items()
    }
    folder = run / "factored"
    folder.mkdir(exist_ok=True)
    ck = folder / "last.pt"
    start = restore_checkpoint(ck, head, optim, prov) if ck.exists() else 0
    pos, neg, fields, status = features(run, device)
    for step in range(start + 1, 6001):
        rng = torch.Generator().manual_seed(63837 + step)
        ix = torch.randint(len(pos), (96,), generator=rng).to(device)
        bg = torch.randint(len(neg), (48,), generator=rng).to(device)
        inp = torch.cat((pos[ix], neg[bg]))
        labels = torch.cat((status[ix], torch.zeros_like(bg)))
        loss = F.cross_entropy(head.status(inp), labels) + F.cross_entropy(
            head.field(pos[ix]), fields[ix]
        )
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        optim.param_groups[0]["lr"] = 0.0001 + 0.0009 * (1 - step / 6000)
        optim.step()
        if step % 500 == 0:
            save_checkpoint(ck, head, optim, step, prov)
    bundle["sentence_field_binding"] = True
    bundle["weights"].update(
        {"binding." + k: v for k, v in head.cpu().state_dict().items()}
    )
    SpanPolicy.from_bundle(bundle)
    dest = folder / "reader.pt"
    if dest.exists():
        old = load(dest)["weights"]
        if old.keys() != bundle["weights"].keys() or any(
            not torch.equal(v, old[k]) for k, v in bundle["weights"].items()
        ):
            raise ValueError("Existing export differs")
    else:
        atomic_save(bundle, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "binding-fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(a.run, a.device)
