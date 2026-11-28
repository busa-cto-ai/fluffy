"""Compare passage admission alone with direct supervision of the current value."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT
from .default_rule_fit import HASHES, REHEARSAL
from .evidence import SpanPolicy, label_bank
from .field_authority import DESIGN
from .inheritance_general import EARLIER
from .instruction_scope import PREVIOUS
from .listener_review import read
from .refine_voice import atomic_save
from .weekday_states import load


def batches(run, device):
    paths = {
        "authority": run / "authority-fit.pt",
        "ordinary": PREVIOUS / "ordinary-fit.pt",
        "weekday": EARLIER / "fit.pt",
        "scope": run / "fit.pt",
        "quartets": PREVIOUS / "transfer/fit.pt",
        "earlier": REHEARSAL / "fit.pt",
    }
    if file_hash(paths["earlier"]) != HASHES["fit"]:
        raise ValueError("Earlier training split changed")
    x, groups, labels, families = [], [], [], []
    for name, path in paths.items():
        for row in load(path)["rows"]:
            mode = name
            if name == "weekday":
                mode = (
                    "plain"
                    if row["layout"] == "default"
                    and row["family"]
                    not in ("exception", "partial-exception", "archive-only")
                    else "conditional"
                )
            if mode == "authority":
                label = label_bank(
                    row["body"],
                    dict(enumerate(row["spans"])),
                    row["x"],
                    row["g"],
                    row["offsets"],
                )["labels"]
            elif mode in ("ordinary", "plain"):
                label = row["labels"][:3]
                if not torch.equal(label.repeat(5, 1), row["labels"]):
                    raise ValueError("Weekday-dependent book in ordinary head")
            else:
                label = torch.full((3, 3), -1)
            families.append(mode)
            labels.append(label[:, 1:])
            x.append(row["x"])
            groups.append(row["g"])
    bank = (
        pad_sequence(x, batch_first=True).to(device),
        pad_sequence(groups, batch_first=True, padding_value=-1).to(device),
        torch.stack(labels).to(device),
    )
    samples = {
        k: torch.tensor([i for i, f in enumerate(families) if f == k])
        for k in sorted(set(families))
    }
    return bank, samples, {k: file_hash(p) for k, p in paths.items()}


def train(run, device):
    cfg = read(DESIGN)
    (x, g, labels), pool, hashes = batches(run, device)
    parent = run / "context/reader.pt"
    # First 12 are earlier plain schedules, then 10 field-status books, then 12 delegated books.
    composition = (
        ("ordinary", 6),
        ("plain", 6),
        ("authority", 10),
        ("earlier", 4),
        ("conditional", 2),
        ("scope", 4),
        ("quartets", 2),
    )
    for arm in ("admission", "copy"):
        export = load(parent)
        head = SpanPolicy.from_bundle(export).ordinary.to(device).requires_grad_(True)
        opt = torch.optim.AdamW(head.parameters(), lr=0.00035, weight_decay=0.005)
        prov = {
            "parent": file_hash(parent),
            "data": hashes,
            "design": file_hash(DESIGN),
            "arm": arm,
            "trainer": file_hash(Path(__file__)),
            "module": file_hash(ROOT / "code/ordinary_fields.py"),
        }
        folder = run / arm
        folder.mkdir(exist_ok=True)
        ck = folder / "last.pt"
        start = restore_checkpoint(ck, head, opt, prov) if ck.exists() else 0
        for step in range(start + 1, cfg["steps"] + 1):
            rng = torch.Generator().manual_seed(cfg["seed"] + step)
            ix = torch.cat(
                [
                    pool[k][torch.randint(len(pool[k]), (count,), generator=rng)]
                    for k, count in composition
                ]
            ).to(device)
            gate, first, last = head(x[ix].float(), g[ix])
            active = torch.arange(len(ix), device=device) < 22
            loss = F.binary_cross_entropy_with_logits(gate, active.float())
            # Average the old and additional span losses separately. The old supervision keeps the same weight in both fits.
            chosen = [slice(0, 12)]
            if arm == "copy":
                chosen.append(slice(12, 22))
            for batch in chosen:
                y = labels[ix[batch]]
                loss = loss + F.cross_entropy(
                    first[batch].flatten(0, 1), (1 + y[:, :, 0]).flatten()
                )
                live = y[:, :, 0] >= 0
                if live.any():
                    loss = loss + F.cross_entropy(last[batch][live], y[:, :, 1][live])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1, error_if_nonfinite=True
            )
            opt.param_groups[0]["lr"] = 0.00003 + 0.00032 * (1 - step / cfg["steps"])
            opt.step()
            if step % 500 == 0:
                save_checkpoint(ck, head, opt, step, prov)
        export["weights"].update(
            {"ordinary." + k: v for k, v in head.cpu().state_dict().items()}
        )
        dest = folder / "reader.pt"
        if dest.exists():
            old = load(dest)["weights"]
            if any(not torch.equal(v, old[k]) for k, v in export["weights"].items()):
                raise ValueError("Existing span export differs")
        else:
            atomic_save(export, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "authority-span.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(a.run, a.device)
