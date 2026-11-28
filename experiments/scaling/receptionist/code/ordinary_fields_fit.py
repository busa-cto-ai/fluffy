"""Fit the plain-schedule gate and independent extractive field queries."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .default_rule_fit import HASHES, REHEARSAL
from .default_rules import DESIGN as DEFAULTS
from .evidence import SpanPolicy, collate
from .governing_fit import assess
from .inheritance_general import EARLIER
from .listener_review import read
from .ordinary_fields import OrdinaryFields
from .ordinary_fields_data import CONFIG
from .refine_voice import atomic_save
from .weekday_states import load


def fit(run, device):
    folder = run / "combined"
    folder.mkdir(exist_ok=True)
    cfg = read(CONFIG)
    pc = run / "factored/reader.pt"
    checkpoint = load(pc)
    supplementary = load(run / "ordinary-fit.pt")
    prior = load(EARLIER / "fit.pt")
    if (
        supplementary["provenance"]["config"] != file_hash(CONFIG)
        or prior["provenance"]["design"] != file_hash(DEFAULTS)
        or file_hash(REHEARSAL / "fit.pt") != HASHES["fit"]
    ):
        raise ValueError("Unmatched training banks")
    positive = supplementary["rows"]
    negative = []
    for r in prior["rows"]:
        good = r["layout"] == "default" and r["family"] not in (
            "exception",
            "partial-exception",
            "archive-only",
        )
        (positive if good else negative).append(r)
    negative.extend(load(run / "fit.pt")["rows"])
    negative.extend(load(REHEARSAL / "fit.pt")["rows"])
    n = len(positive)
    m = len(negative)
    rows = positive + negative
    x = pad_sequence([r["x"] for r in rows], batch_first=True).to(device)
    g = pad_sequence([r["g"] for r in rows], batch_first=True, padding_value=-1).to(
        device
    )
    labels = torch.stack([r["labels"][:3, 1:] for r in positive]).to(device)
    if not all(
        torch.equal(r["labels"], r["labels"][:3].repeat(5, 1)) for r in positive
    ):
        raise ValueError("A weekday-dependent book entered ordinary supervision")
    torch.manual_seed(cfg["seed"])
    head = OrdinaryFields(checkpoint["inputs"]).to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=0.0005, weight_decay=0.005)
    prov = {
        "config": file_hash(CONFIG),
        "parent": file_hash(pc),
        "train": file_hash(run / "ordinary-fit.pt"),
        "earlier": file_hash(EARLIER / "fit.pt"),
        "quartets": file_hash(run / "fit.pt"),
        "rehearsal": HASHES["fit"],
        "module": file_hash(ROOT / "code/ordinary_fields.py"),
        "trainer": file_hash(Path(__file__)),
    }
    ck = folder / "last.pt"
    start = restore_checkpoint(ck, head, optim, prov) if ck.exists() else 0
    for step in range(start + 1, cfg["steps"] + 1):
        rng = torch.Generator().manual_seed(cfg["seed"] + step)
        # Balance short ordinary layouts, multi-sentence books, and passages delegated to the older reader.
        rich_count = cfg["fit_schedules"] * 8
        pos = torch.cat(
            (
                torch.randint(rich_count, (10,), generator=rng),
                rich_count + torch.randint(n - rich_count, (6,), generator=rng),
            )
        )
        ix = torch.cat((pos, n + torch.randint(m, (12,), generator=rng))).to(device)
        gate, first, end = head(x[ix].float(), g[ix])
        y = labels[pos.to(device)]
        loss = F.binary_cross_entropy_with_logits(
            gate, (ix < n).float()
        ) + F.cross_entropy(first[:16].flatten(0, 1), (y[:, :, 0] + 1).flatten())
        supported = y[:, :, 0] >= 0
        loss = loss + F.cross_entropy(end[:16][supported], y[:, :, 1][supported])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        optim.param_groups[0]["lr"] = 0.00004 + 0.00046 * (1 - step / cfg["steps"])
        optim.step()
        if step % 500 == 0:
            save_checkpoint(ck, head, optim, step, prov)
    checkpoint["ordinary_fields"] = True
    checkpoint["weights"].update(
        {"ordinary." + k: v for k, v in head.cpu().state_dict().items()}
    )
    atomic_save(checkpoint, folder / "reader.pt")


@torch.inference_mode()
def assess_fields(reader, rows, device):
    counts = {}
    episodes = {}
    gate = 0
    for r in rows:
        x, g, y, d, f = collate([r], device)
        bank = reader.publish(x, g)
        if hasattr(reader, "ordinary"):
            gate += int(bank[4].item())
        exact = []
        for i in range(3):
            z = reader.extract(bank, d[:, :1], f[:, i : i + 1], r["body"], r["offsets"])
            _, a, b = y[0, i].tolist()
            expected = None if a < 0 else (r["offsets"][a][0], r["offsets"][b][1])
            exact.append((tuple(z["span"]) if z else None) == expected)
        grp = counts.setdefault(r["edit"], [0, 0, 0, 0, 0])
        grp[0] += 1
        for i, b in enumerate(exact):
            grp[i + 1] += b
        grp[-1] += all(exact)
        ep = episodes.setdefault(
            r["episode"], {"full": True, "hours": True, "all_edits": True}
        )
        ep["all_edits"] &= all(exact)
        if r["edit"] == "complete":
            ep["full"] &= all(exact)
            ep["hours"] &= all(exact[:2])
    return {
        "rows": len(rows),
        "ordinary_gate": gate if hasattr(reader, "ordinary") else None,
        "by_edit": counts,
        "episodes": len(episodes),
        **{
            k: sum(t[k] for t in episodes.values())
            for k in ("full", "hours", "all_edits")
        },
    }


def evaluate(run, device):
    original = load(run / "ordinary-confirmation.pt")["rows"]
    if file_hash(REHEARSAL / "confirmation.pt") != HASHES["confirmation"]:
        raise ValueError("Changed retention set")
    earlier = load(REHEARSAL / "confirmation.pt")["rows"]
    out = {}
    for name in ("factored", "combined"):
        path = run / name / "reader.pt"
        reader = SpanPolicy.from_bundle(load(path)).eval().to(device)
        out[name] = {
            "reader": file_hash(path),
            "confirmation": assess_fields(reader, original, device),
            "retention": assess(reader, earlier, device)["all"],
        }
        if name == "combined":
            out[name]["trainable"] = sum(
                p.numel() for p in reader.ordinary.parameters()
            )
    write_json(ROOT / "results/operator-ordinary.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "ordinary-fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(a.run, a.device)
        evaluate(a.run, a.device)
