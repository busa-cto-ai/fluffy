"""Fit current-field availability and recognition of excluded policy clauses."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT
from .default_rule_fit import HASHES, REHEARSAL
from .evidence import SpanPolicy
from .field_authority import DESIGN
from .instruction_scope import DESIGN as SCOPE
from .instruction_scope import PREVIOUS
from .listener_review import read
from .refine_voice import atomic_save
from .scope_reader import sentence_means
from .weekday_states import load


def prepare(run):
    markers = {
        b + ": " for pairs in read(SCOPE)["fit_markers"].values() for _, b in pairs
    }
    paths = {
        "rehearsal": REHEARSAL / "fit.pt",
        "ordinary": PREVIOUS / "ordinary-fit.pt",
        "scope": run / "fit.pt",
        "unqualified": PREVIOUS / "transfer/fit.pt",
        "authority": run / "authority-fit.pt",
        "prose": Path("runs/receptionist-inheritance-01/wording/fit.pt"),
    }
    if file_hash(paths["rehearsal"]) != HASHES["fit"]:
        raise ValueError("Different rehearsal books")
    raw, available, excluded, families = [], [], [], []
    for group, p in paths.items():
        for r in load(p)["rows"]:
            x, g = r["x"][None].float(), r["g"][None]
            means, mask = sentence_means(x, g)
            if not mask.all():
                raise ValueError("Missing sentence")
            raw.append(means[0])
            if group == "authority":
                fields = r["available"]
            elif "labels" in r:
                fields = (r["labels"].view(5, 3, 3)[:, :, 0] >= 0).any(0)
            else:
                # These books contain complete ordinary values for other weekdays.
                fields = torch.ones(3, dtype=torch.bool)
            available.append(fields)
            y = torch.zeros(mask.size(1), dtype=torch.bool)
            if group == "scope":
                segments = r["body"].removesuffix(".").split(". ")
                if len(segments) != len(y):
                    raise ValueError("Policy labels disagree with sentence boundaries")
                y = torch.tensor([s.startswith(tuple(markers)) for s in segments])
                if y.sum() != (2 if r["sentence"] < 0 else 1):
                    raise ValueError("Wrong number of excluded clauses")
            excluded.append(y)
            # Balance archive-only and mixed-status handbooks against routine cases.
            families.append(
                group
                + (
                    "-complete"
                    if fields.all()
                    else "-partial"
                    if fields.any()
                    else "-empty"
                )
            )
    return (
        pad_sequence(raw, batch_first=True),
        torch.stack(available),
        pad_sequence(excluded, batch_first=True),
        pad_sequence(
            [torch.ones(len(z), dtype=torch.bool) for z in raw], batch_first=True
        ),
        families,
        {k: file_hash(p) for k, p in paths.items()},
    )


def fit(run, device):
    cfg = read(DESIGN)
    x, field, excluded, valid, groups, hashes = prepare(run)
    x, field, excluded, valid = (z.to(device) for z in (x, field, excluded, valid))
    table = [
        torch.tensor([i for i, k in enumerate(groups) if k == family])
        for family in sorted(set(groups))
    ]
    path = run / "context/reader.pt"
    export = load(path)
    prov = {
        "parent": file_hash(path),
        "data": hashes,
        "design": file_hash(DESIGN),
        "scope": file_hash(SCOPE),
        "trainer": file_hash(Path(__file__)),
        "module": file_hash(ROOT / "code/scope_support.py"),
    }
    head = nn.Linear(export["inputs"], 4, device=device)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.002)
    folder = run / "support"
    folder.mkdir(exist_ok=True)
    ck = folder / "last.pt"
    start = restore_checkpoint(ck, head, opt, prov) if ck.exists() else 0
    for step in range(start + 1, cfg["steps"] + 1):
        rng = torch.Generator().manual_seed(cfg["seed"] + step)
        ix = torch.cat(
            [ids[torch.randint(len(ids), (6,), generator=rng)] for ids in table]
        ).to(device)
        scores = head(x[ix])
        possible = scores[:, :, :3].masked_fill(~valid[ix, :, None], -1e4).amax(1)
        loss = F.binary_cross_entropy_with_logits(possible, field[ix].float())
        mask = valid[ix]
        target = excluded[ix][mask].float()
        loss += F.binary_cross_entropy_with_logits(
            scores[:, :, 3][mask], target, pos_weight=target.new_tensor(10)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.0002 + 0.0018 * (1 - step / cfg["steps"])
        opt.step()
        if step % 500 == 0:
            save_checkpoint(ck, head, opt, step, prov)
    export["field_authority"] = True
    export["weights"].update(
        {"authority." + k: v for k, v in head.cpu().state_dict().items()}
    )
    SpanPolicy.from_bundle(export)
    dst = folder / "reader.pt"
    if dst.exists():
        old = load(dst)
        if any(
            not torch.equal(v, old["weights"][k]) for k, v in export["weights"].items()
        ):
            raise ValueError("Existing export differs")
    else:
        atomic_save(export, dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "support-fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(a.run, a.device)
