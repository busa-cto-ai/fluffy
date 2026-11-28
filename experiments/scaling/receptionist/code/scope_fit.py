"""Compare a threshold, a refitted locator, and a contextual sentence locator."""

import argparse
import fcntl
from copy import deepcopy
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
from .instruction_scope import DESIGN, PREVIOUS
from .listener_review import read
from .refine_voice import atomic_save
from .scope_reader import sentence_means, with_absence
from .weekday_states import load

SOURCE = PREVIOUS / "enhanced/reader.pt"
ARMS = ("threshold", "locator", "context")


@torch.no_grad()
def features(run, bank, source):
    head = SpanPolicy.from_bundle(source).operator.eval()
    paths = {
        "earlier": REHEARSAL / "fit.pt",
        "ordinary": PREVIOUS / "ordinary-fit.pt",
        "quartets": PREVIOUS / "transfer/fit.pt",
        "prose": Path("runs/receptionist-inheritance-01/wording/fit.pt"),
        "scope": run / "fit.pt",
    }
    if file_hash(paths["earlier"]) != HASHES["fit"]:
        raise ValueError("Changed rehearsal split")
    prov = {
        "weights": file_hash(SOURCE),
        "config": file_hash(DESIGN),
        "trainer": file_hash(Path(__file__)),
        "reader": file_hash(ROOT / "code/scope_reader.py"),
        "data": {k: file_hash(v) for k, v in paths.items()},
    }
    if bank.exists():
        data = load(bank)
        if data["provenance"] != prov:
            raise ValueError("Changed routing features")
        return data
    raw, projected, labels, families = [], [], [], []
    for group, path in paths.items():
        for row in load(path)["rows"]:
            y = (
                row.get("sentence", -1) + 1
                if group != "prose"
                else row["policy_sentence"]
            )
            x, g = row["x"][None].float(), row["g"][None]
            means, valid = sentence_means(x, g)
            z, _ = sentence_means(head.project(x), g)
            if not valid.all() or not 0 <= y <= valid.size(1):
                raise ValueError("Invalid labeled sentence")
            raw.append(means[0])
            projected.append(z[0])
            labels.append(y)
            families.append(group + ("-positive" if y else "-negative"))
    data = {
        "raw": pad_sequence(raw, batch_first=True),
        "projected": pad_sequence(projected, batch_first=True),
        "valid": pad_sequence(
            [torch.ones(len(z), dtype=torch.bool) for z in raw], batch_first=True
        ),
        "labels": torch.tensor(labels),
        "families": families,
        "provenance": prov,
    }
    atomic_save(data, bank)
    return data


def train(run, device):
    cfg = read(DESIGN)
    source = load(SOURCE)
    if (
        file_hash(SOURCE)
        != read(ROOT / "results/operator-retention.json")["enhanced"]["reader"]
    ):
        raise ValueError("Wrong base reader")
    data = features(run, run / "features.pt", source)
    groups = [
        [i for i, s in enumerate(data["families"]) if s == family]
        for family in sorted(set(data["families"]))
    ]
    table = [torch.tensor(ids) for ids in groups]
    mask, y = data["valid"].to(device), data["labels"].to(device)
    for arm in ARMS:
        folder = run / arm
        folder.mkdir(exist_ok=True)
        head = nn.Linear(source["inputs"] if arm == "context" else 64, 1)
        if arm == "context":
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        else:
            head.load_state_dict(
                {
                    k: source["weights"]["operator.locate." + k]
                    for k in ("bias", "weight")
                }
            )
            head.weight.requires_grad_(arm != "threshold")
        head.to(device)
        opt = torch.optim.AdamW(
            [p for p in head.parameters() if p.requires_grad], lr=0.002, weight_decay=0
        )
        x = data["raw" if arm == "context" else "projected"].to(device)
        prov = {**data["provenance"], "arm": arm}
        ck = folder / "last.pt"
        start = restore_checkpoint(ck, head, opt, prov) if ck.exists() else 0
        for step in range(start + 1, cfg["steps"] + 1):
            rng = torch.Generator().manual_seed(cfg["seed"] + step)
            ix = torch.cat(
                [ids[torch.randint(len(ids), (8,), generator=rng)] for ids in table]
            ).to(device)
            scores = with_absence(head, x[ix], mask[ix])
            loss = F.cross_entropy(scores, y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1, error_if_nonfinite=True
            )
            opt.param_groups[0]["lr"] = 0.0002 + 0.0018 * (1 - step / cfg["steps"])
            opt.step()
            if step % 500 == 0:
                save_checkpoint(ck, head, opt, step, prov)
        export = deepcopy(source)
        key = "scope" if arm == "context" else "locate"
        if arm == "context":
            export["contextual_scope"] = True
        export["weights"].update(
            {"operator." + key + "." + k: v for k, v in head.cpu().state_dict().items()}
        )
        SpanPolicy.from_bundle(export)
        p = folder / "reader.pt"
        if p.exists():
            last = load(p)["weights"]
            if set(last) != set(export["weights"]) or any(
                not torch.equal(v, last[k]) for k, v in export["weights"].items()
            ):
                raise ValueError("Different training result for existing export")
        else:
            atomic_save(export, p)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(a.run, a.device)
