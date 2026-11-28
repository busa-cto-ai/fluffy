"""Compare matched listwise and pairwise training of the evidence sentence ranker."""

import argparse
import fcntl
import math
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .evidence import SpanPolicy, collate
from .fact_rank_data import DESIGN, load_bank
from .fact_ranker import FactRanker
from .listener_review import read
from .passage_context import VALUE

REHEARSAL = Path("runs/receptionist-reader-rehearsal-01")
ALIGNMENT = Path("runs/receptionist-status-alignment-01")
PARENT = REHEARSAL / "training/reader-000500.pt"


def rival_labels(first, second):
    if first["episode"] != second["episode"] or (
        first["revision"],
        second["revision"],
    ) != (0, 1):
        raise ValueError("Both status swaps are required")

    def inventory(r):
        groups = r["g"].tolist()
        values = defaultdict(list)
        for match in VALUE.finditer(r["body"]):
            token = next(
                i for i, (a, b) in enumerate(r["offsets"]) if a <= match.start() < b
            )
            values[groups[token]].append(match[0])
        return values

    if inventory(first) != inventory(second):
        raise ValueError(
            "The physical location or identity of a competing fact changed"
        )
    a, b = (r["labels"][:, 0] for r in (first, second))
    valid = a >= 0
    if not torch.equal(valid, b >= 0):
        raise ValueError("The revision changed support")
    for r, pos, neg in ((first, a, b), (second, b, a)):
        if r["stale"][pos[valid]].any() or not r["stale"][neg[valid]].all():
            raise ValueError("Expected the other edition of the same rule")
    return b, a


@torch.no_grad()
def fixed_rows(parent, rows, device):
    """Evaluate the actual frozen bank without token padding; retain only training features."""
    rivals = {}
    revised = [(i, r) for i, r in enumerate(rows) if r["family"] == "revision"]
    for (i, a), (j, b) in zip(revised[::2], revised[1::2], strict=True):
        rivals[i], rivals[j] = rival_labels(a, b)
    fixed = []
    for i, row in enumerate(rows):
        x, g, labels, day, field = collate([row], device)
        bank = parent.publish(x, g)
        sent, left, right = parent(bank, day, field)
        y = labels[0]
        same = g == y[:, :1]
        start = left[0].masked_fill(~same, -1e4).argmax(-1)
        pos = torch.arange(g.size(1), device=device)
        end = (
            right[0]
            .masked_fill(
                ~(same & (pos >= start[:, None]) & (pos <= start[:, None] + 9)), -1e4
            )
            .argmax(-1)
        )
        fixed.append(
            (
                FactRanker.features(bank)[0],
                sent[0].T,
                y[:, 0],
                rivals.get(i, torch.full_like(row["labels"][:, 0], -1)).to(device),
                (start == y[:, 1]) & (end == y[:, 2]),
            )
        )
    return fixed


class Bank:
    def __init__(self, parent, sources, device):
        self.indices = {}
        compact = []
        for key, rows in sources.items():
            self.indices[key] = list(range(len(compact), len(compact) + len(rows)))
            compact.extend(fixed_rows(parent, rows, device))
        feat, base, target, rival, bounds = zip(*compact, strict=True)
        self.features = pad_sequence(feat, batch_first=True)
        self.base = pad_sequence(base, batch_first=True, padding_value=-1e4).transpose(
            1, 2
        )
        self.valid = (
            torch.arange(self.features.size(1), device=device)[None]
            < torch.tensor([len(f) for f in feat], device=device)[:, None]
        )
        self.target = torch.stack(target)
        self.rival = torch.stack(rival)
        self.bounds = torch.stack(bounds)
        self.joint = torch.eye(self.target.size(1), device=device)

    def logits(self, model, idx):
        return model.rescore(
            self.base[idx], self.features[idx], self.valid[idx], self.joint
        )


def score(scores, bank, idx, *, paired=False):
    y = bank.target[idx]
    neg = bank.rival[idx]
    support = y >= 0
    support_both = neg >= 0
    facts = scores[:, :, 1:]
    better = facts.gather(-1, y.clamp_min(0)[:, :, None]) > facts.gather(
        -1, neg.clamp_min(0)[:, :, None]
    )
    better = better.squeeze(-1)
    forced = (facts.argmax(-1) == y) & bank.bounds[idx]
    answer = scores.argmax(-1) - 1
    exact = (answer == y) & bank.bounds[idx] & support
    null = (answer < 0) & ~support
    if not torch.equal(answer < 0, bank.base[idx].argmax(-1) == 0):
        raise ValueError("The ranker changed a support decision")
    metrics = {
        "supported": support.sum(),
        "exact": exact.sum(),
        "missing": (~support).sum(),
        "abstain": null.sum(),
        "forced_exact": (support & forced).sum(),
        "ordered": (better & support_both).sum(),
        "comparisons": support_both.sum(),
    }
    if paired:
        for name, flag in (
            ("ordered", better & support_both),
            ("forced_exact", forced & support),
            ("exact", exact),
            ("abstain", null),
        ):
            metrics[name + "_both"] = (flag[::2] & flag[1::2]).sum()
    return {k: int(v) for k, v in metrics.items()}


def choose(history):
    def preference(r):
        loss = max(
            max(0, (history[0][k]["exact"] - r[k]["exact"]) / r[k]["supported"])
            for k in ("ordinary", "archive")
        )
        return (
            -loss,
            sum(r[k]["forced_exact"] for k in ("block", "interleaved")),
            sum(r[k]["ordered"] for k in ("block", "interleaved")),
            -r["step"],
        )

    accepted = max(history, key=preference)
    return accepted, max(history[1:], key=preference) if not accepted[
        "step"
    ] else accepted


def fit(run, arm, bundle, fit_data, calibration, hashes, device):
    cfg = read(DESIGN)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    model = FactRanker(bundle["inputs"]).to(device)
    missing, extra = model.load_state_dict(bundle["weights"], strict=False)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if set(missing) != set(params) or extra:
        raise ValueError("Only the new ranking head may train")
    opt = torch.optim.AdamW(params.values(), lr=3e-4)
    folder = run / arm
    folder.mkdir(exist_ok=True)
    log, last = folder / "calibration.json", folder / "last.pt"
    prov = {
        "arm": arm,
        "design": file_hash(DESIGN),
        "parent": file_hash(PARENT),
        "trainer": file_hash(Path(__file__)),
        "ranker": file_hash(ROOT / "code/fact_ranker.py"),
        "banks": hashes,
        "trainable": sum(p.numel() for p in params.values()),
    }
    step0 = restore_checkpoint(last, model, opt, prov) if last.exists() else 0

    @torch.no_grad()
    def assess(step):
        model.eval()
        return {
            "step": step,
            **{
                k: score(
                    calibration.logits(model, ids),
                    calibration,
                    ids,
                    paired=k in ("block", "interleaved"),
                )
                for k, ids in calibration.indices.items()
            },
        }

    history = (
        [h for h in read(log)["history"] if h["step"] <= step0]
        if step0
        else [assess(0)]
    )
    for step in range(step0 + 1, cfg["steps"] + 1):
        rng = random.Random(seed + step)
        idx = []
        for family in ("block", "interleaved"):
            ids = fit_data.indices[family]
            for j in rng.sample(range(len(ids) // 2), 4):
                idx.extend(ids[2 * j : 2 * j + 2])
        for family in ("ordinary", "archive"):
            idx.extend(rng.sample(fit_data.indices[family], 4))
        model.train()
        fact = fit_data.logits(model, idx)[:, :, 1:]
        y = fit_data.target[idx]
        loss = F.cross_entropy(fact.flatten(0, 1), y.flatten(), ignore_index=-1)
        if arm == "contrastive":
            rivals = fit_data.rival[idx]
            eligible = rivals >= 0
            positive = fact.gather(-1, y.clamp_min(0)[:, :, None]).squeeze(-1)
            negative = fact.gather(-1, rivals.clamp_min(0)[:, :, None]).squeeze(-1)
            loss = loss + F.softplus(1 + negative - positive)[eligible].mean()
        opt.param_groups[0]["lr"] = (
            0.00003 + 0.00027 * (1 + math.cos(math.pi * step / cfg["steps"])) / 2
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
        opt.step()
        if step % cfg["interval"] == 0:
            history.append(assess(step))
            path = folder / f"reader-{step:06d}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(
                {
                    **bundle,
                    "fact_ranker": True,
                    "fact_ranking_step": step,
                    "weights": model.state_dict(),
                },
                tmp,
            )
            tmp.replace(path)
            tmp = log.with_suffix(".tmp")
            write_json(tmp, {"provenance": prov, "history": history})
            tmp.replace(log)
            save_checkpoint(last, model, opt, step, prov)
    selected, evaluate = choose(history)
    weight = folder / f"reader-{evaluate['step']:06d}.pt"
    write_json(
        folder / "selection.json",
        {
            "selected": selected,
            "evaluated": evaluate,
            "path": str(weight),
            "sha256": file_hash(weight),
        },
    )


def train(run, device):
    if file_hash(PARENT) != read(DESIGN)["parent"]:
        raise ValueError("Unexpected parent reader")
    bundle = torch.load(PARENT, weights_only=True, map_location="cpu")
    parent = SpanPolicy.from_bundle(bundle).eval().to(device)
    old = read(ROOT / "results/status-alignment-development.json")["training"]["banks"]
    banks = {}
    hashes = {}
    for part in ("fit", "calibration"):
        cached = {}
        for k, path in (
            ("revision", ALIGNMENT / f"{part}.pt"),
            ("retention", REHEARSAL / f"rehearsal-banks/{part}.pt"),
        ):
            h = file_hash(path)
            if h != old[part + "_" + k]:
                raise ValueError("Unregistered source bank")
            hashes[part + "_" + k] = h
            cached[k] = torch.load(path, weights_only=True)["rows"]
        sources = {
            "block": cached["revision"],
            "interleaved": load_bank(run, part, "interleaved", device),
        }
        hashes[part + "_interleaved"] = file_hash(run / f"{part}-interleaved.pt")
        for family in ("ordinary", "archive"):
            sources[family] = [r for r in cached["retention"] if r["family"] == family]
        banks[part] = Bank(parent, sources, device)
    for arm in ("listwise", "contrastive"):
        fit(run, arm, bundle, banks["fit"], banks["calibration"], hashes, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(a.run, a.device)
