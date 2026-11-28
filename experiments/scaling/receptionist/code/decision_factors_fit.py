"""Compare identical decision readers with final-status or auxiliary factor supervision."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .authority_attention_data import DESIGN, design, notices
from .clock_roles_pooling import boundaries
from .corpus import ROOT, write_json
from .decision_reader import DecisionReadout, result_log_probs
from .evidence import SpanPolicy
from .listener_review import read
from .refine_voice import atomic_save
from .weekday_states import load

PREVIOUS = Path("runs/receptionist-authority-attention-01")
PARENT = PREVIOUS / "composed-attention/reader.pt"
ARMS = ("status", "factors")
SEEDS = (37, 83)


def lookup(split):
    table = {}
    for family in design()[split + "_decisions"]:
        for restore, pair in enumerate(family):
            for withdrawn, phrase in enumerate(pair):
                if phrase in table:
                    raise ValueError("Decision labels must be unique")
                table[phrase] = (restore, int(bool(restore) != bool(withdrawn)))
    return table


def target_factors(row, labels):
    sentence = row["order"].index(row["target"])
    start, end = list(boundaries(row["body"]))[sentence]["notice"]
    pair = labels[row["body"][start:end]]
    if (pair[0] == pair[1]) != row["current"][row["target"]]:
        raise ValueError("Decision factors disagree with the notice annotation")
    return pair


def training_labels(data):
    cfg = design()
    labels = lookup("train")
    pairs, hashes = [], []
    for i in range(cfg["train_books"]):
        for row in notices("train", cfg["train_start"] + i, "composed"):
            pairs.append(target_factors(row, labels))
            hashes.append(hashlib.sha256(row["body"].encode()).hexdigest())
    pairs = torch.tensor(pairs)
    expected = torch.where(pairs[:, 0] == pairs[:, 1], 1, 2)
    if hashes != data["bodies"] or not torch.equal(expected, data["y"][::3]):
        raise ValueError("Factor annotations do not match the cached source sentences")
    return pairs


def ordinary_means(data):
    # All three caches zero-pad sentence tokens.
    return (
        torch.cat([x.float().sum(1) for x in data["x"].split(256)])
        / data["lengths"][:, None]
    )


def fit(run, arm, seed, device):
    cfg = design()
    prior = read(ROOT / "results/authority-attention-fit-composed-attention.json")
    paths = {k: PREVIOUS / (k + ".pt") for k in ("composed", "plain", "rehearsal")}
    provenance = {
        "parent": file_hash(PARENT),
        "data": {k: file_hash(p) for k, p in paths.items()},
        "trainer": file_hash(Path(__file__)),
        "module": file_hash(ROOT / "code/decision_reader.py"),
        "labels": file_hash(DESIGN),
        "seed": seed,
        "arm": arm,
        "updates": cfg["updates"],
    }
    expected = prior["provenance"]
    if provenance["parent"] != prior["reader"] or any(
        provenance["data"][k] != expected[h]
        for k, h in (("plain", "plain"), ("composed", "data"), ("rehearsal", "older"))
    ):
        raise ValueError("Starting reader or cached training inputs changed")
    raw = load(paths["composed"])
    target = training_labels(raw).to(device).float()
    x = raw["x"][::3].contiguous().to(device)
    lens = raw["lengths"][::3].to(device)
    status = (raw["y"][::3] - 1).to(device)
    mask = torch.arange(x.shape[1], device=device)[None] < lens[:, None]
    retained = load(paths["rehearsal"])
    negatives = [
        ordinary_means(b).to(device)
        for b in (load(paths["plain"]), retained["old"], retained["background"])
    ]
    torch.manual_seed(seed)
    model = DecisionReadout(x.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.005)
    folder = run / f"{arm}-{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    ck = folder / "last.pt"
    step0 = restore_checkpoint(ck, model, opt, provenance) if ck.exists() else 0
    for step in range(step0 + 1, cfg["updates"] + 1):
        rng = torch.Generator().manual_seed(100000 * seed + step)
        ids = (
            (
                4 * torch.randint(cfg["train_books"], (16, 1), generator=rng)
                + torch.arange(4)
            )
            .flatten()
            .to(device)
        )
        ordinary = torch.cat(
            [
                bank[torch.randint(len(bank), (count,), generator=rng).to(device)]
                for bank, count in zip(negatives, (40, 32, 32), strict=True)
            ]
        )
        gate, factors = model(x[ids].float(), mask[ids, None])
        pred = factors[:, 0]
        loss = F.nll_loss(result_log_probs(pred), status[ids])
        if arm == "factors":
            loss = loss + F.binary_cross_entropy_with_logits(pred, target[ids])
        negative_gate = model.gate(ordinary)
        gate_loss = (F.softplus(-gate).mean() + F.softplus(negative_gate).mean()) / 2
        opt.zero_grad(set_to_none=True)
        (loss + gate_loss).backward()
        # The matched gate sees identical gradients in both arms.
        torch.nn.utils.clip_grad_norm_(
            model.gate.parameters(), 1, error_if_nonfinite=True
        )
        torch.nn.utils.clip_grad_norm_(
            [model.queries.weight, *model.readouts.parameters()],
            1,
            error_if_nonfinite=True,
        )
        opt.param_groups[0]["lr"] = 0.00003 + 0.00027 * (1 - step / cfg["updates"])
        opt.step()
        if step % 500 == 0:
            save_checkpoint(ck, model, opt, step, provenance)
    parent = load(PARENT)
    weights = parent["weights"] | {
        "binding.decision." + k: v for k, v in model.cpu().state_dict().items()
    }
    dest = folder / "reader.pt"
    if not dest.exists():
        atomic_save(parent | {"weights": weights, "decision_factors": True}, dest)
    restored = SpanPolicy.from_bundle(load(dest)).eval().state_dict()
    if restored.keys() != weights.keys() or any(
        not torch.equal(v, restored[k]) for k, v in weights.items()
    ):
        raise ValueError(
            "Exported reader does not reproduce all fitted and frozen weights"
        )
    write_json(
        ROOT / f"results/decision-factors-fit-{arm}-{seed}.json",
        {
            "reader": file_hash(dest),
            "conditions": provenance,
            "step": load(ck)["step"],
            "trainable": sum(p.numel() for p in model.parameters()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", choices=SEEDS, type=int)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / f"{args.arm}-{args.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args.run, args.arm, args.seed, args.device)
