"""Train an acoustic correction detector used only on a barge-in turn."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.phase_b.owned_duplex.code.probe import speech_frames
from experiments.phase_b.owned_duplex.code.session import load
from experiments.runs import new_run_path

from .data import BASE, SPEC, clips
from .model import RepairMemory
from .train import augmented, training_rows


def train(out):
    torch.manual_seed(SPEC["seed"])
    torch.set_num_threads(2)
    baseline, _, _ = load(BASE)
    memory = RepairMemory()
    memory.load_state_dict(baseline.intent.state_dict(), strict=False)
    memory.repair_local.load_state_dict(memory.local.state_dict())
    memory.requires_grad_(False)
    memory.repair_local.requires_grad_(True)
    memory.repair_gate.requires_grad_(True)
    old, fresh = training_rows()
    for group, _, _, _, path in clips("train", dialogue=True):
        fresh.extend(
            augmented(
                torch.from_numpy(speech_frames(path)),
                int(group in ("request", "correction")),
            )
        )
    rows = old + fresh
    labels = torch.tensor([r[2] for r in rows])
    historic = torch.arange(len(rows)) < len(old)
    groups = [
        (historic.eq(h) & labels.eq(label)).nonzero().flatten()
        for h in (True, False)
        for label in (0, 1)
    ]
    optimizer = torch.optim.AdamW(
        [p for p in memory.parameters() if p.requires_grad], lr=0.001
    )
    for _ in range(700):
        ix = torch.cat([g[torch.randint(len(g), (8,))] for g in groups])
        x, voiced, _, _ = zip(*(rows[i] for i in ix))
        mask = pad_sequence(voiced, batch_first=True)[:, :, None]
        local = memory.repair_observations(pad_sequence(x, batch_first=True))
        mean = (local * mask).sum(1) / mask.sum(1)
        peak = local.masked_fill(~mask, -torch.inf).amax(1)
        logits = memory.repair_gate(torch.cat([peak, mean], -1))
        loss = F.cross_entropy(logits, labels[ix])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    saved = torch.load(BASE, weights_only=True, map_location="cpu")
    additions = {
        "intent." + k: v
        for k, v in memory.state_dict().items()
        if k.startswith("repair_")
    }
    assert not additions.keys() & saved["weights"].keys()
    torch.save(
        dict(saved, format="repair-listener-v1", weights=saved["weights"] | additions),
        out / "policy.pt",
    )
    report = {
        "base_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
        "steps": 700,
        "seed": SPEC["seed"],
        "utterance_sequences": len(rows),
        "new_parameters": sum(x.numel() for x in additions.values()),
        "last_loss": loss.item(),
        "frozen_prior_tensors": len(saved["weights"]),
    }
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train(args.out)
