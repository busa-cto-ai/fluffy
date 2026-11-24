"""Refit only the request decision on the existing streaming utterance summary."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.phase_b.owned_duplex.code.model import FRAME, features
from experiments.phase_b.owned_duplex.code.probe import speech_frames
from experiments.phase_b.owned_duplex.code.session import load
from experiments.phase_b.owned_duplex.code.train import utterance
from experiments.phase_b.utterance_memory.code.train import DATA as OLD
from experiments.phase_b.utterance_memory.code.train import examples
from experiments.runs import new_run_path

from .data import BASE, SPEC, clips
from .model import ContextMemory


def augmented(pcm, wanted):
    for scale, offset in ((1.0, 0), (0.92, 321), (1.08, 673)):
        x = F.interpolate(
            pcm.flatten().float()[None, None],
            scale_factor=scale,
            mode="linear",
            align_corners=False,
        ).flatten()
        x = F.pad(x, (offset, -(len(x) + offset) % FRAME)).view(-1, FRAME)
        voiced = x.square().mean(-1) > 90**2
        start = int(voiced.nonzero()[0])
        yield features(x[start:]), voiced[start:], wanted, 0


@torch.inference_mode()
def encode(intent, rows, context):
    values = []
    for start in range(0, len(rows), 48):
        x, voiced, _, _ = zip(*rows[start : start + 48])
        observed = intent.observations(pad_sequence(x, batch_first=True))
        mask = pad_sequence(voiced, batch_first=True)
        maximum = observed.masked_fill(~mask[:, :, None], -torch.inf).amax(1)
        if context:
            average = (observed * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
            maximum = torch.cat([maximum, average], dim=-1)
        values.append(maximum)
    return torch.cat(values)


def training_rows():
    old_rows = examples(json.loads(OLD.read_text()), cross_voice=True)
    fresh = []
    for group, _, _, _, path in clips("train"):
        fresh.extend(
            augmented(
                torch.from_numpy(speech_frames(path)),
                int(group in ("request", "correction")),
            )
        )
    for voice in ("kal", "rms", "slt"):
        for group, templates in SPEC["train"].items():
            for t in templates:
                for name in ("alpha", "bravo") if "{}" in t else ("",):
                    fresh.extend(
                        augmented(
                            utterance(t.format(name), voice),
                            int(group in ("request", "correction")),
                        )
                    )
    return old_rows, fresh


def train(out, context):
    torch.set_num_threads(2)
    torch.manual_seed(SPEC["seed"])
    model, _, _ = load(BASE)
    if context:
        memory = ContextMemory()
        missing, extra = memory.load_state_dict(model.intent.state_dict(), strict=False)
        assert not extra and all(k.startswith("context_gate.") for k in missing)
        model.intent = memory.requires_grad_(False)
    old_rows, fresh = training_rows()
    rows = old_rows + fresh
    pooled = encode(model.intent, rows, context).clone()
    labels = torch.tensor([r[2] for r in rows])
    old = torch.arange(len(rows)) < len(old_rows)
    groups = [
        (old.eq(historical) & labels.eq(label)).nonzero().flatten()
        for historical in (True, False)
        for label in (0, 1)
    ]
    prior = model.intent.request(pooled[:, : model.intent.request.in_features]).detach()
    head = (
        model.intent.context_gate if context else model.intent.request
    ).requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002 if context else 0.012)
    for _ in range(800):
        idx = torch.cat([g[torch.randint(len(g), (32,))] for g in groups])
        logits = head(pooled[idx])
        loss = F.cross_entropy(logits, labels[idx]) + 0.12 * F.kl_div(
            logits[:64].log_softmax(-1),
            prior[idx[:64]].softmax(-1),
            reduction="batchmean",
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    saved = torch.load(BASE, weights_only=True, map_location="cpu")
    weights = model.state_dict()
    changed = [
        name
        for name, value in weights.items()
        if name not in saved["weights"]
        or not torch.equal(value, saved["weights"][name])
    ]
    assert set(changed) == {
        ("intent.context_gate." if context else "intent.request.") + k
        for k in head.state_dict()
    }
    if context:
        saved["format"] = "context-listener-v1"
    torch.save(dict(saved, weights=weights), out / "policy.pt")
    report = {
        "base_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
        "seed": SPEC["seed"],
        "updated": changed,
        "trainable_parameters": sum(p.numel() for p in head.parameters()),
        "old_sequences": len(old_rows),
        "added_sequences": len(fresh),
        "steps": 800,
        "last_loss": loss.item(),
        "training_accuracy": (head(pooled).argmax(-1) == labels).float().mean().item(),
    }
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    p.add_argument("--context", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train(args.out, args.context)
