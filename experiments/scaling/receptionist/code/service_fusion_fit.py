"""Matched, resumable fits with or without access to the acoustic sequence."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash

from .corpus import ROOT, write_json
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .service_fusion import ServiceAttention
from .weekday_states import load


def batch(head, data, audio, doc):
    speech = data["speech"][audio].float()
    tokens = data["text"][doc].float()
    service, field, day = data["labels"][audio].unbind(1)
    slots = torch.cat((F.one_hot(day, 5), F.one_hot(field, 2)), 1).float()
    logits = head(
        speech,
        torch.arange(speech.size(1), device=speech.device)
        < data["lengths"][audio, None],
        slots,
        head.publish(tokens),
        torch.arange(tokens.size(1), device=tokens.device) < data["tokens"][doc, None],
        data["clocks"][doc],
    )
    return logits, data["targets"][doc, service, field]


@torch.inference_mode()
def evaluate(head, data):
    n, d = len(data["speech"]), len(data["text"])
    ids = torch.arange(n * d, device=data["text"].device)
    correct = absent = abstained = pairs = 0
    alternatives = []
    for chunk in ids.split(64):
        logits, gold = batch(head, data, chunk % n, chunk // n)
        pred = logits.argmax(1)
        right = pred == gold
        correct += right.sum().item()
        absent += (gold == 0).sum().item()
        abstained += ((gold == 0) & right).sum().item()
        alternatives.append(right)
    pairs = torch.cat(alternatives).reshape(-1, 2).all(1).sum().item()
    return {
        "correct": correct,
        "total": n * d,
        "unsupported": absent,
        "correct_abstentions": abstained,
        "both_services_correct": pairs,
        "pairs": n * d // 2,
    }


def fit(run, mode, seed, device, banks, signature, steps):
    name = f"{mode}-{seed}"
    dest = run / name
    dest.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    head = ServiceAttention(mode).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    tr = banks["train"]
    start, trajectory = 0, {}
    args = {"seed": seed, "mode": mode, "steps": steps, "features": signature}
    ckpt = dest / "last.pt"
    if ckpt.exists():
        checkpoint = torch.load(ckpt, weights_only=True, map_location=device)
        if checkpoint["args"] != args:
            raise ValueError("Checkpoint belongs to a different experiment")
        head.load_state_dict(checkpoint["head"])
        opt.load_state_dict(checkpoint["opt"])
        rng.set_state(checkpoint["rng"].cpu())
        start, trajectory = checkpoint["step"], checkpoint["loss"]
    for step in range(start + 1, steps + 1):
        first = 2 * torch.randint(
            len(tr["speech"]) // 2, (16,), device=device, generator=rng
        )
        audio = torch.stack((first, first + 1), -1).flatten()
        doc = torch.randint(
            len(tr["text"]), (16,), device=device, generator=rng
        ).repeat_interleave(2)
        logits, gold = batch(head, tr, audio, doc)
        loss = F.cross_entropy(logits, gold)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        opt.step()
        if step % 500 == 0 or step == steps:
            trajectory[step] = float(loss.detach())
            atomic_save(
                {
                    "args": args,
                    "step": step,
                    "loss": trajectory,
                    "head": head.state_dict(),
                    "opt": opt.state_dict(),
                    "rng": rng.get_state(),
                },
                ckpt,
            )
    metrics = evaluate(head.eval(), banks["test"])
    parent = load(BASE / "reader.pt")
    atomic_save(
        {
            "fusion_parent": parent,
            "inputs": parent["inputs"],
            "encoder": parent["encoder"],
            "speech_mode": mode,
            "normalize_clock_spans": True,
            "weights": {k: v.cpu() for k, v in head.state_dict().items()},
        },
        dest / "reader.pt",
    )
    return dict(
        **args,
        parameters=sum(p.numel() for p in head.parameters()),
        minibatch_loss=trajectory,
        test=metrics,
        reader=file_hash(dest / "reader.pt"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=2000)
    a = p.parse_args()
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signature = file_hash(a.run / "features.pt")
        banks = {
            k: {n: x.to(a.device) for n, x in part.items()}
            for k, part in load(a.run / "features.pt").items()
        }
        rows = {}
        for seed in (37, 83):
            for mode in ("slots", "speech"):
                rows[f"{mode}-{seed}"] = fit(
                    a.run, mode, seed, a.device, banks, signature, a.steps
                )
        write_json(
            ROOT / "results/service-fusion-fit.json",
            {
                "inputs": file_hash(a.run / "inputs.json"),
                "runs": rows,
                "split_sizes": {
                    k: {"calls": len(v["speech"]), "passages": len(v["text"])}
                    for k, v in banks.items()
                },
            },
        )
