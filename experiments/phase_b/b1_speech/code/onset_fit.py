"""Matched first-codebook fits from a frozen, speech-capable B1 checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import Admission, file_hash
from src.checkpoint import save_checkpoint
from src.model import Config, Policy
from src.shards import Corpus
from src.trajectory import compile_session, segment

from .crossed_panel import EXPERIMENT
from .evaluate import write

STEPS = 512
LR = 0.001
DECAY = 0.01
ARMS = {"ordinary": 1, "weighted": 8}


@torch.no_grad()
def cache_frames(model, corpus, chunk):
    """Capture inputs exactly where the trainer applies the first codebook head."""
    vectors, targets, starts = [], [], []
    head = model.book_heads[0]
    captured = []
    handle = head.register_forward_pre_hook(
        lambda _, inputs: captured.append(inputs[0])
    )
    try:
        for i in range(len(corpus)):
            batch = compile_session(corpus[i], model.c)
            active = batch["active"].bool()
            if not active.any():
                continue
            onset = active.clone()
            onset[1:] &= ~active[:-1]
            cache = None
            for begin in range(0, len(active), chunk):
                end = min(begin + chunk, len(active))
                outputs, _, _, cache = segment(model, batch, begin, end, cache)
                (x,) = captured
                captured.clear()
                mask = active[begin:end]
                if mask.any():
                    # Reapplying the head after caching must reproduce trainer logits.
                    torch.testing.assert_close(
                        F.linear(x, head.weight, head.bias), outputs[1][:, 0]
                    )
                    vectors.append(x[mask.to(x.device)])
                    targets.append(batch["assistant"][begin:end, 0][mask])
                    starts.append(onset[begin:end][mask])
    finally:
        handle.remove()
    return (
        torch.cat(vectors),
        torch.cat(targets).to(model.book_offsets.device),
        torch.cat(starts).to(model.book_offsets.device),
    )


def metrics(logits, target, onset):
    correct = logits.argmax(-1) == target
    return {
        "onsets_correct": int(correct[onset].sum()),
        "other_voiced_correct": int(correct[~onset].sum()),
        "mean_onset_loss": float(F.cross_entropy(logits[onset], target[onset])),
        "mean_other_loss": float(F.cross_entropy(logits[~onset], target[~onset])),
    }


def train(args):
    previous = json.loads((EXPERIMENT / "results/phrasing-fit-01/fit.json").read_text())
    parent_hash = file_hash(args.checkpoint)
    if parent_hash != previous["checkpoint_sha256"]:
        raise ValueError("The comparison requires the original phrasing-fit checkpoint")
    corpus = Corpus([args.data])
    corpus.admit(Admission(), "train", "paired")
    saved = torch.load(
        args.checkpoint, map_location="cpu", mmap=True, weights_only=True
    )
    provenance = saved["provenance"]
    if (
        corpus.fingerprints != [provenance["dataset_sha256"]]
        or saved["step"] != previous["steps"]
    ):
        raise ValueError("Unexpected training data or parent step")
    args.out.mkdir(parents=True, exist_ok=False)
    model = Policy(Config(**provenance["config"])).eval()
    model.load_state_dict(saved["policy"])
    model.to(args.device).requires_grad_(False)
    x, target, onset = cache_frames(model, corpus, provenance["chunk"])
    head = model.book_heads[0]
    head.requires_grad_(True)
    trainable = {k for k, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"book_heads.0.weight", "book_heads.0.bias"}
    parent_head = {k: saved["policy"]["book_heads.0." + k] for k in head.state_dict()}
    report = {
        "parent_sha256": parent_hash,
        "parent_step": saved["step"],
        "dataset_sha256": corpus.fingerprints[0],
        "sessions": len(corpus),
        "voiced_frames": len(x),
        "onsets": int(onset.sum()),
        "parameters_updated": sum(p.numel() for p in head.parameters()),
        "device": str(x.device),
        "torch": str(torch.__version__),
        "steps_per_arm": STEPS,
        "lr": LR,
        "weight_decay": DECAY,
        "optimizer": "AdamW",
        "precision": "float32",
        "parent": metrics(head(x).detach(), target, onset),
        "arms": {},
    }
    for arm, multiplier in ARMS.items():
        head.load_state_dict(parent_head)
        optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=DECAY)
        weights = 1 + (multiplier - 1) * onset.float()
        weights = weights / weights.sum()
        for _ in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(x), target, reduction="none") @ weights
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        changed = {
            k
            for k, v in model.state_dict().items()
            if not torch.equal(v.cpu(), saved["policy"][k])
        }
        if changed != trainable:
            raise RuntimeError(f"Unexpected set of updated tensors: {changed}")
        path = args.out / f"{arm}.pt"
        fit = {
            "parent_sha256": parent_hash,
            "parent_step": saved["step"],
            "fit": "first-codebook-head",
            "loss_onset_weight": multiplier,
            "lr": LR,
            "weight_decay": DECAY,
            "steps": STEPS,
            "trainable": sorted(changed),
            "sampler": "all_voiced_frames_full_batch",
            "gradient_clip": 1.0,
        }
        save_checkpoint(
            path, model, optimizer, STEPS, provenance | {"head_adaptation": fit}
        )
        report["arms"][arm] = (
            fit | metrics(head(x).detach(), target, onset) | {"sha256": file_hash(path)}
        )
    write(args.out / "fit.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("work/b1-phrasing/combined"))
    p.add_argument(
        "--checkpoint", type=Path, default=Path("runs/b1-phrasing-01/fit/last.pt")
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())
