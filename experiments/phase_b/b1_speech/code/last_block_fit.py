"""Adapt the last temporal block on balanced B1 voice/color minibatches."""

import argparse
import json
import random
from collections import defaultdict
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


def training_set(model, corpus, roots):
    admission = Admission()
    corpus.admit(admission, "train", "paired")
    metadata = {}
    for root in roots:
        for line in (root / "manifest.jsonl").read_text().splitlines():
            row = json.loads(line)
            review = admission.source(root, row, {"paired"}, {"train"})
            metadata[row["session_id"]] = (row, review["codec_sha256"])
    groups = defaultdict(list)
    controls, sessions = [], {}
    for i, (_, entry) in enumerate(corpus.entries):
        sid = entry["session_id"]
        row, digest = metadata[sid]
        if digest != entry["sha256"]:
            raise ValueError(f"Training source and codec differ for {sid}")
        batch = compile_session(corpus[i], model.c)
        sessions[sid] = batch
        if row["expected"] is None:
            assert not batch["active"].any()
            controls.append(sid)
        else:
            assert batch["active"].any()
            groups[(row["family"], row.get("gap_ticks", 2))].append(sid)
    assert set(metadata) == set(sessions)
    for ids in groups.values():
        cells = {(metadata[s][0]["speaker"], metadata[s][0]["expected"]) for s in ids}
        assert len(ids) == 4 and cells == {
            (v, c) for v in ("kal", "rms") for c in ("red", "blue")
        }
    assert len(controls) == 3 and len(groups) == 10
    return sessions, list(groups.values()), controls


def objective(model, batch):
    active = batch["active"].to(model.book_offsets.device)
    (voice, books, _), _, _, _ = segment(model, batch, 0, len(active))
    loss = F.cross_entropy(voice, active)
    mask = active.bool()
    if mask.any():
        labels = batch["assistant"].to(active.device)
        onset = mask.clone()
        onset[1:] &= ~mask[:-1]
        loss = loss + F.cross_entropy(books[mask].flatten(0, 1), labels[mask].flatten())
        loss = loss + F.cross_entropy(books[onset, 0], labels[onset, 0])
        return loss, (books[onset, 0].argmax(-1) == labels[onset, 0]).sum()
    return loss, 0


@torch.no_grad()
def measure(model, sessions):
    losses = []
    correct = 0
    for batch in sessions.values():
        loss, hits = objective(model, batch)
        losses.append(float(loss))
        correct += int(hits)
    return {
        "mean_session_loss": sum(losses) / len(losses),
        "correct_first_codes_at_onset": correct,
    }


def train(args):
    prior = json.loads((EXPERIMENT / "results/onset-head-01/report.json").read_text())
    parent_hash = file_hash(args.checkpoint)
    if parent_hash != prior["arms"]["ordinary"]["checkpoint_sha256"]:
        raise ValueError("Expected ordinary head-only parent")
    saved = torch.load(
        args.checkpoint, weights_only=True, map_location="cpu", mmap=True
    )
    corpus = Corpus([args.data])
    if corpus.fingerprints != [prior["fit"]["dataset_sha256"]]:
        raise ValueError("Unexpected training corpus")
    model = Policy(Config(**saved["provenance"]["config"])).eval()
    model.load_state_dict(saved["policy"])
    model.to(args.device).requires_grad_(False)
    block = model.blocks[-1].requires_grad_(True)
    sessions, groups, controls = training_set(
        model, corpus, [EXPERIMENT / "data/paired-v1/train", args.additions]
    )
    trainable = {k for k, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"blocks.11." + k for k, _ in block.named_parameters()}
    args.out.mkdir(parents=True, exist_ok=False)
    seed = 41
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(block.parameters(), lr=2e-5, weight_decay=0.01)
    before = measure(model, sessions)
    steps = 0
    for epoch in range(12):
        order = groups.copy()
        rng.shuffle(order)
        for group in order:
            ids = [*group, controls[steps % len(controls)]]
            optimizer.zero_grad(set_to_none=True)
            for sid in ids:
                loss, _ = objective(model, sessions[sid])
                (loss / len(ids)).backward()
            torch.nn.utils.clip_grad_norm_(
                block.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            steps += 1
        print(f"pass {epoch + 1}, step {steps}", flush=True)
    changed = {
        k
        for k, v in model.state_dict().items()
        if not torch.equal(v.cpu(), saved["policy"][k])
    }
    if changed != trainable:
        raise RuntimeError(f"Unexpected changed tensors: {changed ^ trainable}")
    config = {
        "parent_sha256": parent_hash,
        "dataset_sha256": corpus.fingerprints[0],
        "seed": seed,
        "lr": 2e-5,
        "weight_decay": 0.01,
        "steps": steps,
        "passes": 12,
        "trainable": sorted(changed),
        "parameters_updated": sum(p.numel() for p in block.parameters()),
        "answer_groups": groups,
        "rotating_controls": controls,
        "objective": "mean session voice CE + mean voiced 8-book CE + mean onset first-book CE; quiet sessions use voice CE only",
    }
    checkpoint = args.out / "last.pt"
    save_checkpoint(
        checkpoint,
        model,
        optimizer,
        steps,
        saved["provenance"] | {"last_block_adaptation": config},
    )
    write(
        args.out / "fit.json",
        config
        | {
            "sha256": file_hash(checkpoint),
            "before": before,
            "after": measure(model, sessions),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("work/b1-phrasing/combined"))
    p.add_argument(
        "--additions", type=Path, default=Path("work/b1-phrasing/clean-train")
    )
    p.add_argument(
        "--checkpoint", type=Path, default=Path("runs/b1-onset-01/fit/ordinary.pt")
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())
