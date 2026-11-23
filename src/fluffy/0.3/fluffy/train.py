"""Train on remote hardware from paired codec tracks and tick-indexed tool events."""

import argparse
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch

from .checkpoint import restore_checkpoint, save_checkpoint
from .evidence import ENCODER_ID
from .fixtures import CODEC
from .model import Config, Policy
from .trajectory import compile_session, segment, terms

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def session_order(entries, seed, start_step):
    epoch, position = divmod(start_step, len(entries))
    while True:
        order = list(entries)
        random.Random(seed + epoch).shuffle(order)
        yield from order[position:]
        epoch += 1
        position = 0


def session_backward(model, batch, chunk, use_bf16=False):
    """Accumulate normalized session losses with truncated recurrent gradients."""
    device = model.book_offsets.device
    n = len(batch["active"])
    calls = [cmd["op"] for cmd in batch["actions"] if cmd]
    counts = {
        "voice": n,
        "action": n,
        "codec": int(batch["active"].sum()),
        "query": calls.count("SEARCH"),
    }
    counts.update(dict.fromkeys(("search", "document", "section"), calls.count("READ")))
    cache = None
    total = 0.0
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            outputs, args_losses, _, cache = segment(model, batch, start, end, cache)
            losses = terms(outputs, args_losses, batch, start, end)
            loss = sum(value / counts[name] for name, value in losses.items())
        loss.backward()
        total += loss.detach().item()
        mem, layers = cache
        cache = mem.detach(), [tuple(x.detach() for x in layer) for layer in layers]
    return total


def train(args):
    c = Config(**json.loads(args.config.read_text()))
    if c.vocab != 2048 or c.books != 8:
        raise ValueError("Prepared Mimi data requires eight 2048-way codebooks")
    device = torch.device(args.device)
    index_path = args.data / "index.json"
    index = json.loads(index_path.read_text())
    if index["codec"] != CODEC:
        raise ValueError("Expected pinned frozen Mimi codec")
    if not index["sessions"]:
        raise ValueError("Dataset is empty")
    provenance = {
        "architecture": "fluffy-0.3",
        "evidence_encoder": ENCODER_ID,
        "config": asdict(c),
        "dataset_sha256": digest(index_path),
        "seed": args.seed,
        "chunk": args.chunk,
        "lr": args.lr,
        "codec": index["codec"],
        "sampler": "shuffled_passes",
    }
    torch.manual_seed(args.seed)
    model = Policy(c).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    step = 0
    checkpoint = args.out / "last.pt"
    if args.resume:
        step = restore_checkpoint(checkpoint, model, optimizer, provenance)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "run.json").write_text(
            json.dumps(
                provenance
                | {
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "device": str(device),
                    "torch": str(torch.__version__),
                },
                indent=2,
            )
            + "\n"
        )
    order = session_order(index["sessions"], args.seed, step)
    while step < args.steps:
        entry = next(order)
        path = args.data / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Changed training session: {path}")
        sample = torch.load(path, weights_only=True, map_location="cpu")
        if (
            sample["codec"] != index["codec"]
            or sample["session_id"] != entry["session_id"]
        ):
            raise ValueError("Codec or session identity mismatch")
        batch = compile_session(sample, c)
        optimizer.zero_grad(set_to_none=True)
        total = session_backward(
            model,
            batch,
            args.chunk,
            device.type == "cuda" and torch.cuda.is_bf16_supported(),
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step == 1 or step % args.save_every == 0 or step == args.steps:
            save_checkpoint(checkpoint, model, optimizer, step, provenance)
            print(
                json.dumps(
                    {"step": step, "session": sample["session_id"], "loss": total}
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "experiments/pilot.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if min(args.steps, args.chunk, args.save_every, args.lr) <= 0:
        p.error("steps, chunk, save-every and learning rate must be positive")
    train(args)
