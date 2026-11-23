"""Train on remote hardware from paired codec tracks and tick-indexed tool events."""

import argparse
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .model import Config, Policy
from .trajectory import compile_session, forward_session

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


def losses(outputs, batch):
    voice, books, ops, args = outputs
    active = batch["active"].bool()
    call = batch["op"] != 0
    losses = {
        "voice": F.cross_entropy(voice, batch["active"]),
        "action": F.cross_entropy(ops, batch["op"]),
    }
    if active.any():
        losses["codec"] = F.cross_entropy(
            books[active].flatten(0, 1), batch["assistant"][active].flatten()
        )
    if call.any():
        losses["argument"] = F.cross_entropy(args[call], batch["arg"][call])
    return losses


def chunks(session, size, device):
    n = len(session["user"])
    for a in range(0, n, size):
        b = min(n, a + size)
        chunk = {k: v[a:b].to(device) for k, v in session.items() if k != "spans"}
        chunk["spans"] = [
            (max(i, a) - a, min(j, b) - a, records)
            for i, j, records in session["spans"]
            if i < b and j > a
        ]
        yield a, chunk


def train(args):
    c = Config(**json.loads(args.config.read_text()))
    if c.vocab != 2048 or c.books != 8:
        raise ValueError("Prepared Mimi data requires eight 2048-way codebooks")
    device = torch.device(args.device)
    index_path = args.data / "index.json"
    index = json.loads(index_path.read_text())
    if not index["sessions"]:
        raise ValueError("Dataset is empty")
    provenance = {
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
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        # Preserve the original sample sequence when resuming a text-only run.
        if "sampler" not in saved["provenance"]:
            provenance.pop("sampler")
        if "source_keys" not in saved["provenance"]["config"] and not c.source_keys:
            provenance["config"].pop("source_keys")
        if saved["provenance"] != provenance:
            raise ValueError(
                "Resume requires matching config, data and hyperparameters"
            )
        model.load_state_dict(saved["policy"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        del saved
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
        if "sampler" in provenance:
            entry = next(order)
        else:
            entry = random.Random(args.seed + step).choice(index["sessions"])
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
        overall = {
            "voice": len(batch["active"]),
            "action": len(batch["op"]),
            "codec": int(batch["active"].sum()),
            "argument": int(batch["op"].ne(0).sum()),
        }
        optimizer.zero_grad(set_to_none=True)
        cache = None
        total = 0.0
        for offset, part in chunks(batch, args.chunk, device):
            use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs, cache = forward_session(
                    model, part, offset=offset, cache=cache, return_cache=True
                )
                counts = {
                    "voice": len(part["active"]),
                    "action": len(part["op"]),
                    "codec": int(part["active"].sum()),
                    "argument": int(part["op"].ne(0).sum()),
                }
                loss = sum(
                    value * counts[key] / overall[key]
                    for key, value in losses(outputs, part).items()
                )
            loss.backward()
            total += loss.detach().item()
            cache = [tuple(x.detach() for x in layer) for layer in cache]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step == 1 or step % args.save_every == 0 or step == args.steps:
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "policy": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "provenance": provenance,
                },
                tmp,
            )
            tmp.replace(checkpoint)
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
    p.add_argument("--config", type=Path, default=ROOT / "data/pilot.json")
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
