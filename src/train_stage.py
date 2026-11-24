"""Train, validate, warm-start or resume one speech curriculum stage with torchrun."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .admission import Admission
from .evidence import ENCODER_ID
from .fixtures import CODEC, ROOT
from .model import Config
from .shards import Corpus
from .stages import METRICS, STAGES, StageModel, compile_record, counts


def ordered(n, seed, cursor):
    epoch, pos = divmod(cursor, n)
    while True:
        ids = list(range(n))
        random.Random(seed + epoch).shuffle(ids)
        yield from ids[pos:]
        epoch += 1
        pos = 0


def reduce(t, op=dist.ReduceOp.SUM):
    if dist.is_initialized():
        dist.all_reduce(t, op)
    return t


def learning_rate(step, total, peak, warmup, floor):
    if step <= warmup:
        return peak * step / warmup
    ratio = (step - warmup - 1) / max(1, total - warmup - 1)
    return floor + (peak - floor) * (1 + math.cos(math.pi * ratio)) / 2


def weights(c, alignment):
    return [1, 1, 1 / c.books, (c.books - 1) / c.books, alignment, 1, 1, 1, 1]


def statistics(sums, denom, w):
    means = sums / denom.clamp_min(1)
    result = {
        k: float(v) if count else None
        for k, v, count in zip(METRICS, means, denom, strict=True)
    }
    result["objective"] = float(means @ w.to(means))
    if result["primary"] is not None:
        result["codec_ppl"] = math.exp(min(700, float(means[2:4] @ w[2:4].to(means))))
    if not math.isfinite(result["objective"]):
        raise ValueError("Nonfinite objective")
    return result


def atom_save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_snapshot(path, model, c):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    p = saved["provenance"]
    if (
        p.get("architecture") != "fluffy-0.3"
        or p.get("evidence_encoder") != ENCODER_ID
        or p["config"] != asdict(c)
        or p["codec"] != CODEC
    ):
        raise ValueError("Stage transfer requires the same policy dimensions and codec")
    model.policy.load_state_dict(saved["policy"])
    return saved


def read_batch(corpus, ids, c, stage, vocab):
    return [compile_record(corpus[i], c, stage, vocab) for i in ids]


def denominators(groups, c, stage, device):
    return torch.tensor(
        [
            sum(col)
            for col in zip(
                *(counts(b, c, stage) for g in groups for b in g), strict=True
            )
        ],
        device=device,
        dtype=torch.long,
    )


def update_batch(net, groups, c, stage, chunk, device, amp, w):
    world = dist.get_world_size() if dist.is_initialized() else 1
    denom = reduce(denominators(groups, c, stage, device))
    scale = world * w / denom.clamp_min(1)
    sums = torch.zeros(len(METRICS), device=device, dtype=torch.float64)
    maxima = reduce(
        torch.tensor([max(len(b["user"]) for b in g) for g in groups], device=device),
        dist.ReduceOp.MAX,
    ).tolist()
    for group_index, (records, end) in enumerate(zip(groups, maxima, strict=True)):
        cache = None
        for start in range(0, end, chunk):
            final = group_index == len(groups) - 1 and start + chunk >= end
            sync = (
                net.no_sync() if isinstance(net, DDP) and not final else nullcontext()
            )
            with sync:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    values, cache = net(records, start, min(chunk, end - start), cache)
                loss = values @ scale.to(values)
                loss.backward()
            sums += values.detach()
    return reduce(sums), denom


@torch.no_grad()
def validate(
    model, corpus, indices, c, stage, vocab, batch_size, chunk, device, amp, w
):
    model.eval()
    sums = torch.zeros(len(METRICS), device=device, dtype=torch.float64)
    denom = torch.zeros_like(sums, dtype=torch.long)
    for pos in range(0, len(indices), batch_size):
        records = read_batch(corpus, indices[pos : pos + batch_size], c, stage, vocab)
        denom += denominators([records], c, stage, device)
        cache = None
        end = max(len(b["user"]) for b in records)
        for start in range(0, end, chunk):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                values, cache = model(records, start, min(chunk, end - start), cache)
            sums += values
    model.train()
    return statistics(reduce(sums), reduce(denom), w)


def run(a, rank, world, device):
    c = Config(**json.loads(a.config.read_text()))
    if (c.books, c.vocab) != (8, 2048):
        raise ValueError("Expected Mimi policy dimensions")
    train, val = Corpus(a.train_data), Corpus(a.val_data)
    admission = Admission()
    kind = "mono_target" if a.stage == "continuation" else "paired"
    for split, corpus in (("train", train), ("development", val)):
        corpus.admit(admission, split, kind)
    if a.sample_wav:
        if kind == "paired":
            admission.replay_context(ROOT / "datasets/catalog.json", "", "")
        admission.prompt(
            a.sample_wav,
            {"train", "development"},
            continuation=a.stage == "continuation",
        )
    if train.groups & val.groups or {r["session_id"] for _, r in train.entries} & {
        r["session_id"] for _, r in val.entries
    }:
        raise ValueError("Train/validation source groups or sessions overlap")
    if rank == 0 and not a.resume:
        a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / ".writer").open("a") if rank == 0 else nullcontext() as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _fit(a, rank, world, device, c, train, val, admission.voice)


def _fit(a, rank, world, device, c, train, val, target_voice):
    words = json.loads(a.vocab.read_text()) if a.vocab else []
    if a.vocab and (
        not isinstance(words, list)
        or not words
        or words[0] != "<unk>"
        or len(set(words)) != len(words)
        or not all(isinstance(x, str) for x in words)
    ):
        raise ValueError("Expected unique ordered vocabulary beginning with <unk>")
    vocab = {word: i for i, word in enumerate(words)}
    torch.manual_seed(a.seed)
    model = StageModel(c, a.stage, len(words)).to(device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    # nanoGPT groups matrix weights separately from biases and normalization scales.
    decay = [p for p in model.parameters() if p.ndim >= 2]
    other = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": a.weight_decay},
            {"params": other, "weight_decay": 0.0},
        ],
        lr=a.lr,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )
    prov = {
        "architecture": "fluffy-0.3",
        "evidence_encoder": ENCODER_ID,
        "config": asdict(c),
        "codec": CODEC,
        "stage": a.stage,
        "train": train.fingerprints,
        "val": val.fingerprints,
        "vocabulary": words,
        "alignment_weight": a.alignment_weight,
        "world": world,
        "batch": a.batch,
        "accumulate": a.accumulate,
        "chunk": a.chunk,
        "seed": a.seed,
        "peak_lr": a.lr,
        "min_lr": a.min_lr,
        "warmup": a.warmup,
        "schedule_steps": a.steps,
        "weight_decay": a.weight_decay,
        "validation_sessions": a.val_sessions,
        "bf16": amp,
    }
    step = ticks = cursor = 0
    best = None
    parent = None
    if a.resume or a.init:
        path = a.out / "last.pt" if a.resume else a.init
        saved = load_snapshot(path, model, c)
        if a.resume:
            if saved["provenance"] != prov:
                raise ValueError(
                    "Resume settings or data changed; use a new stage for a weight-only transfer"
                )
            opt.load_state_dict(saved["optimizer"])
            if model.alignment is not None:
                model.alignment.load_state_dict(saved["alignment"])
            step, ticks, cursor, best, parent = (
                saved[key] for key in ("step", "ticks", "cursor", "best", "parent")
            )
        else:
            parent = {
                "sha256": fingerprint(path),
                "step": saved["step"],
                "stage": saved["provenance"].get("stage", "legacy"),
            }
            if (
                model.alignment is not None
                and saved["provenance"].get("vocabulary") == words
                and saved.get("alignment") is not None
            ):
                model.alignment.load_state_dict(saved["alignment"])
        del saved
    if rank == 0 and not a.resume:
        (a.out / "run.json").write_text(
            json.dumps(
                {
                    "provenance": prov,
                    "parent": parent,
                    "torch": str(torch.__version__),
                    "policy_parameters": sum(
                        p.numel() for p in model.policy.parameters()
                    ),
                    "device": str(device),
                    "check_only": a.check_only,
                    "target_voice": target_voice,
                },
                indent=2,
            )
            + "\n"
        )
        if not a.check_only:
            atom_save(
                a.out / "last.pt",
                snapshot(model, opt, prov, step, cursor, ticks, best, parent),
            )
    if world > 1:
        dist.barrier()
    net = (
        DDP(
            model,
            device_ids=None,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
        if world > 1
        else model
    )
    w = torch.tensor(weights(c, a.alignment_weight), device=device)
    ids = ordered(len(train), a.seed, cursor)
    panel = list(range(len(val)))
    random.Random(a.seed).shuffle(panel)
    panel = panel[: a.val_sessions or None][rank::world]
    limit = a.stop_after or a.steps
    if step > limit:
        raise ValueError("Requested stop precedes the restored checkpoint")
    metrics = a.out / f"metrics-{step:08d}-{uuid4().hex[:8]}.jsonl"
    sample_codec = None
    while step < limit:
        begin = time.perf_counter()
        groups = []
        for _ in range(a.accumulate):
            # All ranks reconstruct the global permutation; only local examples are read.
            selected = [next(ids) for _ in range(world * a.batch)]
            groups.append(
                read_batch(
                    train,
                    selected[rank * a.batch : (rank + 1) * a.batch],
                    c,
                    a.stage,
                    vocab,
                )
            )
        local_ticks = sum(len(b["user"]) for g in groups for b in g)
        valid_ticks = int(reduce(torch.tensor(local_ticks, device=device)))
        rate = learning_rate(step + 1, a.steps, a.lr, a.warmup, a.min_lr)
        for group in opt.param_groups:
            group["lr"] = rate
        opt.zero_grad(set_to_none=True)
        sums, denom = update_batch(net, groups, c, a.stage, a.chunk, device, amp, w)
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
        )
        stats = statistics(sums, denom, w)
        if not a.check_only:
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = float(
            reduce(
                torch.tensor(time.perf_counter() - begin, device=device),
                dist.ReduceOp.MAX,
            )
        )
        record = {
            "step": step if a.check_only else step + 1,
            "lr": rate,
            "grad_norm": norm,
            "train": stats,
            "counts": denom.tolist(),
            "valid_ticks": valid_ticks,
            "update_seconds": elapsed,
            "ticks_per_second": valid_ticks / elapsed,
        }
        if not a.check_only:
            step += 1
            cursor += world * a.batch * a.accumulate
            ticks += valid_ticks
        record["total_train_ticks"] = ticks
        evaluate = a.check_only or step % a.eval_every == 0 or step == limit
        improved = False
        if evaluate:
            record["validation"] = validate(
                model, val, panel, c, a.stage, vocab, a.batch, a.chunk, device, amp, w
            )
            value = record["validation"]["objective"]
            improved = best is None or value < best
            best = min(best, value) if best is not None else value
        if rank == 0:
            with metrics.open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            if evaluate or step == 1:
                print(json.dumps(record), flush=True)
            keep = bool(a.keep_every and step % a.keep_every == 0)
            if not a.check_only and (
                improved or step % a.save_every == 0 or step == limit or keep
            ):
                snap = snapshot(model, opt, prov, step, cursor, ticks, best, parent)
                if improved:
                    atom_save(a.out / "best.pt", snap)
                atom_save(a.out / "last.pt", snap)
                if keep:
                    keep_path = a.out / f"step-{step:08d}.pt"
                    if not keep_path.exists():
                        os.link(a.out / "last.pt", keep_path)
            if evaluate and a.sample_wav and not a.check_only:
                from types import SimpleNamespace

                from .codec import MimiCodec
                from .replay import replay_session

                if sample_codec is None:
                    sample_codec = MimiCodec(str(device))
                dest = a.out / f"sample-{step:08d}-{metrics.stem[-8:]}"
                dest.mkdir()
                atom_save(
                    dest / "policy.pt",
                    {
                        "policy": model.policy.state_dict(),
                        "provenance": prov,
                        "step": step,
                    },
                )
                if a.stage == "continuation":
                    from .continuation import render

                    render(
                        a.sample_wav,
                        dest,
                        model.policy.eval(),
                        sample_codec,
                        50,
                        dest / "policy.pt",
                    )
                else:
                    replay_session(
                        SimpleNamespace(
                            input=a.sample_wav,
                            out=dest,
                            device=str(device),
                            checkpoint=dest / "policy.pt",
                            pack=ROOT / "datasets/catalog.json",
                            role="",
                            concepts="",
                            paced=False,
                            no_tools=True,
                            revision_tick=[],
                        ),
                        model.policy.eval(),
                        sample_codec,
                    )
                model.train()
        if world > 1 and (evaluate or step % a.save_every == 0):
            dist.barrier()
        if a.check_only:
            break


def snapshot(model, optimizer, provenance, step, cursor, ticks, best, parent):
    return {
        "policy": model.policy.state_dict(),
        "alignment": model.alignment.state_dict()
        if model.alignment is not None
        else None,
        "optimizer": optimizer.state_dict(),
        "provenance": provenance,
        "step": step,
        "cursor": cursor,
        "ticks": ticks,
        "best": best,
        "parent": parent,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--train-data", type=Path, nargs="+", required=True)
    p.add_argument("--val-data", type=Path, nargs="+", required=True)
    p.add_argument("--config", type=Path, default=ROOT / "src/presets/275m.json")
    p.add_argument("--vocab", type=Path)
    p.add_argument("--alignment-weight", type=float, default=1.0)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--init", type=Path)
    mode.add_argument("--resume", action="store_true")
    p.add_argument(
        "--check-only",
        action="store_true",
        help="One forward/backward and validation; zero optimizer steps",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument(
        "--keep-every",
        type=int,
        default=0,
        help="Retain immutable checkpoints at this step interval",
    )
    p.add_argument(
        "--val-sessions",
        type=int,
        default=0,
        help="Fixed validation subset; zero uses the entire split",
    )
    p.add_argument("--sample-wav", type=Path)
    p.add_argument("--seed", type=int, default=41)
    a = p.parse_args()
    if (
        min(a.steps, a.batch, a.accumulate, a.chunk, a.eval_every, a.save_every) < 1
        or not 0 <= a.warmup < a.steps
        or not 0 <= a.min_lr <= a.lr
        or a.lr <= 0
        or a.val_sessions < 0
        or a.keep_every < 0
        or a.weight_decay < 0
        or a.alignment_weight <= 0
    ):
        p.error("Invalid training budget or optimizer settings")
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("--stop-after must lie within the stage schedule")
    if a.resume and a.check_only:
        p.error("--check-only requires a new output directory")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        if a.device == "cuda"
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(a, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
