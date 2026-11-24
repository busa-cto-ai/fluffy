"""Single-process and torchrun gradient parity tests. No optimizer updates."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from fluffy.fixtures import sample
from fluffy.model import Config
from fluffy.stages import STAGES, StageModel, compile_record, counts
from fluffy.train_stage import statistics, update_batch, weights
from fluffy.trajectory import segment, terms


def raw_records(stage):
    example = sample()
    if stage == "continuation":
        return [
            {
                "mono": example["user"][:n],
                "words": [{"end_tick": 3, "word": "hello"}] if i == 0 else [],
            }
            for i, n in enumerate((32, 8, 9, 6))
        ]
    short = []
    for n in (9, 14, 5):
        short.append(
            example
            | {key: example[key][:n] for key in ("user", "assistant", "active")}
            | {
                "events": [],
                "actions": [],
                "role": {"version": 1, "instruction": "", "concepts": ""},
            }
        )
    short[-1]["active"] = torch.zeros(5, dtype=torch.bool)
    with_tools = (
        example
        if stage in ("tools", "evidence")
        else example | {"events": [], "actions": []}
    )
    return [with_tools, *short]


def reference(net, records, c, stage, chunk, w):
    totals = torch.tensor(
        [sum(x) for x in zip(*(counts(b, c, stage) for b in records), strict=True)]
    )
    numer = torch.zeros(len(w), dtype=torch.float64)
    for b in records:
        cache = None
        for start in range(0, len(b["user"]), chunk):
            end = min(len(b["user"]), start + chunk)
            if stage == "continuation":
                sl = slice(start, end)
                u = b["user"][sl]
                h, cache = net.policy.core(
                    u,
                    b["previous"][sl],
                    torch.zeros(len(u), dtype=torch.long),
                    torch.zeros(len(u), 4),
                    start,
                    cache,
                )
                active = b["active"][sl]
                labels = b["labels"][sl]
                targets = b["assistant"][sl][active]
                z = h[active]
                out = net.policy.speech(z, targets)[1]
                loss = torch.zeros(len(w))
                loss[2] = torch.nn.functional.cross_entropy(
                    out[:, 0], targets[:, 0], reduction="sum"
                )
                loss[3] = torch.nn.functional.cross_entropy(
                    out[:, 1:].flatten(0, 1), targets[:, 1:].flatten(), reduction="sum"
                )
                loss[4] = torch.nn.functional.cross_entropy(
                    net.alignment(h), labels, ignore_index=-100, reduction="sum"
                )
            else:
                out, args, _, cache = segment(net.policy, b, start, end, cache)
                t = terms(out, args, b, start, end)
                loss = torch.zeros(len(w))
                loss[0] = t["voice"]
                if stage != "evidence":
                    loss[1] = t["action"]
                active = b["active"][start:end].bool()
                targets = b["assistant"][start:end][active]
                if len(targets):
                    preds = out[1][active]
                    loss[2] = torch.nn.functional.cross_entropy(
                        preds[:, 0], targets[:, 0], reduction="sum"
                    )
                    loss[3] = torch.nn.functional.cross_entropy(
                        preds[:, 1:].flatten(0, 1),
                        targets[:, 1:].flatten(),
                        reduction="sum",
                    )
                if stage == "tools":
                    for i, key in enumerate(
                        ("query", "search", "document", "section"), 5
                    ):
                        if key in t:
                            loss[i] = t[key]
            mem, layers = cache
            cache = mem.detach(), [tuple(x.detach() for x in pair) for pair in layers]
            (loss @ (w / totals.clamp_min(1))).backward()
            numer += loss.detach()
    return numer, totals


def audit(rank, world):
    if world not in (1, 2):
        raise ValueError(
            "This four-session gradient reference uses one or two processes"
        )
    torch.set_num_threads(1)
    c = Config(width=32, embedding=16, memory=12, layers=1, window=5)
    results = {}
    for stage in STAGES:
        torch.manual_seed(22)
        v = {"<unk>": 0, "hello": 1} if stage == "continuation" else {}
        model = StageModel(c, stage, len(v))
        expected = StageModel(c, stage, len(v))
        expected.load_state_dict(model.state_dict())
        records = [compile_record(s, c, stage, v) for s in raw_records(stage)]
        w = torch.tensor(weights(c, 1))
        # First microbatch carries all positive tool supervision on rank zero.
        groups = [records[i : i + 2][rank::world] for i in (0, 2)]
        net = (
            DDP(model, find_unused_parameters=True, broadcast_buffers=False)
            if world > 1
            else model
        )
        sums, denom = update_batch(
            net, groups, c, stage, 7, torch.device("cpu"), False, w
        )
        target, counts_ref = reference(expected, records, c, stage, 7, w)
        torch.testing.assert_close(denom, counts_ref)
        torch.testing.assert_close(sums, target, rtol=2e-5, atol=3e-5)
        error = 0.0
        for (name, p), (_, q) in zip(
            model.named_parameters(), expected.named_parameters(), strict=True
        ):
            a = torch.zeros_like(p) if p.grad is None else p.grad
            b = torch.zeros_like(q) if q.grad is None else q.grad
            torch.testing.assert_close(
                a,
                b,
                rtol=3e-4,
                atol=5e-6,
                msg=lambda msg, name=name, stage=stage: f"{stage}/{name}: {msg}",
            )
            error = max(error, float((a - b).abs().max()))
        results[stage] = {
            "max_gradient_error": error,
            "objective": statistics(sums, denom, w)["objective"],
        }
    return {"world": world, "device": "cpu", "optimizer_steps": 0, "stages": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        dist.init_process_group("gloo")
    try:
        result = audit(rank, world)
        if rank == 0:
            data = json.dumps(result, indent=2) + "\n"
            print(data)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("x") as f:
                    f.write(data)
    finally:
        if world > 1:
            dist.destroy_process_group()
