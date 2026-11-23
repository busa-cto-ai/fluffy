"""Stage objectives on independently padded streams with one recurrent cache per batch lane."""

import torch
from torch import nn
from torch.nn import functional as F

from .context import STATUS
from .model import Policy
from .trajectory import compile_session, condition

STAGES = ("continuation", "duplex", "instruction", "evidence", "tools")
METRICS = (
    "voice",
    "action",
    "primary",
    "residual",
    "alignment",
    "query",
    "search",
    "document",
    "section",
)


def compile_record(sample, c, stage, vocabulary):
    if stage == "continuation":
        codes = sample.get("mono")
        if (
            codes is None
            or codes.ndim != 2
            or codes.size(1) != c.books
            or len(codes) < 2
        ):
            raise ValueError("Continuation needs at least two mono Mimi frames")
        if (
            codes.dtype not in (torch.int16, torch.int32, torch.int64)
            or ((codes < 0) | (codes >= c.vocab)).any()
        ):
            raise ValueError("Invalid mono codec indices")
        codes = codes.long()
        n = len(codes)
        labels = torch.full((n,), -100)
        for word in sample.get("words", []):
            tick = word["end_tick"]
            if type(tick) is not int or not 0 <= tick < n or labels[tick] != -100:
                raise ValueError(
                    "Expected one aligned word per distinct valid end tick"
                )
            if not vocabulary:
                raise ValueError(
                    "Provide the training word vocabulary for labeled recordings"
                )
            labels[tick] = vocabulary.get(word["word"], vocabulary["<unk>"])
        previous = torch.full_like(codes, c.vocab)
        previous[0] = c.vocab + 1
        return {
            "user": codes,
            "previous": previous,
            "assistant": torch.cat((codes[1:], codes[-1:])),
            "active": torch.arange(n) < n - 1,
            "labels": labels,
            "observations": None,
            "actions": [None] * n,
        }
    if "mono" in sample:
        raise ValueError("Dialogue stages require synchronized speaker tracks")
    b = compile_session(sample, c)
    if stage in ("duplex", "instruction") and (
        any(b["actions"])
        or any(
            o.scene.working or o.scene.pins or any(o.scene.tables)
            for o in b["observations"]
        )
    ):
        raise ValueError("Use the evidence or tools stage for retrieval trajectories")
    b["labels"] = torch.full_like(b["active"], -100)
    return b


def counts(batch, c, stage):
    n = len(batch["user"])
    k = int(batch["active"].sum())
    calls = [a["op"] for a in batch["actions"] if a] if stage == "tools" else []
    return [
        n if stage != "continuation" else 0,
        n if stage in ("duplex", "instruction", "tools") else 0,
        k,
        k * (c.books - 1),
        int((batch["labels"] != -100).sum()),
        calls.count("SEARCH"),
        *[calls.count("READ")] * 3,
    ]


def pad_chunks(records, start, length, c):
    shape = (len(records), length)
    user = torch.zeros((*shape, c.books), dtype=torch.long)
    previous = torch.full_like(user, c.vocab)
    target = torch.zeros_like(user)
    valid = torch.zeros(shape, dtype=torch.bool)
    active = torch.zeros_like(valid)
    status = torch.full(shape, STATUS.index("idle"), dtype=torch.long)
    pending = torch.zeros((*shape, 4))
    labels = torch.full(shape, -100, dtype=torch.long)
    op = torch.zeros(shape, dtype=torch.long)
    lengths = []
    for i, b in enumerate(records):
        n = max(0, min(length, len(b["user"]) - start))
        lengths.append(n)
        if n == 0:
            continue
        sl = slice(start, start + n)
        for dst, name in (
            (user, "user"),
            (previous, "previous"),
            (target, "assistant"),
            (active, "active"),
            (labels, "labels"),
        ):
            dst[i, :n] = b[name][sl]
        valid[i, :n] = True
        if b["observations"] is not None:
            obs = b["observations"][sl]
            status[i, :n] = torch.tensor([o.status for o in obs])
            pending[i, :n] = torch.tensor([o.pending for o in obs])
            op[i, :n] = torch.tensor(
                [
                    0 if a is None else 1 if a["op"] == "SEARCH" else 2
                    for a in b["actions"][sl]
                ]
            )
    return (user, previous, target, valid, active, status, pending, labels, op), lengths


class StageModel(nn.Module):
    def __init__(self, c, stage, words=0):
        super().__init__()
        if stage not in STAGES or (words and stage != "continuation"):
            raise ValueError("Invalid training stage or auxiliary head")
        self.policy = Policy(c)
        self.stage = stage
        self.alignment = nn.Linear(c.width, words) if words else None

    def forward(self, records, start, length, cache):
        p = self.policy
        tensors, lengths = pad_chunks(records, start, length, p.c)
        user, prev, target, valid, active, status, pending, labels, ops = (
            x.to(p.book_offsets.device) for x in tensors
        )
        state, (mem, layers) = p.core(user, prev, status, pending, start, cache)
        # Cached tensors are read in the next chunk; the gradient boundary is explicit.
        next_cache = mem.detach(), [tuple(v.detach() for v in pair) for pair in layers]
        states = []
        operations = []
        arg_losses = {k: [] for k in METRICS[5:]}
        for i, (rec, n) in enumerate(zip(records, lengths, strict=True)):
            if not n:
                continue
            z = state[i, :n]
            obs = rec["observations"]
            if self.stage == "continuation":
                states.append(z)
                continue
            if (
                obs is not None
                and all(
                    not o.scene.role.instruction
                    and not o.scene.role.concepts
                    and not o.scene.working
                    and not o.scene.pins
                    and not any(o.scene.tables)
                    and not o.busy
                    and not any(o.descriptors)
                    for o in obs[start : start + n]
                )
                and not any(rec["actions"][start : start + n])
            ):
                # Empty-context no-tool path, vectorized over all ticks of this lane.
                u = p.action(z)
                op = torch.cat((u[:, :2], torch.full_like(u[:, 2:], float("-inf"))), -1)
            else:
                z, op, args, _ = condition(p, z, rec, start, self.stage == "tools")
                for key, items in args.items():
                    arg_losses[key].extend(items)
            states.append(z)
            operations.append(op)
        z = torch.cat(states) if states else state.reshape(-1, p.c.width)[:0]
        voiced = active[valid]
        goals = target[active]
        sums = {key: state.new_zeros((), dtype=torch.float32) for key in METRICS}
        if self.stage != "continuation":
            sums["voice"] = F.cross_entropy(
                p.voice(z).float(), voiced.long(), reduction="sum"
            )
        if self.stage in ("duplex", "instruction", "tools") and operations:
            sums["action"] = F.cross_entropy(
                torch.cat(operations).float(), ops[valid], reduction="sum"
            )
        if len(goals):
            _, pred = p.speech(z[voiced], goals)
            sums["primary"] = F.cross_entropy(
                pred[:, 0].float(), goals[:, 0], reduction="sum"
            )
            sums["residual"] = F.cross_entropy(
                pred[:, 1:].flatten(0, 1).float(),
                goals[:, 1:].flatten(),
                reduction="sum",
            )
        if self.alignment is not None:
            labeled = labels != -100
            sums["alignment"] = F.cross_entropy(
                self.alignment(state[labeled]).float(), labels[labeled], reduction="sum"
            )
        for key, items in arg_losses.items():
            if items:
                sums[key] = torch.stack(items).float().sum()
        # Even a fully padded rank participates in a synchronized backward.
        return torch.stack(list(sums.values())) + state.sum().float() * 0, next_cache
