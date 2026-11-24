"""Compile observed events before each decision, then apply that tick's action."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .context import STATUS, Ledger, Pack, Role, Scene, resolve, visible_status
from .stream import Stream, command_descriptor, pending_features
from .text import Publisher


@dataclass
class Observation:
    scene: Scene
    status: int
    pending: list
    descriptors: tuple
    busy: bool


def address_target(scene, target):
    gen = target["generation"]
    table = scene.tables[gen % 8]
    if table is None or table.generation != gen:
        raise ValueError("Target search generation no longer visible")
    for i, r in enumerate(table.rows):
        if r and (r.source, r.version) == (target["source"], target["version"]):
            address = ((gen % 8) << 5) | i
            resolve(scene, address, target["section"])
            return address
    raise ValueError("Target source/version missing from selected search")


def compile_session(sample, c):
    for name in ("user", "assistant", "active"):
        value = sample[name]
        if value.dtype not in (
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
            torch.int8,
        ) and not (name == "active" and value.dtype == torch.bool):
            raise ValueError("Codec frames and activity must contain integers")
    user, assistant = sample["user"].long(), sample["assistant"].long()
    active = sample["active"].long()
    n = len(user)
    if (
        not n
        or user.shape != (n, c.books)
        or assistant.shape != user.shape
        or active.shape != (n,)
    ):
        raise ValueError("Invalid codec frame shapes")
    if any(torch.any((v < 0) | (v >= c.vocab)) for v in (user, assistant)) or torch.any(
        (active < 0) | (active > 1)
    ):
        raise ValueError("Invalid codec supervision")
    committed = torch.where(active[:, None].bool(), assistant, c.vocab)
    previous = torch.cat((torch.full_like(assistant[:1], c.vocab + 1), committed[:-1]))
    ledger = Ledger(Pack(sample["pack"]), c, Role(**sample["role"]))
    events = {}
    for e in sample["events"]:
        tick = e["tick"]
        if type(tick) is not int or not 0 <= tick < n:
            raise ValueError("Invalid observation tick")
        events.setdefault(tick, []).append(e)
    targets = {}
    for act in sample["actions"]:
        if (
            type(act["tick"]) is not int
            or not 0 <= act["tick"] < n
            or act["tick"] in targets
        ):
            raise ValueError("Invalid action cutoff")
        targets[act["tick"]] = act
    observations = []
    actions = []
    issued = {}
    decoded = {}
    for t in range(n):
        for event in sorted(events.get(t, ()), key=lambda e: e["kind"] != "revision"):
            kind = event["kind"]
            if kind == "revision":
                ledger.revise()
                decoded.clear()
                if active[t]:
                    raise ValueError(
                        "A scripted revision must commit the silence symbol"
                    )
            elif kind == "role":
                ledger.set_role(Role(**event["role"]))
            elif kind == "pack":
                updated = Pack(event["pack"])
                ledger.replace_pack(updated)
            elif kind == "pin":
                ledger.pin(tuple(event["identity"]), t, event.get("valid_until"))
            else:
                rid = event["id"]
                if rid not in issued:
                    raise ValueError("Observation precedes its decision")
                req, cmd, original_pack = issued[rid]
                if kind == "decoded":
                    if rid in ledger.pending:
                        decoded[rid] = command_descriptor(cmd)
                elif kind == "complete":
                    failure = event.get("failure")
                    result = None
                    if not failure and req.revision == ledger.revision:
                        try:
                            result = Stream.execute_local(
                                original_pack,
                                cmd,
                                req,
                                req.tick,
                                event["ttl"],
                                c.excerpt_bytes,
                            )
                        except ValueError:
                            failure = "malformed"
                        except PermissionError:
                            failure = "denied"
                    ledger.complete(req, cmd, result, t, failure)
                    decoded.pop(rid, None)
                else:
                    raise ValueError("Unknown runtime event")
        scene = ledger.refresh(t)
        # Recorded publication delays may hide validated data while K/V is prepared.
        # Only a subset of the currently eligible banks/tables may be sampled.
        view = sample.get("visible", {}).get(t)
        if view is not None:
            seen = Scene.load(view)
            if (
                seen.revision != scene.revision
                or seen.generation != scene.generation
                or seen.role not in (scene.role, Role(scene.role.version, "", ""))
                or any(p not in scene.pins for p in seen.pins)
                or any(p not in scene.working for p in seen.working)
                or any(
                    t is not None and t != s
                    for t, s in zip(seen.tables, scene.tables, strict=True)
                )
            ):
                raise ValueError(
                    "Recorded publication contains unavailable information"
                )
            scene = seen
        reqs = list(ledger.pending.values())
        obs = Observation(
            scene,
            STATUS.index(visible_status(ledger.status, ledger.scene, scene)),
            pending_features(reqs, t),
            tuple(tuple(decoded[r.id]) if r.id in decoded else None for r in reqs),
            len(reqs) >= 2 or t in sample.get("backpressure", ()),
        )
        observations.append(obs)
        act = targets.get(t)
        if act is None:
            actions.append(None)
            if obs.busy:
                ledger.status = "backpressure"
            continue
        if act["revision"] != ledger.revision or obs.busy:
            raise ValueError("Action target unavailable")
        op = ("NONE", "SEARCH", "READ").index(act["op"])
        if op == 1:
            cmd = {
                "op": "SEARCH",
                "scope": ledger.pack.scope,
                "query": act["query"],
                "limit": act.get("limit", 4),
                "filters": {},
            }
        elif op == 2:
            cmd = {
                "op": "READ",
                "address": address_target(scene, act),
                "section": act["section"],
                "window": 1,
            }
        else:
            raise ValueError("Omit no-action targets")
        req = ledger.issue(op, t, scene)
        if req.id != act["id"]:
            raise ValueError("Unexpected runtime request ID")
        issued[req.id] = (req, cmd, ledger.pack)
        actions.append(cmd)
    return {
        "user": user,
        "assistant": assistant,
        "previous": previous,
        "active": active,
        "observations": observations,
        "actions": actions,
    }


def segment(model, batch, start, end, cache=None):
    """The trainer and deterministic audits use the session's exact cutoff for every head."""
    device = model.book_offsets.device
    obs = batch["observations"][start:end]
    state, cache = model.core(
        batch["user"][start:end].to(device),
        batch["previous"][start:end].to(device),
        torch.tensor([o.status for o in obs], device=device),
        model.input.weight.new_tensor([o.pending for o in obs]),
        start,
        cache,
    )
    speech, operations, args, arg_logits = condition(model, state, batch, start)
    targets = batch["assistant"][start:end].to(device)
    voice, books = model.speech(speech, targets)
    return (voice, books, operations), args, arg_logits, cache


def condition(model, state, batch, start, supervise_tools=True):
    """Use each tick's authorized text view and optionally supervise typed commands."""
    pub = Publisher(model.text)
    speech, operations = [], []
    args = {"query": [], "search": [], "document": [], "section": []}
    arg_logits = {}
    last = None
    for i, o in enumerate(batch["observations"][start : start + len(state)]):
        if o.scene != last:
            ctx = pub.encode(o.scene)
            last = o.scene
        argvec = model.pending_arguments(
            [
                model.text.summary(list(tokens)) if tokens is not None else None
                for tokens in o.descriptors
            ]
        )
        z, u, op = model.branches(state[i : i + 1], ctx, o.busy, argvec)
        speech.append(z)
        operations.append(op)
        cmd = batch["actions"][start + i] if supervise_tools else None
        if cmd and cmd["op"] == "SEARCH":
            _, pred = model.query(u, cmd["query"])
            target = model.book_offsets.new_tensor([*cmd["query"].encode(), 256])
            args["query"].append(F.cross_entropy(pred, target))
            arg_logits[start + i] = pred
        elif cmd:
            address = cmd["address"]
            _, _, pred, index = model.read_choice(u, ctx, address, cmd["section"])
            for name, logits, target in zip(
                ("search", "document", "section"),
                pred,
                (address >> 5, address & 31, index),
                strict=True,
            ):
                args[name].append(
                    F.cross_entropy(
                        logits[None], model.book_offsets.new_tensor([target])
                    )
                )
            arg_logits[start + i] = pred
    return torch.cat(speech), torch.cat(operations), args, arg_logits


def terms(outputs, args, batch, start, end):
    device = outputs[0].device
    active = batch["active"][start:end].to(device)
    ops = torch.tensor(
        [
            0 if cmd is None else 1 if cmd["op"] == "SEARCH" else 2
            for cmd in batch["actions"][start:end]
        ],
        device=device,
    )
    voice, books, op = outputs
    loss = {
        "voice": F.cross_entropy(voice, active, reduction="sum"),
        "action": F.cross_entropy(op, ops, reduction="sum"),
    }
    if active.any():
        target = batch["assistant"][start:end].to(device)[active.bool()]
        loss["codec"] = F.cross_entropy(
            books[active.bool()].flatten(0, 1), target.flatten(), reduction="sum"
        ) / target.size(1)
    loss.update({k: torch.stack(v).sum() for k, v in args.items() if v})
    return loss
