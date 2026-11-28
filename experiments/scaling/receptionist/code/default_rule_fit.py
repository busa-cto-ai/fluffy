"""Adapt the existing reader's sentence decision using paired schedule layouts."""

import argparse
import fcntl
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import DAYS, FIELDS, ROOT, write_json
from .default_rules import DESIGN
from .evidence import SpanPolicy, collate
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

REHEARSAL = Path("runs/receptionist-reader-rehearsal-01/rehearsal-banks")
HASHES = {
    "fit": "e67372e5c42bdeeb6ee20fc7b749ca90538401fbd737261533ade20148ee927c",
    "confirmation": "609abf943bb89f194bd026a2295f957327c661d8bb3b0c0cf2c63817f5ec1a0b",
}


class SentenceDecision(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.sentence_query = deepcopy(parent.sentence_query)
        self.sentence_key = deepcopy(parent.sentence_key)
        self.null = nn.Parameter(parent.null.detach().clone())
        day = torch.eye(len(DAYS)).repeat_interleave(len(FIELDS), 0)
        field = torch.eye(len(FIELDS)).repeat(len(DAYS), 1)
        self.register_buffer("requests", torch.cat((day, field), -1), persistent=False)
        self.scale = parent.scale

    def forward(self, means, valid):
        keys = self.sentence_key(
            torch.cat((self.null.expand(len(means), 1, -1), means), 1)
        )
        logits = self.sentence_query(self.requests) @ keys.transpose(1, 2) * self.scale
        return logits.masked_fill(~F.pad(valid, (1, 0), value=True)[:, None], -1e4)


@torch.inference_mode()
def features(rows, parent, device):
    # Capture the exact input of the live sentence-key projection before adapting it.
    captured = []
    hook = parent.sentence_key.register_forward_pre_hook(
        lambda module, args: captured.append(args[0])
    )
    means, valid, targets, copy_exact = [], [], [], []
    try:
        for row in rows:
            x, g, y, days, fields = collate([row], device)
            bank = parent.publish(x, g)
            means.append(captured.pop()[0, 1:])
            valid.append(bank[3][0])
            targets.append(y[0, :, 0] + 1)
            _, left, right = parent(bank, days, fields)
            members = g[:, None] == y[:, :, 0, None]
            first = left.masked_fill(~members, -1e4).argmax(-1)
            ix = torch.arange(x.shape[1], device=device)
            last = right.masked_fill(
                ~(members & (ix >= first[:, :, None]) & (ix <= first[:, :, None] + 9)),
                -1e4,
            ).argmax(-1)
            copy_exact.append(((first == y[:, :, 1]) & (last == y[:, :, 2]))[0])
    finally:
        hook.remove()
    return (
        pad_sequence(means, batch_first=True),
        pad_sequence(valid, batch_first=True),
        torch.stack(targets),
        torch.stack(copy_exact),
    )


def metrics(head, bank, rows):
    with torch.no_grad():
        means, valid, y, copy = bank
        pred = torch.cat(
            [
                head(m, v).argmax(-1)
                for m, v in zip(means.split(32), valid.split(32), strict=True)
            ]
        )
        supported = y > 0
        exact = (pred == y) & copy & supported
        good = exact | ((~supported) & (pred == 0))

        def tally(ix):
            return {
                "supported": int(supported[ix].sum()),
                "exact": int(exact[ix].sum()),
                "missing": int((~supported[ix]).sum()),
                "null": int((good[ix] & ~supported[ix]).sum()),
                "complete_books": int(good[ix].all(1).sum()),
                "books": int(ix.sum()),
            }

        groups = {}
        ids = list(range(len(rows)))
        for k in ("family", "layout"):
            for value in sorted({r[k] for r in rows if k in r}):
                groups[value] = tally(
                    torch.tensor([r.get(k) == value for r in rows], device=y.device)
                )
        groups["all"] = tally(torch.ones(len(rows), dtype=torch.bool, device=y.device))
        if "layout" in rows[0]:
            by_ep = {}
            for i in ids:
                by_ep.setdefault(rows[i]["episode"], []).append(i)
            groups["all_four_books"] = {
                "correct": sum(bool(good[ix].all()) for ix in by_ep.values()),
                "episodes": len(by_ep),
            }
        return groups


def loss(head, bank, ix):
    means, valid, y, _ = bank
    pred = head(means[ix], valid[ix])
    labels = y[ix]
    reachable = F.pad(valid[ix], (1, 0), value=True).gather(1, labels)
    return F.cross_entropy(pred[reachable], labels[reachable])


@torch.inference_mode()
def verify_export(model, head, bank, rows, device):
    # Exercise the inference entry point and compare actual byte spans to the cached scorer.
    for i in range(0, len(rows), max(1, len(rows) // 20)):
        row = rows[i]
        x, g, y, days, fields = collate([row], device)
        published = model.publish(x, g)
        expected = head(bank[0][i : i + 1], bank[1][i : i + 1]).argmax(-1)[0]
        for j in range(len(expected)):
            d, f = days[:, j : j + 1], fields[:, j : j + 1]
            actual = model.extract(published, d, f, row["body"], row["offsets"])
            right = int(y[0, j, 2])
            left = int(y[0, j, 1])
            gold = (
                None
                if left < 0
                else [row["offsets"][left][0], row["offsets"][right][1]]
            )
            predicted_ok = int(expected[j]) == int(bank[2][i, j]) and (
                gold is None or bool(bank[3][i, j])
            )
            if ((actual["span"] if actual else None) == gold) != predicted_ok:
                raise ValueError("Cached readout disagrees with live extraction")


def fit(run, device):
    cfg = read(DESIGN)
    paths = {
        "fresh_fit": run / "fit.pt",
        "fresh_dev": run / "development.pt",
        "old_fit": REHEARSAL / "fit.pt",
        "retention": REHEARSAL / "confirmation.pt",
    }
    hashes = {k: file_hash(v) for k, v in paths.items()}
    if (hashes["old_fit"], hashes["retention"]) != (
        HASHES["fit"],
        HASHES["confirmation"],
    ):
        raise ValueError("Rehearsal inventory changed")
    template = load(BASE / "reader.pt")
    parent = SpanPolicy.from_bundle(template).to(device).eval()
    inputs = {}
    for key, path in paths.items():
        ds = load(path)
        if key.startswith("fresh") and (
            ds["provenance"]["design"] != file_hash(DESIGN)
            or ds["provenance"]["part"]
            != ("fit" if key == "fresh_fit" else "development")
        ):
            raise ValueError("Unexpected handbook partition")
        rows = ds["rows"]
        if key == "old_fit":
            rows = [r for r in rows if r["family"] in ("ordinary", "archive")]
        inputs[key] = (
            features(rows, parent, device),
            [
                {k: r[k] for k in ("family", "layout", "episode") if k in r}
                for r in rows
            ],
        )
    old, new = inputs["old_fit"][0], inputs["fresh_fit"][0]
    outcomes = {}

    def assess(head):
        return {k: metrics(head, *inputs[k]) for k in ("fresh_dev", "retention")}

    for arm in ("parent", "rehearsal", "mixed"):
        head = SentenceDecision(parent).to(device)
        if arm == "parent":
            outcomes[arm] = assess(head)
            continue
        folder = run / arm
        folder.mkdir(exist_ok=True)
        opt = torch.optim.AdamW(head.parameters(), lr=0.0003)
        prov = {
            "design": file_hash(DESIGN),
            "source": file_hash(Path(__file__)),
            "banks": hashes,
            "arm": arm,
            "parent": file_hash(BASE / "reader.pt"),
        }
        last = folder / "last.pt"
        start = restore_checkpoint(last, head, opt, prov) if last.exists() else 0
        for step in range(start + 1, cfg["updates"] + 1):
            rng = torch.Generator().manual_seed(cfg["seed"] + step)
            a = torch.randint(len(old[0]), (12,), generator=rng).to(device)
            second = old if arm == "rehearsal" else new
            b = torch.randint(len(second[0]), (12,), generator=rng).to(device)
            opt.zero_grad(set_to_none=True)
            objective = (loss(head, old, a) + loss(head, second, b)) * 0.5
            objective.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = 0.00003 + 0.00027 * (1 - step / cfg["updates"])
            opt.step()
            if step % cfg["checkpoint_interval"] == 0:
                save_checkpoint(last, head, opt, step, prov)
        export = deepcopy(template)
        for name, value in head.state_dict().items():
            export["weights"][name] = value.cpu()
        atomic_save(export, folder / "reader.pt")
        restored = SpanPolicy.from_bundle(load(folder / "reader.pt")).to(device).eval()
        verify_export(
            restored,
            head,
            inputs["fresh_dev"][0],
            load(paths["fresh_dev"])["rows"],
            device,
        )
        outcomes[arm] = {
            **assess(head),
            "provenance": prov,
            "reader": file_hash(folder / "reader.pt"),
            "updates": cfg["updates"],
            "trainable": sum(p.numel() for p in head.parameters()),
        }
        print("Completed", arm, flush=True)
    write_json(ROOT / "results/default-rule-training.json", outcomes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    with (args.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args.run, args.device)
