"""Matched latent-only and supervised rule selection fits with normal reader exports."""

import argparse
import fcntl
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .default_rule_fit import HASHES, REHEARSAL
from .evidence import SpanPolicy, collate, sentence_features
from .governing_data import DESIGN
from .governing_reader import GoverningHead
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load


def training_tensors(rows, device):
    means = []
    for row in rows:
        g = row["g"]
        members = g[None, None] == torch.arange(int(g.max()) + 1)[None, :, None]
        means.append(sentence_features(row["x"][None].float(), members)[0])
    owners = pad_sequence(
        [r["owners"] for r in rows], batch_first=True, padding_value=-100
    ).to(device)
    return (
        pad_sequence(means, batch_first=True).to(device),
        owners != -100,
        torch.stack([r["labels"][:, 0] + 1 for r in rows]).to(device),
        torch.stack([r["headings"] for r in rows]).to(device),
        owners,
        pad_sequence([r["fields"] for r in rows], batch_first=True).to(device),
    )


@torch.inference_mode()
def assess(model, rows, device):
    totals = {}
    books = {}
    for row in rows:
        x, g, y, d, f = collate([row], device)
        bank = model.publish(x, g)
        sent, start, end = model(bank, d, f)
        selected = sent.argmax(-1) - 1
        local = g[:, None] == selected[:, :, None]
        first = start.masked_fill(~local, -1e4).argmax(-1)
        ix = torch.arange(x.shape[1], device=device)
        last = end.masked_fill(
            ~(local & (ix >= first[:, :, None]) & (ix <= first[:, :, None] + 9)), -1e4
        ).argmax(-1)
        supported = y[:, :, 0] >= 0
        exact = (
            (selected == y[:, :, 0])
            & (first == y[:, :, 1])
            & (last == y[:, :, 2])
            & supported
        )
        null = (selected < 0) & ~supported
        all_good = bool((exact | null).all())
        for name in ("all", row.get("layout"), row.get("edit"), row.get("family")):
            if name is None:
                continue
            tally = totals.setdefault(name, [0] * 6)
            for i, n in enumerate(
                (
                    int(exact.sum()),
                    int(supported.sum()),
                    int(null.sum()),
                    int((~supported).sum()),
                    int(all_good),
                    1,
                )
            ):
                tally[i] += n
        if "layout" in row:
            books[row["episode"]] = books.get(row["episode"], True) and all_good
    names = ("exact", "supported", "null", "missing", "perfect_books", "books")
    result = {k: dict(zip(names, v, strict=True)) for k, v in totals.items()}
    if books:
        result["all_layouts_and_edits"] = {
            "correct": sum(books.values()),
            "episodes": len(books),
        }
    return result


def fit(run, device):
    cfg = read(DESIGN)
    rows = {}
    hashes = {}
    for part in ("fit", "development"):
        path = run / (part + ".pt")
        ds = load(path)
        if ds["provenance"]["part"] != part or ds["provenance"]["design"] != file_hash(
            DESIGN
        ):
            raise ValueError("Wrong partition or handbook provenance")
        rows[part] = ds["rows"]
        hashes[part] = file_hash(path)
    old = REHEARSAL / "confirmation.pt"
    if file_hash(old) != HASHES["confirmation"]:
        raise ValueError("Changed retention corpus")
    retain = load(old)["rows"]
    fitset = training_tensors(rows.pop("fit"), device)
    template = load(BASE / "reader.pt")
    out = {}
    prev = Path("runs/receptionist-default-rules-01/mixed/reader.pt")
    if (
        file_hash(prev)
        != read(ROOT / "results/default-rule-training.json")["mixed"]["reader"]
    ):
        raise ValueError("Unexpected previous reader")
    for arm in ("parent", "previous", "latent", "supervised"):
        folder = run / arm
        if arm in ("parent", "previous"):
            dest = prev if arm == "previous" else BASE / "reader.pt"
        else:
            folder.mkdir(exist_ok=True)
            torch.manual_seed(cfg["seed"])
            head = GoverningHead(template["inputs"]).to(device)
            optimizer = torch.optim.AdamW(
                head.parameters(), lr=0.0004, weight_decay=0.002
            )
            prov = {
                "design": file_hash(DESIGN),
                "data": hashes["fit"],
                "trainer": file_hash(Path(__file__)),
                "architecture": file_hash(ROOT / "code/governing_reader.py"),
                "parent": file_hash(BASE / "reader.pt"),
                "arm": arm,
            }
            last = folder / "last.pt"
            step0 = (
                restore_checkpoint(last, head, optimizer, prov) if last.exists() else 0
            )
            for step in range(step0 + 1, cfg["steps"] + 1):
                rng = torch.Generator().manual_seed(cfg["seed"] + step)
                take = torch.randint(len(fitset[0]), (cfg["batch"],), generator=rng).to(
                    device
                )
                z, valid, labels, headings, owners, fields = (v[take] for v in fitset)
                parts = head.decisions(z, valid)
                pred = head.answer(parts, valid, hard=False)
                loss = F.cross_entropy(pred.flatten(0, 1), labels.flatten())
                if arm == "supervised":
                    scope, links, presence = parts
                    loss = loss + F.cross_entropy(
                        scope.flatten(0, 1), headings.flatten()
                    )
                    loss = loss + F.cross_entropy(links[valid], owners[valid])
                    loss = loss + F.binary_cross_entropy_with_logits(
                        presence[valid], fields[valid]
                    )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    head.parameters(), 1, error_if_nonfinite=True
                )
                optimizer.param_groups[0]["lr"] = 0.00004 + 0.00036 * (
                    1 - step / cfg["steps"]
                )
                optimizer.step()
                if step % cfg["checkpoint_interval"] == 0:
                    save_checkpoint(last, head, optimizer, step, prov)
            export = deepcopy(template)
            export["governing_rule_reader"] = True
            export["weights"].update(
                {"governing." + k: v.cpu() for k, v in head.state_dict().items()}
            )
            dest = folder / "reader.pt"
            atomic_save(export, dest)
        model = SpanPolicy.from_bundle(load(dest)).to(device).eval()
        out[arm] = {
            "development": assess(model, rows["development"], device),
            "retention": assess(model, retain, device),
            "reader": file_hash(dest),
        }
        if arm in ("latent", "supervised"):
            out[arm].update(
                fit=prov,
                trainable=sum(p.numel() for p in head.parameters()),
                updates=cfg["steps"],
            )
        print("Evaluated", arm, flush=True)
    write_json(ROOT / "results/governing-rule-training.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    with (args.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args.run, args.device)
