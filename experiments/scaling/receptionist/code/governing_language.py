"""Scale training wording while matching each underlying source-document draw."""

import argparse
import fcntl
import random
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .default_rule_fit import HASHES, REHEARSAL
from .evidence import SpanPolicy, TextWorker, label_bank
from .governing_data import DESIGN
from .governing_fit import assess, training_tensors
from .governing_reader import GoverningHead
from .governing_wording import factors, rewrite
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

LANGUAGE = ROOT / "data/governing-language.json"


def edited_document(ep, layout, edit, part, variant, language):
    split = "fit" if part == "fit" else "development"
    rng = random.Random(f"governing-language/{part}/{ep}/{variant}")
    heads = [rng.choice(v) for v in language[part + "_headings"]]
    fields = [rng.choice(v) for v in language[part + "_fields"]]
    return rewrite(
        split, ep, layout, edit, True, True, heading_forms=heads, field_forms=fields
    )


def encode(run, src, device):
    cfg = read(DESIGN)
    lang = read(LANGUAGE)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    data = load(src / "fit.pt")
    variants = []
    # Compact sentence features keep the augmented fit independent of microphone or speaker labels.
    original = training_tensors(data["rows"], "cpu")[0]
    variants.append(original)
    for v in range(lang["variants"]):
        features = []
        for r in data["rows"]:
            q = edited_document(r["episode"], r["layout"], r["edit"], "fit", v, lang)
            x, g, offsets = worker.encode(
                q["body"], title=q["site"].capitalize() + " visitor schedule"
            )
            row = {**r, **label_bank(q["body"], q["gold"], x, g, offsets)}
            if (
                not torch.equal(row["labels"][:, 0], r["labels"][:, 0])
                or len(r["owners"]) != int(g.max()) + 1
            ):
                raise ValueError("Wording edit changed the labeled rule")
            features.append(training_tensors([row], "cpu")[0][0])
        variants.append(torch.nn.utils.rnn.pad_sequence(features, batch_first=True))
    fresh = []
    for ep in range(lang["fresh_start"], lang["fresh_start"] + lang["fresh_episodes"]):
        for layout in cfg["layouts"]:
            for edit in cfg["edits"]:
                q = edited_document(ep, layout, edit, "fresh", 0, lang)
                x, g, offsets = worker.encode(
                    q["body"], title=q["site"].capitalize() + " visitor schedule"
                )
                r = label_bank(q["body"], q["gold"], x, g, offsets)
                r.update(
                    episode=ep,
                    layout=layout,
                    edit=edit,
                    headings=torch.tensor(q["headings"]) + 1,
                    owners=torch.tensor(q["owners"]) + 1,
                    fields=torch.tensor(q["fields"], dtype=torch.float32),
                )
                fresh.append(r)
    atomic_save(
        {
            "features": torch.stack(variants),
            "fresh": fresh,
            "provenance": provenance(src),
        },
        run / "rewrites.pt",
    )


def provenance(src):
    return {
        "design": file_hash(DESIGN),
        "language": file_hash(LANGUAGE),
        "original": file_hash(src / "fit.pt"),
        "rewrite": file_hash(ROOT / "code/governing_wording.py"),
        "source": file_hash(Path(__file__)),
        "encoder": file_hash(BASE / "modernbert/model.safetensors"),
        "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
    }


def fit(run, src, device):
    cfg = read(DESIGN)
    bank = load(run / "rewrites.pt")
    if bank["provenance"] != provenance(src):
        raise ValueError("Rewritten features differ from registered input")
    variants = bank.pop("features").to(device)
    orig, valid, labels, scope, owner, field = training_tensors(
        load(src / "fit.pt")["rows"], device
    )
    if not torch.equal(orig, variants[0]):
        raise ValueError("Original feature bank differs")
    del orig
    template = load(BASE / "reader.pt")
    torch.manual_seed(cfg["seed"])
    head = GoverningHead(template["inputs"]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0004, weight_decay=0.002)
    prov = {
        **bank["provenance"],
        "banks": file_hash(run / "rewrites.pt"),
        "parent": file_hash(BASE / "reader.pt"),
        "architecture": file_hash(ROOT / "code/governing_reader.py"),
    }
    last = run / "last.pt"
    begin = restore_checkpoint(last, head, optimizer, prov) if last.exists() else 0
    for step in range(begin + 1, cfg["steps"] + 1):
        rng = torch.Generator().manual_seed(cfg["seed"] + step)
        take = torch.randint(variants.shape[1], (cfg["batch"],), generator=rng).to(
            device
        )
        variant = torch.randint(len(variants), (cfg["batch"],), generator=rng).to(
            device
        )
        v = valid[take]
        parts = head.decisions(variants[variant, take], v)
        pred = head.answer(parts, v, hard=False)
        loss = F.cross_entropy(pred.flatten(0, 1), labels[take].flatten())
        loss = loss + F.cross_entropy(parts[0].flatten(0, 1), scope[take].flatten())
        loss = loss + F.cross_entropy(parts[1][v], owner[take][v])
        loss = loss + F.binary_cross_entropy_with_logits(parts[2][v], field[take][v])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = 0.00004 + 0.00036 * (1 - step / cfg["steps"])
        optimizer.step()
        if step % cfg["checkpoint_interval"] == 0:
            save_checkpoint(last, head, optimizer, step, prov)
    export = deepcopy(template)
    export["governing_rule_reader"] = True
    export["weights"].update(
        {"governing." + k: v.cpu() for k, v in head.state_dict().items()}
    )
    atomic_save(export, run / "reader.pt")
    if file_hash(REHEARSAL / "confirmation.pt") != HASHES["confirmation"]:
        raise ValueError("Changed retention set")
    retention = load(REHEARSAL / "confirmation.pt")["rows"]
    development = load(src / "development.pt")["rows"]
    results = {}
    for arm, path in (
        ("previous", Path("runs/receptionist-default-rules-01/mixed/reader.pt")),
        ("supervised", src / "supervised/reader.pt"),
        ("augmented", run / "reader.pt"),
    ):
        model = SpanPolicy.from_bundle(load(path)).to(device).eval()
        results[arm] = {
            "fresh": assess(model, bank["fresh"], device),
            "reader": file_hash(path),
        }
        if arm == "augmented":
            results[arm].update(
                development=assess(model, development, device),
                retention=assess(model, retention, device),
                fresh_decisions=factors(model, bank["fresh"], device),
                development_decisions=factors(model, development, device),
                updates=cfg["steps"],
                provenance=prov,
            )
    write_json(ROOT / "results/governing-rule-language.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    src = a.run
    run = src / "augmented"
    run.mkdir(exist_ok=True)
    with (run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (run / "rewrites.pt").exists():
            encode(run, src, a.device)
        fit(run, src, a.device)
