"""Test conditional abstention, reader retention and audible handbook revisions."""

import argparse
import asyncio
import fcntl
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, write_json
from .default_rule_fit import HASHES, REHEARSAL
from .evidence import SpanPolicy
from .field_authority import DESIGN, editions
from .governing_audio import replacement
from .governing_fit import assess
from .inheritance_live import revisions
from .instruction_scope import PREVIOUS
from .listener_review import read
from .ordinary_fields_fit import assess_fields
from .retrieval import catalogue
from .scope_audio import evaluate as spoken
from .scope_evaluation import checkpoint, scoped
from .serve import handbook_app
from .voice_text import reply
from .weekday_states import load


@torch.inference_mode()
def authority(model, rows, device):
    tally = defaultdict(Counter)
    episodes = {}
    for r in rows:
        x, g = r["x"][None].float().to(device), r["g"][None].to(device)
        bank = model.publish(x, g)
        day = torch.eye(5, device=device)[r["day"]].view(1, 1, 5)
        flags = []
        for f, gold in enumerate(r["spans"]):
            field = torch.eye(3, device=device)[f].view(1, 1, 3)
            z = model.extract(bank, day, field, r["body"], r["offsets"])
            flags.append(z == gold)
            c = tally[r["edit"]]
            c["supported" if gold else "missing"] += 1
            c["correct_value" if gold else "correct_abstention"] += z == gold
            if gold:
                tok = next(
                    i
                    for i, (a, b) in enumerate(r["offsets"])
                    if a <= gold["span"][0] < b
                )
                owner = int(g[0, tok])
                decision = model(bank, day, field)[0].argmax().item() - 1
                c["correct_supporting_sentence"] += decision == owner
                forced = torch.zeros_like(bank[0])
                forced[:, owner + 1, :] = 1
                oracle = model.extract(
                    (forced, *bank[1:]), day, field, r["body"], r["offsets"]
                )
                c["correct_value_with_gold_sentence"] += oracle == gold
        entry = episodes.setdefault(r["episode"], [True, True])
        entry[0] &= flags[r["field"]]
        entry[1] &= all(flags)
    return {
        "scores": dict(tally),
        "books": len(episodes),
        "all_edits_requested": sum(v[0] for v in episodes.values()),
        "all_edits_every_field": sum(v[1] for v in episodes.values()),
    }


def evaluate(run, device, *, spans=False):
    if file_hash(REHEARSAL / "confirmation.pt") != HASHES["confirmation"]:
        raise ValueError("Changed retention set")
    older = load(REHEARSAL / "confirmation.pt")["rows"]
    scopes = load(run / "confirmation.pt")["rows"]
    facts = load(run / "authority-confirmation.pt")["rows"]
    ordinary = load(PREVIOUS / "ordinary-confirmation.pt")["rows"]
    prose = load(Path("runs/receptionist-inheritance-01/wording/confirmation.pt"))[
        "rows"
    ]
    out = {}
    conditions = (
        ("context", False, False),
        ("fields", True, False),
        ("excluded", False, True),
        ("support", True, True),
    )
    if spans:
        conditions = [(arm, False, False) for arm in ("context", "admission", "copy")]
    for name, fields, excluded in conditions:
        p = checkpoint(run, "support" if name in ("fields", "excluded") else name)
        model = SpanPolicy.from_bundle(load(p)).eval().to(device)
        if hasattr(model, "authority"):
            model.check_fields = fields
            model.check_excluded = excluded
        out[name] = {
            "reader": file_hash(p),
            "authority": authority(model, facts, device),
            "scope": scoped(model, scopes, device),
            "earlier": assess(model, older, device)["all"],
            "ordinary": assess_fields(model, ordinary, device),
            "prose": assess(model, prose, device)["all"],
        }
    path = "field-authority-spans" if spans else "instruction-scope-support"
    write_json(ROOT / f"results/{path}.json", out)


def profiles(*, familiar=False):
    books = {}
    # Prespecified Wednesday opening question. Both voices receive the same four handbooks.
    idx = 78002
    pack, directory = catalogue("development", idx, 1)
    source = directory[2][0]
    for version, r in enumerate(
        editions("confirmation", idx, read(DESIGN)), 101 if familiar else 1
    ):
        if familiar:
            from .field_wording import rewrite

            body, spans = rewrite(r, read(DESIGN), True, True)
            r = {**r, "body": body, "spans": spans}
        if (r["day"], r["field"]) != (2, 0):
            raise ValueError("Wrong question")
        span = r["spans"][0]
        gold = {
            "source": source,
            "version": version,
            "span": span,
            "answer": reply(0, span["value"] if span else None),
        }
        books[r["edit"]] = replacement(pack, gold, r["body"], version), gold
    return books


def service(engine, traces, *, endpoint_grace_ticks, familiar=False):
    return handbook_app(
        engine,
        traces,
        {e: b for e, (b, _) in profiles(familiar=familiar).items()},
        (
            "All fields current",
            "All fields retired",
            "Opening confirmed",
            "Opening retired",
        ),
        "Ask when the library opens on Wednesday after each handbook change.",
        endpoint_grace_ticks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "task",
        choices=(
            "written",
            "spans",
            "spoken",
            "spoken-copy",
            "browser-context",
            "browser-support",
            "browser-copy",
            "browser-copy-familiar",
        ),
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / ("support-" + a.task + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.task in ("written", "spans"):
            evaluate(a.run, a.device, spans=a.task == "spans")
        elif a.task in ("spoken", "spoken-copy"):
            spoken(a.run, "support" if a.task == "spoken" else "copy", a.device)
        else:
            arm = a.task.split("-")[1]
            familiar = a.task.endswith("-familiar")
            panel = arm + ("-familiar" if familiar else "")
            asyncio.run(
                revisions(
                    a.run,
                    a.device,
                    checkpoint(a.run, arm),
                    a.run / "status-browser" / panel,
                    partial(profiles, familiar=familiar),
                    partial(service, familiar=familiar),
                    "field-authority-browser-" + panel,
                )
            )
