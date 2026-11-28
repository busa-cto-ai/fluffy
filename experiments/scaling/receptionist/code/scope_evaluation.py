"""Measure instruction selection, exact returned text and retention separately."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, write_json
from .default_rule_fit import HASHES, REHEARSAL
from .evidence import SpanPolicy
from .governing_fit import assess
from .instruction_scope import PREVIOUS
from .operator_transfer import measure
from .ordinary_fields_fit import assess_fields
from .scope_fit import ARMS, SOURCE
from .weekday_states import load


def checkpoint(run, arm):
    return SOURCE if arm == "original" else run / arm / "reader.pt"


@torch.no_grad()
def optimal_intercept(run, reader):
    # An intercept changes the null decision while preserving every sentence ranking.
    # Solve the balanced training loss directly to control for optimizer convergence.
    data = load(run / "features.pt")
    families = Counter(data["families"])
    w = torch.tensor([1 / families[f] for f in data["families"]], dtype=torch.float64)
    w /= w.sum()
    head = reader.operator.locate
    logits = head(data["projected"].to(head.weight.device)).squeeze(-1).cpu().double()
    mass = logits.masked_fill(~data["valid"], -torch.inf).logsumexp(-1)
    target = (data["labels"] > 0).double()
    lo, hi = -mass.max().item() - 40, -mass.min().item() + 40
    for _ in range(64):
        mid = (lo + hi) / 2
        if (w * ((mass + mid).sigmoid() - target)).sum() > 0:
            hi = mid
        else:
            lo = mid
    shift = (lo + hi) / 2
    head.bias.add_(shift)
    return shift


@torch.inference_mode()
def scoped(model, rows, device):
    totals, episodes = defaultdict(Counter), {}
    for row in rows:
        x, g = row["x"][None].float().to(device), row["g"][None].to(device)
        bank = model.publish(x, g)
        d = torch.eye(5, device=device)[None, row["day"] : row["day"] + 1]
        f = torch.eye(3, device=device)[None, row["field"] : row["field"] + 1]
        span = model.extract(bank, d, f, row["body"], row["offsets"])
        loc, _, sign, _ = model.operator(x, g)
        # If the ordinary gate wins, the instruction module has no effect.
        selected = -1 if bank[4].item() else loc.argmax().item() - 1
        routed = selected == row["sentence"]
        meaning = routed and (selected < 0 or sign.argmax().item() == row["allow"])
        exact = span == row["gold"]
        for k in ("all", row["axis"], row["edit"]):
            totals[k].update(
                rows=1, route=int(routed), meaning=int(meaning), span=int(exact)
            )
        episodes.setdefault(row["episode"], {})[row["edit"]] = (routed, meaning, exact)
    pairs = Counter()
    for v in episodes.values():
        pairs["schedules"] += 1
        for i, key in enumerate(("route", "meaning", "span")):
            pairs["opposite_" + key] += all(v[k][i] for k in ("first", "second"))
            pairs["all_" + key] += all(c[i] for c in v.values())
    return {"by_condition": dict(totals), "paired": dict(pairs)}


@torch.inference_mode()
def run_written(run, device):
    if file_hash(REHEARSAL / "confirmation.pt") != HASHES["confirmation"]:
        raise ValueError("Retention split changed")
    earlier = load(REHEARSAL / "confirmation.pt")["rows"]
    ordinary = load(PREVIOUS / "ordinary-confirmation.pt")["rows"]
    explicit = load(PREVIOUS / "transfer/confirmation.pt")["rows"]
    prose = load(Path("runs/receptionist-inheritance-01/wording/confirmation.pt"))[
        "rows"
    ]
    fresh = load(run / "confirmation.pt")["rows"]
    report = {}
    for arm in ("original", *ARMS, "optimal_threshold"):
        p = checkpoint(run, "original" if arm == "optimal_threshold" else arm)
        reader = SpanPolicy.from_bundle(load(p)).eval().to(device)
        shift = optimal_intercept(run, reader) if arm == "optimal_threshold" else None
        route = Counter()
        for r in earlier:
            x, g = r["x"][None].float().to(device), r["g"][None].to(device)
            op = reader.operator(x, g)[0].argmax().item() > 0
            plain = reader.ordinary(x, g)[0].item() > 0
            route["ordinary" if plain else "operator" if op else "parent"] += 1
        report[arm] = {
            "sha256": file_hash(p),
            **({"training_bias_shift": shift} if shift is not None else {}),
            "scope": scoped(reader, fresh, device),
            "earlier": assess(reader, earlier, device)["all"],
            "earlier_route": dict(route),
            "ordinary": assess_fields(reader, ordinary, device),
            "single_instruction": measure(reader, explicit, device),
            "prose": assess(reader, prose, device)["all"],
        }
    write_json(ROOT / "results/instruction-scope-written.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    run_written(a.run, a.device)
