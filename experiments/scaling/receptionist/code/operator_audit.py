"""Check that each reader saw the same caller, retrieval request and handbook edition."""

import argparse
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, write_json
from .default_rule_fit import HASHES, REHEARSAL
from .evidence import SpanPolicy
from .governing_fit import assess
from .listener_review import read
from .measure import abstains
from .operator_fit import PARENT
from .weekday_states import load


def audit_panel(run, folders, expected):
    rows = {}
    for folder in folders:
        entries = {}
        for path in sorted((run / folder).glob("*.json")):
            if path.name == "provenance.json":
                continue
            items = read(path)
            for i, item in enumerate(items if isinstance(items, list) else [items]):
                wav = (
                    path.parent / item["wav"]
                    if "wav" in item
                    else path.with_suffix(".wav")
                )
                if file_hash(wav) != item["sha256"]:
                    raise ValueError(f"Changed audio in {wav}")
                trace = item["trace"]
                entries[path.name, i] = (
                    item["input"],
                    item["gold"],
                    item.get("body"),
                    item.get("tag", item.get("edit")),
                    item.get("instruction"),
                    tuple(
                        trace.get(k)
                        for k in (
                            "query",
                            "candidates",
                            "address",
                            "source",
                            "version",
                            "section",
                            "field",
                            "site",
                            "day",
                        )
                    ),
                )
        if len(entries) != expected:
            raise ValueError(f"Incomplete panel in {folder}")
        if rows and entries != rows:
            raise ValueError(f"Caller, handbook or retrieval differed in {folder}")
        rows = entries
    return {
        "trials_per_reader": len(rows),
        "readers": len(folders),
        "wav_hashes": len(rows) * len(folders),
    }


@torch.inference_mode()
def routing(run):
    path = REHEARSAL / "confirmation.pt"
    if file_hash(path) != HASHES["confirmation"]:
        raise ValueError("Earlier-domain confirmation changed")
    rows = load(path)["rows"]
    model = SpanPolicy.from_bundle(load(run / "enhanced/reader.pt")).eval()
    routes = {"ordinary": 0, "operator": 0, "parent": 0}
    for row in rows:
        x, g = row["x"][None].float(), row["g"][None]
        ordinary = model.ordinary(x, g)[0].item() > 0
        operator = model.operator(x, g)[0].argmax().item() > 0
        route = "ordinary" if ordinary else "operator" if operator else "parent"
        routes[route] += 1
    model.ordinary.gate[-1].weight.zero_()
    model.ordinary.gate[-1].bias.fill_(-100)
    ordinary_off = assess(model, rows, "cpu")["all"]
    model.operator.locate.weight.zero_()
    model.operator.locate.bias.fill_(-100)
    both_off = assess(model, rows, "cpu")["all"]
    parent_score = read(ROOT / "results/operator-retention.json")["parent"]["earlier"]
    if both_off != parent_score:
        raise ValueError("Switching both heads off did not recover the parent")
    return {
        "books": len(rows),
        "selected": routes,
        "ordinary_disabled": ordinary_off,
        "both_disabled": both_off,
    }


def audit(run):
    out = {}
    for panel, arms, total in (
        ("spoken", ("parent", "direct", "factored", "enhanced"), 240),
        ("human", ("operator-factored", "operator-enhanced"), 144),
        ("crossed", ("factored", "expanded"), 192),
    ):
        out[panel] = audit_panel(run, [Path(panel) / arm for arm in arms], total)
    weights = load(PARENT)["weights"]
    out["checkpoint_steps"] = {}
    for arm in ("direct", "factored", "transfer/factored", "combined"):
        trained = load(run / arm / "last.pt")
        exported = load(run / arm / "reader.pt")["weights"]
        if any(not torch.equal(v, exported[k]) for k, v in weights.items()):
            raise ValueError("A frozen parent tensor changed")
        if trained["step"] != 6000 or not trained["optimizer"]["state"]:
            raise ValueError("Incomplete training checkpoint")
        out["checkpoint_steps"][arm] = trained["step"]
    expanded = load(run / "transfer/factored/reader.pt")["weights"]
    ordinary = load(run / "combined/reader.pt")["weights"]
    combined = load(run / "enhanced/reader.pt")["weights"]
    if set(ordinary) != set(combined) or any(
        not torch.equal(v, (ordinary if k.startswith("ordinary.") else expanded)[k])
        for k, v in combined.items()
    ):
        raise ValueError("Combined readout differs from its training weights")
    out["parent_tensors_preserved"] = len(weights)
    folder = run / "human/operator-enhanced"
    by_request = {}
    for path in folder.glob("*.json"):
        if path.name != "provenance.json":
            row = next(v for v in read(path) if v["edit"] == "deleted")
            count = by_request.setdefault(
                row["trace"].get("field"), {"calls": 0, "spoken_abstentions": 0}
            )
            count["calls"] += 1
            count["spoken_abstentions"] += abstains(row["heard"])
    out["human_deleted_by_recognized_field"] = by_request
    out["earlier_routing"] = routing(run)
    write_json(ROOT / "results/operator-audit.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    audit(p.parse_args().run)
