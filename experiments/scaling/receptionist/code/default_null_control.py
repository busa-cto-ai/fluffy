"""Compare sentence training with calibrating the original reader's willingness to abstain."""

import argparse
from pathlib import Path

import torch

from .corpus import FIELDS, ROOT, write_json
from .default_rules import document
from .evidence import SpanPolicy, TextWorker, collate, label_bank
from .listener_review import read
from .reasoning_data import BASE
from .weekday_states import load


@torch.inference_mode()
def table(rows, reader):
    margins, word_exact, present = [], [], []
    for row in rows:
        x, g, y, days, fields = collate([row], "cpu")
        bank = reader.publish(x, g)
        sent, left, right = reader(bank, days, fields)
        written, best = sent[0, :, 1:].masked_fill(~bank[3][0], -torch.inf).max(-1)
        # On a tie the production argmax chooses null (slot zero).
        margins.append(written - sent[0, :, 0])
        inside = g[:, None] == best[:, None]
        a = left.masked_fill(~inside, -1e4).argmax(-1)
        ix = torch.arange(x.shape[1])
        b = right.masked_fill(
            ~(inside & (ix >= a[:, :, None]) & (ix <= a[:, :, None] + 9)), -1e4
        ).argmax(-1)
        word_exact.append(
            (best == y[0, :, 0]) & (a[0] == y[0, :, 1]) & (b[0] == y[0, :, 2])
        )
        present.append(y[0, :, 0] >= 0)
    return tuple(torch.stack(parts) for parts in (margins, word_exact, present))


def choose(margin, exact, supported, minimum_null):
    # Enumerate every distinct decision in calibration. When equally accurate,
    # prefer more correct nulls, then the smallest departure from production.
    finite = margin[margin.isfinite()]
    cutoffs = torch.cat([finite, finite.min().reshape(1) - 1, torch.zeros(1)]).unique()
    choices = margin.reshape(1, -1) > cutoffs[:, None]
    correct = (choices & exact.flatten() & supported.flatten()).sum(-1)
    null = (~choices & ~supported.flatten()).sum(-1)
    feasible = (null >= minimum_null).nonzero().flatten().tolist()
    best = max(
        feasible, key=lambda i: (int(correct[i]), int(null[i]), -abs(float(cutoffs[i])))
    )
    return float(cutoffs[best])


def counts(t, thresholds):
    margins, exact, supported = t
    selected = margins > thresholds
    return {
        "exact": int((selected & exact & supported).sum()),
        "supported": int(supported.sum()),
        "null": int((~selected & ~supported).sum()),
        "missing": int((~supported).sum()),
    }


def run_study(run):
    worker = TextWorker("modern", "cpu", directory=BASE / "modernbert")
    calibration = []
    for ep in range(80000, 80048):
        for rev in (1, 2):
            _, site, body, gold = document("fit", ep, rev, "default")
            x, g, offsets = worker.encode(
                body, title=site.capitalize() + " visitor schedule"
            )
            calibration.append(label_bank(body, gold, x, g, offsets))
    parent = SpanPolicy.from_bundle(load(BASE / "reader.pt")).eval()
    mixed = SpanPolicy.from_bundle(load(run / "mixed/reader.pt")).eval()
    p, m = table(calibration, parent), table(calibration, mixed)
    zero = torch.zeros(1)
    cut = choose(*p, counts(m, zero)["null"])
    field_cut = []
    for i in range(len(FIELDS)):
        field_cut.append(
            choose(
                *(x[:, i::3] for x in p),
                counts(tuple(x[:, i::3] for x in m), zero)["null"],
            )
        )
    thresholds = torch.tensor(field_cut).repeat(5)

    def compare(a, b):
        return {
            "parent": counts(a, zero),
            "shared_offset": counts(a, cut),
            "per_field_offsets": counts(a, thresholds),
            "trained": counts(b, zero),
        }

    out = {
        "calibration": "48 separate synthetic training-vocabulary default-rule schedules, each in two editions. Select offsets matching at least the trained reader's calibration missing-field null count.",
        "offsets": {
            "shared": cut,
            "per_field": dict(zip(FIELDS, field_cut, strict=True)),
        },
        "calibration_scores": compare(p, m),
    }
    rows = load(run / "development.pt")["rows"]
    for layout in ("default", "daily"):
        subset = [r for r in rows if r["layout"] == layout]
        out[layout] = compare(table(subset, parent), table(subset, mixed))
        for role, arm in (("parent", "parent"), ("trained", "mixed")):
            expected = read(ROOT / "results/default-rule-training.json")[arm][
                "fresh_dev"
            ][layout]
            if any(out[layout][role][k] != expected[k] for k in ("exact", "null")):
                raise ValueError(
                    "Threshold control diverges from live unmodified scores"
                )
    write_json(ROOT / "results/default-null-control.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    run_study(p.parse_args().run)
