"""Replace sentence status or field predictions independently during held-out evaluation."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn.functional import one_hot

from src.admission import file_hash

from .corpus import ROOT, write_json
from .evidence import SpanPolicy
from .scope_reader import sentence_means
from .weekday_states import load


@torch.inference_mode()
def evaluate(run):
    path = run / "factored/reader.pt"
    model = SpanPolicy.from_bundle(load(path)).eval()
    results = {}
    for panel in ("crossed", "novel"):
        outcomes = defaultdict(dict)
        status_hits = Counter()
        field_hits = Counter()
        for row in load(run / (panel + ".pt"))["rows"]:
            x, g = row["x"][None].float(), row["g"][None]
            means, _ = sentence_means(x, g)
            fp = model.binding.field(means).argmax(-1)[0].tolist()
            sp = model.binding.status(means).argmax(-1)[0].tolist()
            fields = row["order"]
            status = [1 if row["current"][j] else 2 for j in fields]
            for pos, f in enumerate(fields):
                s, word = row["combinations"][f]
                status_hits[(s, status[pos], sp[pos])] += 1
                field_hits[(word, f, fp[pos])] += 1
            for name in ("learned", "status", "field", "both"):
                with ExitStack() as hooks:
                    for key, gold in (("field", fields), ("status", status)):
                        if name in (key, "both"):
                            logits = one_hot(torch.tensor([gold]), 3).float()
                            handle = getattr(model.binding, key).register_forward_hook(
                                lambda _module, _args, output, value=logits: value.to(
                                    output
                                )
                            )
                            hooks.callback(handle.remove)
                    bank = model.publish(x, g)
                day = torch.eye(5)[None, row["day"] : row["day"] + 1]
                field = torch.eye(3)[None, row["field"] : row["field"] + 1]
                actual = model.extract(bank, day, field, row["body"], row["offsets"])
                book = outcomes[name].setdefault(row["episode"], [])
                book.append(actual == row["spans"][row["field"]])
        results[panel] = {
            "all_four": {
                k: sum(len(v) == 4 and all(v) for v in books.values())
                for k, books in outcomes.items()
            },
            "individual": {
                k: sum(sum(v) for v in books.values()) for k, books in outcomes.items()
            },
            "status_confusion": [
                [s, actual, pred, count]
                for (s, actual, pred), count in sorted(status_hits.items())
            ],
            "field_confusion": [
                [s, actual, pred, count]
                for (s, actual, pred), count in sorted(field_hits.items())
            ],
        }
    write_json(
        ROOT / "results/field-binding-oracle.json",
        {"reader": file_hash(path), "panels": results},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    evaluate(p.parse_args().run)
