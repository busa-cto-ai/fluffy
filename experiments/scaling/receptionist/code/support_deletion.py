"""Matched deletions isolate whether the evidence reader recognizes a missing fact."""

import argparse
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash

from .corpus import (
    DAYS,
    FIELD_FORMS,
    FIELDS,
    ROOT,
    SERVICES,
    partition,
    schedule,
    write_json,
)
from .evidence import SpanPolicy, TextWorker
from .fact_rank_data import DESIGN as RANK_DESIGN
from .fact_rank_data import interleave
from .listener_review import read
from .passage_context import VALUE, status_pair
from .reasoning_data import BASE
from .support_ranker import SupportRanker

DESIGN = ROOT / "data/support-deletion.json"


def remove_field(text, key, field, split):
    a, b = key["span"]
    for forms in FIELD_FORMS[split]:
        prefix, suffix = forms[field].split("{}")
        lo, hi = a - len(prefix), b + len(suffix)
        if text[lo:hi] == forms[field].format(key["value"]) and text[lo - 2 : lo] in (
            ": ",
            ", ",
        ):
            break
    else:
        raise ValueError("Cannot locate the requested field in its current rule")
    if text[hi : hi + 2] == ", ":
        hi += 2
    elif text[lo - 2 : lo] == ", ":
        lo -= 2
    else:
        raise ValueError("The rule needs at least one surviving field")
    return text[:lo] + text[hi:], lo, hi


def triplets(part):
    cfg = read(DESIGN)[part]
    split = "development" if part == "fresh" else "train"
    markers = read(RANK_DESIGN)[part]["markers"]
    for i in range(cfg["count"]):
        ep = cfg["start"] + i * 64
        field = i % len(FIELDS)
        rng = random.Random(f"support-deletion/{ep}")
        for identity in range(ep, ep + 64):
            site = identity % len(SERVICES)
            body, keys = schedule(split, identity, 1, site, omit_exception_field=True)
            choices = [
                (day, other)
                for day in range(len(DAYS))
                for other in range(len(FIELDS))
                if other != field
                and all(
                    keys[day, f] and keys[day, f]["rule"] == "exception"
                    for f in (field, other)
                )
            ]
            if choices:
                break
        else:
            raise ValueError("No supported exception with a second factual field")
        day, other = rng.choice(choices)
        arms = status_pair(
            split,
            identity,
            body,
            keys,
            markers=markers[i % len(markers)],
            suffix=bool(i // len(markers) % 2),
        )
        text, answers, stale = list(arms)[(i // 2) % 2]
        text, answers, _ = interleave(identity, text, answers, stale)
        target = answers[day, field]
        missing, _, _ = remove_field(text, target, field, split)
        control, lo, hi = remove_field(text, answers[day, other], other, split)
        if not (target["span"][1] <= lo or target["span"][0] >= hi):
            raise ValueError("Control deletion overlaps the requested fact")
        shift = hi - lo if target["span"][0] >= hi else 0
        shifted = [x - shift for x in target["span"]]
        if control[slice(*shifted)] != target["value"] or any(
            partition(v) != split for v in VALUE.findall(text)
        ):
            raise ValueError(
                "Support control changed an unrelated value or crossed partitions"
            )
        yield {
            "episode": identity,
            "site": site,
            "day": day,
            "field": field,
            "other": other,
            "arms": [
                ("intact", text, target["span"]),
                ("requested_deleted", missing, None),
                ("other_deleted", control, shifted),
            ],
        }


@torch.inference_mode()
def run(part, folder, device):
    cfg = read(DESIGN)
    reader = Path(cfg["reader"])
    if file_hash(reader) != cfg["reader_sha256"]:
        raise ValueError("Unexpected listwise reader")
    model = (
        SpanPolicy.from_bundle(
            torch.load(reader, map_location="cpu", weights_only=True)
        )
        .to(device)
        .eval()
    )
    encoder = TextWorker("modern", device, directory=BASE / "modernbert")
    result = []
    contexts = []
    for row in triplets(part):
        estimates = {}
        for arm, body, gold in row["arms"]:
            x, g, offsets = encoder.encode(
                body, title=f"{SERVICES[row['site']].capitalize()} visitor schedule"
            )
            bank = model.publish(x[None].float().to(device), g[None].to(device))
            day, field = [
                F.one_hot(torch.tensor([[row[k]]], device=device), n).float()
                for k, n in (("day", len(DAYS)), ("field", len(FIELDS)))
            ]
            scores, left, right = model(bank, day, field)
            contexts.append(SupportRanker.support_context(bank, scores)[0, 0].cpu())
            best, group = scores[0, 0, 1:].max(0)
            same = bank[-1][0] == group
            a = int(left[0, 0].masked_fill(~same, -1e4).argmax())
            pos = torch.arange(len(g), device=device)
            b = int(
                right[0, 0]
                .masked_fill(~same | (pos < a) | (pos > a + 9), -1e4)
                .argmax()
            )
            span = [offsets[a][0], offsets[b][1]]
            estimates[arm] = {
                "margin": float(best - scores[0, 0, 0]),
                "span": span,
                "chosen_text": body[slice(*span)],
                "target": gold,
                "exact": gold is not None and list(gold) == span,
            }
        result.append(
            {**{k: v for k, v in row.items() if k != "arms"}, "arms": estimates}
        )
    trace = folder / (part + ".json")
    write_json(trace, result)
    bank = folder / (part + ".pt")
    tmp = bank.with_suffix(".tmp")
    torch.save(
        {
            "context": torch.stack(contexts).reshape(len(result), 3, -1),
            "trace": file_hash(trace),
            "reader": file_hash(reader),
            "recipe": file_hash(DESIGN),
            "generator": file_hash(Path(__file__)),
            "encoder": file_hash(BASE / "modernbert/model.safetensors"),
            "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
        },
        tmp,
    )
    tmp.replace(bank)
    return result


def score(rows, cutoff):
    correct = removed = intact = other = refused = 0
    for r in rows:
        a, b, c = [
            r["arms"][k] for k in ("intact", "requested_deleted", "other_deleted")
        ]
        hit1 = a["margin"] > cutoff and a["exact"]
        absent = b["margin"] <= cutoff
        hit2 = c["margin"] > cutoff and c["exact"]
        intact += hit1
        removed += absent
        other += hit2
        refused += int(a["margin"] <= cutoff) + int(c["margin"] <= cutoff)
        correct += hit1 and absent and hit2
    return {
        "handbooks": len(rows),
        "intact_exact": intact,
        "missing_abstained": removed,
        "control_exact": other,
        "false_refusals_on_supported": refused,
        "complete_triplets": correct,
    }


def choose(rows):
    margins = {a["margin"] for r in rows for a in r["arms"].values()}
    candidates = {0, *margins, math.nextafter(min(margins), -math.inf)}
    native = score(rows, 0)

    def rank(c):
        r = score(rows, c)
        return (
            r["missing_abstained"] >= native["missing_abstained"],
            r["complete_triplets"],
            r["missing_abstained"],
            -abs(c),
            c,
        )

    return max(candidates, key=rank)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--fit-data",
        action="store_true",
        help="Prepare the separate support-head training bank",
    )
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.fit_data:
        run("fit", args.folder, args.device)
        raise SystemExit(0)
    cal = run("calibration", args.folder, args.device)
    threshold = choose(cal)
    fresh = run("fresh", args.folder, args.device)
    write_json(
        ROOT / "results/support-deletion-control.json",
        {
            "scope": "Known weekday and field; independent editorial interventions on fictional handbooks. A scalar offset applies to the frozen reader's null decision.",
            "design": file_hash(DESIGN),
            "reader": read(DESIGN)["reader_sha256"],
            "encoder": file_hash(BASE / "modernbert/model.safetensors"),
            "threshold": threshold,
            "calibration": {"native": score(cal, 0), "fitted": score(cal, threshold)},
            "fresh": {"native": score(fresh, 0), "fitted": score(fresh, threshold)},
            "traces": {
                k: file_hash(args.folder / (k + ".json"))
                for k in ("calibration", "fresh")
            },
        },
    )
