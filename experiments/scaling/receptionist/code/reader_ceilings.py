"""Localize edition, sentence and span errors on previously unused handbook identities."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, SERVICES, partition, schedule, write_json
from .evidence import SpanPolicy, TextWorker, collate, label_bank
from .fact_rank_data import interleave
from .listener_review import read
from .passage_context import VALUE, status_pair
from .reasoning_data import BASE
from .voice_text import reply

DESIGN = ROOT / "data/reader-ceilings.json"


def cases(cfg):
    for i in range(cfg["handbooks"]):
        ep = cfg["first_identity"] + i
        cycle, marker = divmod(i, len(cfg["markers"]))
        site = (cycle + marker) % len(SERVICES)
        body, gold = schedule(
            "development", ep, 1, site, omit_exception_field=bool(cycle // 2 % 2)
        )
        values = None
        for rev, (text, keys, stale) in enumerate(
            status_pair(
                "development",
                ep,
                body,
                gold,
                markers=cfg["markers"][marker],
                suffix=bool(cycle % 2),
            )
        ):
            text, keys, stale = interleave(ep, text, keys, stale)
            visible = Counter(VALUE.findall(text))
            if (
                not visible
                or any(partition(v) != "development" for v in visible)
                or (values is not None and visible != values)
            ):
                raise ValueError("Edition swap changed the set of factual values")
            values = visible
            if list(keys) != [
                (d, f) for d in range(len(DAYS)) for f in range(len(FIELDS))
            ]:
                raise ValueError("Unexpected schedule slots")
            yield ep, rev, site, marker, text, keys, stale


def token_span(group, left, right, groups, offsets):
    if group < 0:
        return None
    valid = groups == group
    a = int(left.masked_fill(~valid, -1e4).argmax())
    pos = torch.arange(len(groups), device=groups.device)
    b = int(right.masked_fill(~valid | (pos < a) | (pos > a + 9), -1e4).argmax())
    return [offsets[a][0], offsets[b][1]]


def summarize(rows):
    results = {}
    for arm in ("native", "suppress_obsolete", "gold_sentence"):
        counts = Counter()
        pairs = defaultdict(list)
        for row in rows:
            value = row[arm]
            target = row["gold"]
            present = target is not None
            prefix = "supported" if present else "missing"
            exact = value == target
            outcome = reply(row["field"], row["body_value"][arm])
            wants = reply(row["field"], row["expected_value"])
            counts[prefix] += 1
            counts[prefix + "_exact_span"] += exact
            counts[prefix + "_correct_reply"] += outcome == wants
            if value is not None:
                counts["obsolete_selections"] += row["obsolete"][arm]
            if present:
                counts["selected_correct_sentence"] += row["correct_sentence"][arm]
            pairs[row["episode"], row["day"], row["field"]].append(
                (present, exact, outcome == wants)
            )
        for pair in pairs.values():
            if len(pair) != 2 or pair[0][0] != pair[1][0]:
                raise ValueError("Missing counterfactual edition")
            kind = "supported" if pair[0][0] else "missing"
            counts[kind + "_pairs"] += 1
            counts[kind + "_both_exact"] += all(x[1] for x in pair)
            counts[kind + "_both_replies"] += all(x[2] for x in pair)
        results[arm] = dict(counts)
    return results


@torch.inference_mode()
def evaluate(run, device):
    cfg = read(DESIGN)
    referral = read(ROOT / "results/response-support-development.json")
    native = read(ROOT / "data/support-deletion.json")
    paths = {
        "active": BASE / "reader.pt",
        "fact_rank": Path(native["reader"]),
        "response_support": Path(referral["reader_path"]),
    }
    if (
        file_hash(paths["fact_rank"]) != native["reader_sha256"]
        or file_hash(paths["response_support"]) != referral["reader_sha256"]
    ):
        raise ValueError("The selected reader changed")
    models = {
        k: SpanPolicy.from_bundle(torch.load(p, weights_only=True, map_location="cpu"))
        .to(device)
        .eval()
        for k, p in paths.items()
    }
    encoder = TextWorker("modern", device, directory=BASE / "modernbert")
    rows = {k: [] for k in models}
    manifest = []
    for ep, rev, site, marker, text, keys, obsolete in cases(cfg):
        x, g, offsets = encoder.encode(
            text, title=f"{SERVICES[site].capitalize()} visitor schedule"
        )
        record = label_bank(text, keys, x, g, offsets)
        x, g, labels, days, fields = collate([record], device)
        group_ids = g[0]
        starts = [
            a
            for j, (a, _) in enumerate(offsets)
            if j == 0 or group_ids[j] != group_ids[j - 1]
        ]
        stale = torch.tensor(
            [any(a <= s < b for a, b in obsolete) for s in starts], device=device
        )
        manifest.append(
            {
                "episode": ep,
                "revision": rev,
                "marker": marker,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
        for name, model in models.items():
            bank = model.publish(x, g)
            for i, ((day, field), gold) in enumerate(keys.items()):
                day_query, field_query = days[:, i : i + 1], fields[:, i : i + 1]
                score, left, right = model(bank, day_query, field_query)
                scores = score[0, 0]
                masked = scores.clone()
                masked[1:] = masked[1:].masked_fill(stale, -torch.inf)
                target = int(labels[0, i, 0])
                groups = {
                    "native": int(scores.argmax()) - 1,
                    "suppress_obsolete": int(masked.argmax()) - 1,
                    "gold_sentence": target,
                }
                spans = {
                    k: token_span(s, left[0, 0], right[0, 0], group_ids, offsets)
                    for k, s in groups.items()
                }
                if i == ep % len(keys):
                    direct = model.extract(bank, day_query, field_query, text, offsets)
                    if spans["native"] != (direct["span"] if direct else None):
                        raise ValueError(
                            "Diagnostics disagree with normal reader extraction"
                        )
                if target >= 0 and stale[target]:
                    raise ValueError("Gold span belongs to a superseded rule")
                rows[name].append(
                    {
                        "episode": ep,
                        "revision": rev,
                        "day": day,
                        "field": field,
                        "marker": marker,
                        "gold": gold["span"] if gold else None,
                        "expected_value": gold["value"] if gold else None,
                        **spans,
                        "body_value": {
                            k: text[slice(*v)] if v else None for k, v in spans.items()
                        },
                        "correct_sentence": {k: v == target for k, v in groups.items()},
                        "obsolete": {
                            k: bool(stale[v]) if v >= 0 else False
                            for k, v in groups.items()
                        },
                    }
                )
    size = cfg["handbooks"] * 2
    if (
        len(manifest) != size
        or len({r["sha256"] for r in manifest}) != size
        or any(len(v) != size * len(DAYS) * len(FIELDS) for v in rows.values())
    ):
        raise ValueError("Incomplete passage intervention matrix")
    run.mkdir(exist_ok=True, parents=True)
    write_json(run / "reader-traces.json", rows)
    write_json(run / "handbooks.json", manifest)
    write_json(
        ROOT / "results/reader-ceilings-development.json",
        {
            "scope": "Unseen development handbook identities and status descriptions. Uses known day and field. Oracle sentence masking operates on the same logits and token-boundary predictions. No microphone, retrieval or waveform is scored here.",
            "design": file_hash(DESIGN),
            "scorer": file_hash(Path(__file__)),
            "schedule": file_hash(ROOT / "code/corpus.py"),
            "edition_generator": file_hash(ROOT / "code/passage_context.py"),
            "layout_generator": file_hash(ROOT / "code/fact_rank_data.py"),
            "handbooks": cfg["handbooks"],
            "passages": size,
            "requests_per_reader": len(rows["active"]),
            "reader_weights": {k: file_hash(v) for k, v in paths.items()},
            "encoder": file_hash(BASE / "modernbert/model.safetensors"),
            "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
            "trace": file_hash(run / "reader-traces.json"),
            "manifest": file_hash(run / "handbooks.json"),
            "results": {k: summarize(v) for k, v in rows.items()},
            "native_by_wording": {
                k: [
                    summarize([r for r in v if r["marker"] == marker])["native"]
                    for marker in range(len(cfg["markers"]))
                ]
                for k, v in rows.items()
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(a.run, a.device)
