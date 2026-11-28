"""Attribute the verifier's gains and losses across books and previously used controls."""

import argparse
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import FIELDS, ROOT, write_json
from .evidence import SpanPolicy, collate
from .listener_review import read
from .proposal_data import CONDITIONS, DESIGN, panel_books
from .proposal_fit import load, margins
from .reader_ceilings import token_span
from .voice_text import UNKNOWN, reply
from .wording_scale_fit import retention


@torch.inference_mode()
def controls(model, rows, device):
    accepted = correct = wrong = 0
    for row in rows:
        x, g, labels, day, field = collate([row], device)
        state = model.publish(x, g)
        scores, left, right = model(state, day, field)
        winners = scores[0].argmax(-1).tolist()
        for j, index in enumerate(winners):
            span = token_span(index - 1, left[0, j], right[0, j], g[0], row["offsets"])
            gold, a, b = labels[0, j].tolist()
            target = None if gold < 0 else [row["offsets"][a][0], row["offsets"][b][1]]
            selected = reply(
                j % len(FIELDS), row["body"][slice(*span)] if span else None
            )
            wanted = reply(
                j % len(FIELDS), row["body"][slice(*target)] if target else None
            )
            accepted += span is not None
            correct += span == target
            wrong += selected not in (wanted, UNKNOWN)
    return {
        "queries": len(rows) * 15,
        "accepted": accepted,
        "exact": correct,
        "wrong_facts": wrong,
    }


def audit(run, device):
    cfg = read(DESIGN)
    written = read(ROOT / "results/proposal-verification-written.json")
    path = run / "development.pt"
    if file_hash(path) != written["caches"]["development"]:
        raise ValueError("Different development proposals")
    d = load(path)["data"]
    rows = retention("calibration")
    target = d["target"][:, None]
    n = len(target) // 4
    generator = torch.Generator().manual_seed(498)
    samples = torch.randint(n, (4000, n), generator=generator)
    base_counts = {}

    def summarize(mask):
        return mask.reshape(n, 4, -1).sum((1, 2)).float()

    audio_ids = {book[0] for book, _ in panel_books()}
    panel = torch.tensor([int(ep) in audio_ids for ep in d["episode"][::4]])
    if int(panel.sum()) != 24:
        raise ValueError("Missing recorded handbook from written evaluation")
    output = {}
    for arm, weight in {
        "parent": Path(cfg["parent"]),
        **{k: run / k / "reader.pt" for k in cfg["arms"]},
    }.items():
        model = SpanPolicy.from_bundle(load(weight)).to(device).eval()
        score = (
            d["x"][..., 0]
            if arm == "parent"
            else margins(model, d, device) - model.threshold
        )
        accept = score > 0
        right = accept & d["correct"]
        wrong = accept & d["renderable"] & ~d["correct"]
        supported = d["supported"]
        target_correct = (right | (~supported & ~wrong)).gather(1, target).reshape(n, 4)
        wrong_target = wrong.gather(1, target).reshape(n, 4)
        per_book = {
            "supported_correct": summarize(right),
            "wrong_facts": summarize(wrong),
            "missing_wrong": summarize(wrong & ~supported),
            "target_all_four": target_correct.all(-1).float(),
        }
        if arm == "parent":
            base_counts = per_book
            base_accept = accept
        intervals = {}
        for k, count in per_book.items():
            diff = count - base_counts[k]
            draws = diff[samples].sum(-1)
            intervals[k] = {
                "difference": int(diff.sum()),
                "paired_book_bootstrap_95_interval": [
                    float(v) for v in draws.quantile(torch.tensor([0.025, 0.975]))
                ],
            }
        output[arm] = {
            "weights": file_hash(weight),
            "matched_24_audio_scripts_with_correct_request": {
                "correct_reply": dict(
                    zip(CONDITIONS, target_correct[panel].sum(0).tolist(), strict=True)
                ),
                "all_four": int(target_correct[panel].all(-1).sum()),
            },
            "target_spoken_text_correct": dict(
                zip(CONDITIONS, target_correct.sum(0).tolist(), strict=True)
            ),
            "target_wrong_fact": dict(
                zip(CONDITIONS, wrong_target.sum(0).tolist(), strict=True)
            ),
            "correct_values_recovered_after_parent_null": int(
                (right & ~base_accept).sum()
            ),
            "correct_values_lost_to_new_null": int(
                (~accept & d["correct"] & base_accept).sum()
            ),
            "new_wrong_facts_after_parent_null": int((wrong & ~base_accept).sum()),
            "parent_wrong_facts_suppressed": int(
                (~accept & base_accept & d["renderable"] & ~d["correct"]).sum()
            ),
            "paired_changes": intervals,
            "retention": {k: controls(model, v, device) for k, v in rows.items()},
        }
    write_json(
        ROOT / "results/proposal-verification-audit.json",
        {
            "design": file_hash(DESIGN),
            "development_books": n,
            "retention_partition": "previous calibration controls",
            "arms": output,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    audit(a.run, a.device)
