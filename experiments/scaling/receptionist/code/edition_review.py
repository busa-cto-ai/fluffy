"""Calibrate a late edition filter and verify it on new handbooks and spoken requests."""

import argparse
import fcntl
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import FIELDS, ROOT, SERVICES, write_json
from .evidence import SpanPolicy, TextWorker, collate, label_bank
from .fact_rank_fit import REHEARSAL
from .listener_review import read
from .reader_ceilings import cases
from .reasoning_data import BASE
from .reasoning_review import microphone
from .refine_voice import atomic_save
from .support_audio import completed
from .voice_text import UNKNOWN, reply

DESIGN = ROOT / "data/edition-filter.json"
RESULT = ROOT / "results/edition-filter-development.json"


@torch.inference_mode()
def decisions(model, row, device, thresholds, challenger=None):
    x, g, labels, days, fields = collate([row], device)
    bank = model.publish(x, g)
    # Each query has the same shape as the spoken-request entry point.
    out = [
        model(bank, days[:, i : i + 1], fields[:, i : i + 1])
        for i in range(days.shape[1])
    ]
    scores, left, right = (torch.cat(v, dim=1)[0] for v in zip(*out, strict=True))
    cutoff = torch.tensor(
        [torch.inf if t is None else t for t in thresholds], device=device
    )
    stale = bank[0][0, 1:, -1] > cutoff[:, None]
    written = scores[None, :, 1:].masked_fill(stale[:, None], -torch.inf)
    choices = (
        torch.cat(
            (scores[None, :, :1].expand(len(cutoff), -1, -1), written), -1
        ).argmax(-1)
        - 1
    )
    if challenger is not None:
        other = challenger.publish(x, g)
        got = []
        for i in range(days.shape[1]):
            got.append(
                challenger.extract(
                    other,
                    days[:, i : i + 1],
                    fields[:, i : i + 1],
                    row["body"],
                    row["offsets"],
                )
            )
    output = []
    positions = torch.arange(g.shape[1], device=device)
    for i, group in enumerate(choices):
        valid = g == group[:, None]
        a = left.masked_fill(~valid, -1e4).argmax(-1)
        b = right.masked_fill(
            ~valid | (positions < a[:, None]) | (positions > a[:, None] + 9), -1e4
        ).argmax(-1)
        target = labels[0]
        supported = target[:, 0] >= 0
        exact = (
            (group == target[:, 0])
            & (a == target[:, 1])
            & (b == target[:, 2])
            & supported
        )
        missing_replies = []
        for j, (index, start, end) in enumerate(
            zip(group.tolist(), a.tolist(), b.tolist(), strict=True)
        ):
            bound = (
                [row["offsets"][start][0], row["offsets"][end][1]]
                if index >= 0
                else None
            )
            value = row["body"][slice(*bound)] if bound is not None else None
            missing_replies.append(reply(j % len(FIELDS), value) == UNKNOWN)
            if (
                challenger is not None
                and i == len(thresholds) - 1
                and (got[j]["span"] if got[j] else None) != bound
            ):
                raise ValueError("Calibrated filter disagrees with normal inference")
        missing = ~supported
        correct_missing = missing & torch.tensor(missing_replies, device=device)
        output.append(
            torch.stack(
                (supported, exact, correct_missing, group != choices[0]), dim=-1
            ).cpu()
        )
    return torch.stack(output)


def metrics(table, paired):
    # threshold, document, request, feature. Document pairs share the question and physical facts.
    supported, exact, unknown, changed = table.unbind(-1)
    result = []
    n = table.shape[0]
    for i in range(n):
        row = {
            "supported": int(supported[i].sum()),
            "missing": int((~supported[i]).sum()),
            "exact": int(exact[i].sum()),
            "missing_abstentions": int(unknown[i].sum()),
            "changed_sentence_or_null": int(changed[i].sum()),
        }
        if paired:
            if not torch.equal(supported[i, ::2], supported[i, 1::2]):
                raise ValueError("Support changed between counterfactual editions")
            row.update(
                supported_pairs=int(supported[i, ::2].sum()),
                both_exact=int((exact[i, ::2] & exact[i, 1::2]).sum()),
                both_missing_abstained=int((unknown[i, ::2] & unknown[i, 1::2]).sum()),
            )
        result.append(row)
    return result


def eligible_and_rank(row, native):
    ok = (
        all(
            row[k]["exact"] >= native[k]["exact"]
            and row[k]["missing_abstentions"] >= native[k]["missing_abstentions"]
            for k in ("ordinary", "archive")
        )
        and row["interleaved"]["missing_abstentions"]
        >= native["interleaved"]["missing_abstentions"]
    )
    return (
        ok,
        row["interleaved"]["both_exact"],
        row["interleaved"]["exact"],
        row["threshold"] if row["threshold"] is not None else float("inf"),
    )


@torch.inference_mode()
def calibrate(run, device):
    config = read(DESIGN)
    ref = read(ROOT / "data/support-deletion.json")
    p = Path(ref["reader"])
    if file_hash(p) != ref["reader_sha256"]:
        raise ValueError("Changed starting fact ranker")
    source = p.parents[1]
    registered = read(p.parent / "calibration.json")["provenance"]["banks"]
    bundle = torch.load(p, map_location="cpu", weights_only=True)
    model = SpanPolicy.from_bundle(bundle).eval().to(device)
    banks = {
        "retention": REHEARSAL / "rehearsal-banks/calibration.pt",
        "interleaved": source / "calibration-interleaved.pt",
    }
    hashes = {k: file_hash(v) for k, v in banks.items()}
    if any(h != registered["calibration_" + k] for k, h in hashes.items()):
        raise ValueError("Unregistered calibration features")
    retention = torch.load(banks["retention"], weights_only=True, map_location="cpu")[
        "rows"
    ]
    panels = {
        k: [r for r in retention if r["family"] == k] for k in ("ordinary", "archive")
    }
    panels["interleaved"] = torch.load(
        banks["interleaved"], weights_only=True, map_location="cpu"
    )["rows"]
    limits = [None, *config["thresholds"]]
    curve = [{"threshold": t} for t in limits]
    for name, rows in panels.items():
        if name == "interleaved" and any(
            a["episode"] != b["episode"] or (a["revision"], b["revision"]) != (0, 1)
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        ):
            raise ValueError("Calibration editions are not paired")
        matrix = torch.stack([decisions(model, r, device, limits) for r in rows], dim=1)
        for entry, score in zip(
            curve, metrics(matrix, name == "interleaved"), strict=True
        ):
            entry[name] = score
    native = curve[0]
    rank = lambda item: eligible_and_rank(item, native)
    deployed = max(curve, key=rank)
    nonidentity = [
        r for r in curve[1:] if any(r[k]["changed_sentence_or_null"] for k in panels)
    ]
    chosen = max(nonidentity, key=rank)
    path = run / "reader.pt"
    atomic_save({**bundle, "edition_threshold": chosen["threshold"]}, path)
    challenger = (
        SpanPolicy.from_bundle(torch.load(path, weights_only=True, map_location="cpu"))
        .eval()
        .to(device)
    )
    if any(
        not torch.equal(v, challenger.state_dict()[k].cpu())
        for k, v in bundle["weights"].items()
    ):
        raise ValueError("An existing trained reader weight changed")
    write_json(
        run / "calibration.json",
        {
            "curve": curve,
            "accepted_threshold": deployed["threshold"],
            "evaluated_threshold": chosen["threshold"],
            "weight": file_hash(path),
        },
    )
    encoder = TextWorker("modern", device, directory=BASE / "modernbert")
    transfer = []
    for ep, rev, site, marker, text, keys, _ in cases(config["transfer"]):
        x, g, offsets = encoder.encode(
            text, title=f"{SERVICES[site].capitalize()} visitor schedule"
        )
        row = label_bank(text, keys, x, g, offsets)
        transfer.append(
            decisions(model, row, device, [None, chosen["threshold"]], challenger)
        )
    if len(transfer) != 2 * config["transfer"]["handbooks"]:
        raise ValueError("Missing new handbooks")
    result = metrics(torch.stack(transfer, dim=1), True)
    write_json(
        RESULT,
        {
            "scope": "The filter uses frozen learned sentence-status logits at inference. Calibration compares twenty-four-hour and room requests on training-partition values. New development identities and four new status pairs follow the calibration decision. Each of the 15 requests is verified against the real extract method under both revisions.",
            "design": file_hash(DESIGN),
            "calibration_banks": hashes,
            "original": file_hash(p),
            "calibration": read(run / "calibration.json"),
            "transfer": {
                "handbooks": len(transfer) // 2,
                "original": result[0],
                "filtered": result[1],
            },
            "path": str(path),
            "scorer": file_hash(Path(__file__)),
        },
    )


def replay(run, device):
    result = read(RESULT)
    cfg = read(ROOT / "data/support-deletion.json")
    base = Path(cfg["reader"])
    new = Path(result["path"])
    if new.parent != run or file_hash(new) != result["calibration"]["weight"]:
        raise ValueError("Wrong selected threshold")
    refs = Path(read(ROOT / "data/response-support.json")["features"])
    with (run / "replay.log").open("a") as log:
        scores = {}
        for panel, prior in (
            ("support-deletion", refs / "baseline/support-deletion"),
            ("interleaved-rules", base.parent / "interleaved-rules"),
        ):
            scores[panel] = microphone(
                run, panel, new, device, log, previous=prior, previous_reader=base
            )
    scores["deletion_triplets"] = {
        "original": completed(refs / "baseline/support-deletion"),
        "filtered": completed(run / "support-deletion"),
    }
    write_json(
        ROOT / "results/edition-filter-replay.json",
        {"weight": file_hash(new), "panels": scores},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (replay if a.replay else calibrate)(a.run, a.device)
