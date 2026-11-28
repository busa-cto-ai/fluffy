"""Evaluate service eligibility through exact source occurrences and audible English answers."""

import argparse
import asyncio
import fcntl
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

import torch

from src.admission import file_hash

from .clock_roles_calls import CALLER
from .corpus import FIELDS, ROOT, write_json
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .range_calls import evaluate
from .range_panels import availability_panel, panels, source_rows
from .range_reader import CLOCK, clock_value
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .retrieval import catalogue
from .schedule_voice_calls import roster
from .service_fit import FRESH, FRESH_SHA, RANGE
from .service_reader import ServiceBank, propose
from .telephone_browser import replay_editions
from .voice_text import UNKNOWN, reply
from .weekday_states import load

ARMS = ("pointer", "zero", "context-37", "nli-37", "context-83", "nli-83")


def fresh_panel():
    if file_hash(FRESH) != FRESH_SHA:
        raise ValueError("Confirmation manifest changed")
    for idx, doc in enumerate(read(FRESH)["sources"], 400):
        if [clock_value(m.group()) for m in CLOCK.finditer(doc["body"])] != doc[
            "clocks"
        ]:
            raise ValueError("Source occurrences changed")
        yield from source_rows(
            doc, idx, "public-access", doc["body"], doc["queries"], 701
        )


def role_edits():
    return [
        (
            "visits-first",
            "Weekday hours for visitors: 9am to 5pm.\nTelephone inquiries: 10am to 4pm.",
            0,
            1,
        ),
        (
            "visits-second",
            "Telephone inquiries: 9am to 5pm.\nWeekday hours for visitors: 10am to 4pm.",
            2,
            3,
        ),
        (
            "phone-only",
            "Telephone inquiries: 9am to 5pm.\nVisitors are admitted by appointment only.",
            None,
            None,
        ),
        (
            "visits-restored",
            "Weekday hours for visitors: 11am to 3pm.\nTelephone inquiries: 10am to 4pm.",
            0,
            1,
        ),
    ]


def authored_panel():
    doc = {"id": "weekday-service", "site": "office"}
    for version, (name, body, op, cl) in enumerate(role_edits(), 801):
        yield from source_rows(doc, 900, name, body, [[0, op, cl]], version)


def spoken_panel():
    yield from fresh_panel()
    yield from authored_panel()


@torch.inference_mode()
def written(
    run,
    device,
    *,
    arms=ARMS,
    extra_panel=(),
    study="service-entailment",
    manifest_sha=FRESH_SHA,
):
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    # An empty catalogue never publishes a READ. The paced trial covers that path.
    rows = [
        r
        for r, _ in chain(panels(), availability_panel(), spoken_panel(), extra_panel)
        if r["source"] is not None
    ]
    cache = {}
    for r in rows:
        key = r["body"], r["title"]
        if key not in cache:
            cache[key] = worker.encode(*key)
    parent = SpanPolicy.from_bundle(load(RANGE)).eval().to(device)
    # The unchanged router and top-two proposal list bound every verifier's recall.
    outcomes = []
    day = torch.eye(5, device=device)[:, None, None]
    field = torch.eye(3, device=device)[:, None, None]
    for r in rows:
        x, g, off = cache[r["body"], r["title"]]
        bank = parent.publish(x.to(device).float()[None], g.to(device)[None])
        props = (
            propose(parent, ServiceBank(bank), r["day"], r["field"], r["body"], off)
            if bank.use_ranges
            else []
        )
        outcomes.append(
            {k: r[k] for k in ("view", "document", "day", "field", "span", "value")}
            | {
                "range_route": bank.use_ranges,
                "top_two": [p.span for p in props],
                "selected": {},
            }
        )
    scores = {}
    for name in arms:
        model = SpanPolicy.from_bundle(load(run / name / "reader.pt")).to(device).eval()
        counts = defaultdict(Counter)
        banks = {}
        for r, out in zip(rows, outcomes, strict=True):
            key = r["body"], r["title"]
            x, g, off = cache[key]
            if key not in banks:
                banks[key] = model.publish(
                    x.to(device).float()[None], g.to(device)[None]
                )
            ans = model.extract(
                banks[key], day[r["day"]], field[r["field"]], r["body"], off
            )
            has = r["span"] is not None
            out["selected"][name] = ans
            counts[r["view"]].update(
                supported=has,
                correct_span=has and ans == r["span"],
                unsupported=not has,
                abstained=not has and ans is None,
                wrong_numeric=not has and ans is not None,
                reachable=has
                and (
                    r["span"] in out["top_two"]
                    if out["range_route"]
                    else ans == r["span"]
                ),
            )
        scores[name] = counts
        del model, banks
    dest = run / "written.json"
    write_json(dest, outcomes)
    write_json(
        ROOT / f"results/{study}-written.json",
        {
            "confirmation": manifest_sha,
            "readers": {a: file_hash(run / a / "reader.pt") for a in arms},
            "occurrences": file_hash(dest),
            "scores": scores,
        },
    )


def role_cases():
    edits = list(authored_panel())
    cases = []
    for left, right in zip(edits[::2], edits[1::2], strict=True):
        (a, pack), (b, _) = left, right
        spans = {FIELDS[r["field"]]: r["span"] for r in (a, b)}
        text = (
            " ".join(reply(r["field"], r["value"]) for r in (a, b))
            if all(spans.values())
            else UNKNOWN
        )
        cases.append(
            (
                a["view"],
                pack,
                {
                    "source": a["source"],
                    "version": a["version"],
                    "spans": spans,
                    "text": text,
                },
            )
        )
    empty, _ = catalogue("development", 2300900, 1, condition="empty")
    cases.append(
        (
            "empty",
            empty,
            {
                "source": None,
                "version": None,
                "spans": dict.fromkeys(FIELDS[:2]),
                "text": UNKNOWN,
            },
        )
    )
    return cases


async def browser(run, arm, device, *, study="service-entailment"):
    cases = role_cases()
    caller = next(r for r, _ in roster() if r["id"] == CALLER)
    scores = await replay_editions(
        PARENT_RUN,
        "lexical",
        device,
        [caller],
        cases,
        BASE / "voice.pt",
        run / "browser" / arm,
        reader=run / arm / "reader.pt",
    )
    write_json(ROOT / f"results/{study}-browser-{arm}.json", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("task", choices=("written", "calls", "browser"))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS[:4]))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    with (args.run / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.task == "written":
            written(args.run, args.device)
        else:
            for arm in args.arms:
                if args.task == "calls":
                    evaluate(
                        args.run,
                        arm,
                        args.device,
                        panel_factory=spoken_panel,
                        study="service-entailment",
                        manifest=FRESH,
                    )
                else:
                    asyncio.run(browser(args.run, arm, args.device))
