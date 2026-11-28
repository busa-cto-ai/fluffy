"""Replay previous withdrawal failures and a newly worded revision series to playout."""

import argparse
import asyncio
import fcntl
from pathlib import Path

from src.admission import file_hash

from .corpus import ROOT, write_json
from .governing_audio import replacement
from .listener_review import read
from .placement_data import DESIGN, books, layouts
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, READER
from .retrieval import catalogue
from .schedule_voice_calls import roster
from .telephone_browser import replay_editions
from .telephone_views_eval import panels
from .telephone_views_reader import move_status
from .voice_text import UNKNOWN, reply


def fresh(episode):
    base, refs = catalogue("development", episode, 1)
    source = refs[0][0]
    original = next(books("reserved", episode, 1))
    newer = episode + 1
    while True:
        live, off, *_ = books("reserved", newer, 1)
        if all(
            a != b
            for a, b in zip(original["values"][:2], live["values"][:2], strict=True)
        ):
            break
        newer += 1

    for version, (edit, current, missing) in enumerate(
        (
            ("current", original, None),
            ("revised", live, None),
            ("opening-withdrawn", live, 0),
            ("closing-withdrawn", live, 1),
        ),
        51,
    ):
        _, body, _ = list(layouts(current))[1]
        if missing is not None:
            lines = body[:-1].split(". ")
            index = current["order"].index(missing)
            lines[index] = list(layouts(off))[1][1][:-1].split(". ")[index]
            body = ". ".join(lines) + "."
        spans = {}
        for j, f in enumerate(("opening", "closing")):
            v = current["values"][j]
            if body.count(v) != 1:
                raise ValueError("Unmatched hour")
            a = body.index(v)
            spans[f] = None if j == missing else {"value": v, "span": [a, a + len(v)]}
        expected = (
            UNKNOWN
            if missing is not None
            else " ".join(reply(j, v) for j, v in enumerate(current["values"][:2]))
        )
        gold = {"source": source, "version": version, "spans": spans, "text": expected}
        yield edit, replacement(base, gold, body, version), gold
    empty, _ = catalogue("development", episode, 55, condition="empty")
    yield (
        "empty",
        empty,
        {
            "source": None,
            "version": None,
            "spans": {"opening": None, "closing": None},
            "text": UNKNOWN,
        },
    )


async def evaluate(run, device):
    prior = ROOT / "results/telephone-views-authority-playout.json"
    previous = read(prior)["cases"]
    caller = next(r for r, _ in roster() if r["id"] == "0ade4b6adcf941f0")
    challenges = {}
    for _, row, _, cases, _ in panels(True):
        for edit, pack, gold in cases:
            key = row["id"] + "-" + edit
            if key in previous:
                empty = next(t for t in cases if t[0] == "empty")
                challenges[key] = [
                    ("original", pack, gold),
                    ("moved", *move_status(pack, gold)),
                    empty,
                ]
    if challenges.keys() != previous.keys():
        raise ValueError("Missing a previously observed withdrawal error")
    challenges["new-wording"] = list(fresh(read(DESIGN)["browser_episode"]))
    reports = {}
    for arm, reader in (("paired", run / "paired/reader.pt"), ("parent", READER)):
        reports[arm] = {}
        for key, probes in challenges.items():
            if key != "new-wording" and arm == "parent":
                reports[arm][key] = previous[key]["browser"]
                continue
            reports[arm][key] = await replay_editions(
                PARENT_RUN,
                "lexical",
                device,
                [caller],
                probes,
                BASE / "voice.pt",
                run / "browser" / arm / key,
                reader=reader,
            )
    write_json(
        ROOT / "results/authority-placement-browser.json",
        {
            "previous_browser": file_hash(prior),
            "design": file_hash(DESIGN),
            "code": file_hash(Path(__file__)),
            "arms": reports,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "browser.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        asyncio.run(evaluate(a.run, a.device))
