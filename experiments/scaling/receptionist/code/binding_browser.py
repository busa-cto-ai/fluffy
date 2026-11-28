"""Replay the original Wednesday revision trial using unseen combinations of trained phrases."""

import argparse
import asyncio
import fcntl
from pathlib import Path

from .binding_review import reader_path
from .field_authority import DESIGN
from .field_authority import editions as original
from .field_binding_data import CONFIG, editions
from .governing_audio import replacement
from .inheritance_live import revisions
from .listener_review import read
from .scope_support_review import profiles as original_profiles
from .serve import handbook_app
from .voice_text import reply


def profiles():
    # Keep the old document, values, order and question. Only the wording and revision IDs change.
    index = 78002
    reference = original_profiles()
    every = next(original("confirmation", index, read(DESIGN)))
    values = [s["value"] for s in every["spans"]]
    order = sorted(range(3), key=lambda j: every["body"].index(values[j]))
    cfg = read(CONFIG)
    result = {}
    for version, r in enumerate(editions("crossed", index, cfg), 201):
        base, gold = reference[r["edit"]]
        lines = []
        for j in order:
            s, f = r["combinations"][j]
            lines.append(
                cfg["status"][s][int(not r["current"][j])]
                + ": every weekday, "
                + cfg["fields"][f][j].format(values[j])
            )
        body = ". ".join(lines) + "."
        a = body.index(values[0])
        span = (
            {"value": values[0], "span": [a, a + len(values[0])]}
            if r["current"][0]
            else None
        )
        ref = {**gold, "version": version, "span": span}
        if reply(0, values[0] if span else None) != ref["answer"]:
            raise ValueError("Wording changed the target answer")
        result[r["edit"]] = replacement(base, ref, body, version), ref
    return result


def service(engine, traces, *, endpoint_grace_ticks):
    return handbook_app(
        engine,
        traces,
        {e: b for e, (b, _) in profiles().items()},
        (
            "All fields current",
            "All fields retired",
            "Opening confirmed",
            "Opening retired",
        ),
        "Ask when the library opens on Wednesday after each handbook change.",
        endpoint_grace_ticks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("baseline", "copy", "factored"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / ("crossed-browser-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        asyncio.run(
            revisions(
                a.run,
                a.device,
                reader_path(a.run, a.arm),
                a.run / "crossed-browser" / a.arm,
                profiles,
                service,
                "field-binding-crossed-browser-" + a.arm,
            )
        )
