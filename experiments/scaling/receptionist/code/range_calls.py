"""Verify occurrence, speech plan and audible value on the same recorded caller across readers."""

import argparse
import asyncio
import fcntl
from collections import Counter, defaultdict
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .carrier_errors import value_words
from .clock_roles_calls import CALLER
from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, write_json
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .listener_review import read
from .measure import abstains, tokens
from .range_fit import CONFIRM, PARENT
from .range_panels import availability_panel, panels, source_rows
from .range_scope import RESERVE
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .retrieval import catalogue
from .schedule_voice_calls import roster
from .session import Receptionist
from .telephone_browser import replay_editions
from .telephone_eval import path_for
from .voice import read_pcm
from .voice_text import UNKNOWN, reply


def evaluate(
    run,
    arm,
    device,
    fresh=False,
    revised_voice=False,
    *,
    panel_factory=None,
    study="clock-range",
    manifest=None,
):
    from .range_voice import COMBINED

    weights = PARENT if arm == "parent" else run / arm / "reader.pt"
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        weights,
        COMBINED if revised_voice else BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    inputs = WORK / "callers/development"
    people = read(inputs / "manifest.json")
    verify_rows("development", "input", people)
    prompts = {}
    for r in sorted(people, key=lambda r: r["id"]):
        prompts.setdefault((r["site"], r["day"], r["field"]), r)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    label = arm + ("-fresh" if fresh else "-revised-voice" if revised_voice else "")
    dst = run / "calls" / label
    scans = dst / "asr"
    scans.mkdir(exist_ok=True, parents=True)
    cache, rows, counts = {}, [], defaultdict(Counter)
    selected_panel = panel_factory or (availability_panel if fresh else panels)
    for r, pack in selected_panel():
        if revised_voice and r["view"] != "revised":
            continue
        site, d, f = (r[k] for k in ("site", "day", "field"))
        person = prompts[site, d, f]
        wav = dst / (f"{r['view']}-{r['document']}-{person['id']}.wav")
        sound, events = replay(engine, pack, read_pcm(inputs / person["wav"]), 2)
        write_wav(wav, sound)
        heard = score_signal(sound, asr, cache, scans)
        turns = [e for e in events if e["kind"] == "grounded"]
        ev = turns[0] if len(turns) == 1 else {}
        route = (ev.get("site"), ev.get("day"), ev.get("field")) == (
            SERVICES[site],
            DAYS[d],
            FIELDS[f],
        )
        bound = bool(ev) and (ev.get("source"), ev.get("version")) == (
            r["source"],
            r["version"],
        )
        exact = "evidence" in ev and ev["evidence"] == r["span"]
        target = reply(f, r["value"])
        supported = r["value"] is not None
        spoken = (
            value_words(normalize_clock(heard)) == value_words(target)
            if supported
            else abstains(heard)
        )
        joint = route and bound and exact and ev.get("label") == target and spoken
        counts[r["view"]].update(
            turns=1,
            request=route,
            bound=bound,
            exact_spans=exact,
            correct_plan=ev.get("label") == target,
            spoken=spoken,
            supported=supported,
            supported_spoken=supported and spoken,
            whole_sentence=tokens(normalize_clock(heard)) == tokens(target),
            matches_plan=tokens(normalize_clock(heard)) == tokens(ev.get("label", "")),
            joint=joint,
            unsupported_numeric=not supported and bool(value_words(heard)),
        )
        rows.append(
            {k: v for k, v in r.items() if k not in ("title", "body")}
            | {
                "input": person["sha256"],
                "wav": wav.name,
                "sha256": file_hash(wav),
                "events": events,
                "expected": target,
                "heard": heard,
                "joint": joint,
            }
        )
    dest = dst / "turns.json"
    write_json(dest, rows)
    write_json(
        ROOT / f"results/{study}-calls-{label}.json",
        {
            "weights": engine.checkpoints,
            "code": file_hash(Path(__file__)),
            "confirmation": file_hash(manifest or (RESERVE if fresh else CONFIRM)),
            "callers": file_hash(inputs / "manifest.json"),
            "traces": file_hash(dest),
            "scores": counts,
        },
    )


async def browser(run, device, arm):
    person = next(r for r, _ in roster() if r["id"] == CALLER)
    # A weekday-wide range makes the unspoken weekday irrelevant in this human recording.
    doc = next(d for d in read(CONFIRM)["sources"] if d["id"] == "boston")
    base = doc["body"]
    inputs = [
        ("published", base, 0, 1),
        ("closing-revised", base.replace("5 p.m", "6:15 p.m."), 0, 1),
        ("withdrawn", "The office is closed every weekday.", None, None),
        ("restored", base.replace("8:30 a.m.", "9:15 a.m."), 0, 1),
    ]
    cases = []
    for v, (name, body, o, c) in enumerate(inputs, 501):
        data = list(source_rows(doc, 700, name, body, [[0, o, c]], v))
        r, pack = data[0]
        spans = {FIELDS[s["field"]]: s["span"] for s, _ in data}
        plan = (
            " ".join(reply(s["field"], s["value"]) for s, _ in data)
            if all(spans.values())
            else UNKNOWN
        )
        cases.append(
            (
                name,
                pack,
                {"source": r["source"], "version": v, "text": plan, "spans": spans},
            )
        )
    empty, _ = catalogue("development", 2300700, 1, condition="empty")
    cases.append(
        (
            "empty",
            empty,
            {
                "source": None,
                "version": None,
                "text": UNKNOWN,
                "spans": dict.fromkeys(FIELDS[:2]),
            },
        )
    )
    result = await replay_editions(
        PARENT_RUN,
        "lexical",
        device,
        [person],
        cases,
        BASE / "voice.pt",
        run / "browser" / arm,
        reader=PARENT if arm == "parent" else run / arm / "reader.pt",
    )
    write_json(ROOT / f"results/clock-range-browser-{arm}.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("parent", "normalized", "ranges", "availability"))
    p.add_argument("--device", default="cuda")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fresh", action="store_true")
    mode.add_argument("--revised-voice", action="store_true")
    mode.add_argument("--browser", action="store_true")
    a = p.parse_args()
    with (a.run / (a.arm + "-calls.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.browser:
            asyncio.run(browser(a.run, a.device, a.arm))
        else:
            evaluate(a.run, a.arm, a.device, a.fresh, a.revised_voice)
