"""Replay all twelve held-out verb/modifier pairings on identical English calls."""

import argparse
import fcntl
import hashlib
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .carrier_errors import value_words
from .corpus import ROOT, WORK, write_json
from .field_pairs import SPLITS
from .governing_audio import replacement
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .listener_review import read
from .measure import abstains
from .operator_data import DESIGN, handbook
from .operator_transfer import EXTRA
from .reasoning_data import BASE
from .retrieval import catalogue
from .session import Receptionist
from .voice import read_pcm
from .voice_text import reply


def editions(row, cfg, extra):
    field = row["field"]
    index = 1500 + 15 * int(row["speaker"] == "am_eric") + 5 * field + row["day"]
    book, sources = catalogue("development", 800000 + index, 1)
    source = sources[row["site"]][0]
    version = 0
    for v, verbs in enumerate(extra["confirmation_verbs"]):
        for m, modifiers in enumerate(extra["confirmation_modifiers"]):
            one = {**cfg, "fresh_verbs": [verbs], "fresh_modifiers": [modifiers]}
            for r in handbook("both", index, one):
                if r["sentence"] < 0:
                    continue
                version += 1
                if (r["day"], r["field"]) != (row["day"], field):
                    raise ValueError("Handbook does not cover the requested field")
                body = r["body"]
                value = r["value"] if r["allow"] else None
                span = None
                if value:
                    if body.count(value) != 1:
                        raise ValueError("Ambiguous source value")
                    start = body.index(value)
                    span = {"value": value, "span": [start, start + len(value)]}
                gold = {
                    "source": source,
                    "version": version,
                    "span": span,
                    "answer": reply(field, value),
                }
                yield (
                    (v, m),
                    r["modifier"] + " " + r["verb"],
                    replacement(book, gold, body, version),
                    gold,
                )


def run_panel(run, arm, device):
    reader = (
        run / ("transfer/factored" if arm == "expanded" else "factored") / "reader.pt"
    )
    dest = run / "crossed" / arm
    dest.mkdir(parents=True, exist_ok=True)
    scans = dest / "asr-input"
    scans.mkdir(exist_ok=True)
    engine = Receptionist(
        BASE / "listener.pt",
        BASE / "retrieval.pt",
        reader,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cfg, extra = read(DESIGN), read(EXTRA)
    split = SPLITS["paired"]
    caller_root = WORK / "callers" / split
    rows = read(caller_root / "manifest.json")
    verify_rows(split, "input", rows)
    selected = [r for r in rows if r["site"] == 2 and r["day"] == 0]
    if len(selected) != 4 or len({(r["speaker"], r["field"]) for r in selected}) != 4:
        raise ValueError(
            "Expected the matched opening/closing recordings from two voices"
        )
    prov = {
        "weights": engine.checkpoints,
        "files": {
            p.name: file_hash(p)
            for p in (
                DESIGN,
                EXTRA,
                Path(__file__),
                ROOT / "code/operator_data.py",
                caller_root / "manifest.json",
            )
        },
    }
    marker = dest / "provenance.json"
    if marker.exists() and read(marker) != prov:
        raise ValueError("Changed crossed replay")
    write_json(marker, prov)
    counts, cache = {}, {}
    for row in selected:
        wav = caller_root / row["wav"]
        if row["language"] != "en" or file_hash(wav) != row["sha256"]:
            raise ValueError("Changed caller")
        pcm = read_pcm(wav)
        for pair, instruction, pack, gold in editions(row, cfg, extra):
            ref = gold["source"]
            body = pack.docs[ref]["sections"]["entry"]
            identity = {
                "input": row["sha256"],
                "body": hashlib.sha256(body.encode()).hexdigest(),
                "gold": gold,
                "instruction": instruction,
            }
            stem = row["id"] + "-" + str(gold["version"])
            meta, wav = dest / (stem + ".json"), dest / (stem + ".wav")
            if not meta.exists():
                sound, events = replay(engine, pack, pcm, 2)
                trace = next(
                    (e for e in reversed(events) if e["kind"] == "grounded"), {}
                )
                heard = score_signal(sound, asr, cache, scans)
                write_wav(wav, sound)
                tmp = meta.with_suffix(".partial")
                write_json(
                    tmp,
                    {
                        **identity,
                        "trace": trace,
                        "heard": heard,
                        "sha256": file_hash(wav),
                    },
                )
                tmp.replace(meta)
            item = read(meta)
            if (
                any(item[k] != v for k, v in identity.items())
                or file_hash(wav) != item["sha256"]
            ):
                raise ValueError("Mismatched trial")
            trace = item["trace"]
            bound = (
                bool(trace)
                and trace.get("source") == ref
                and trace.get("version") == gold["version"]
            )
            exact = bound and trace.get("evidence") == gold["span"]
            audible = (
                value_words(normalize_clock(item["heard"]))
                == value_words(gold["answer"])
                if gold["span"]
                else abstains(item["heard"])
            )
            counts.setdefault((row["id"], pair), []).append(
                (bound, exact, audible, exact and audible)
            )
    if len(counts) != 48 or any(len(cells) != 4 for cells in counts.values()):
        raise ValueError("Incomplete factorial crossing")
    per_pair = []
    for pair in sorted({key[1] for key in counts}):
        passed = sum(
            all(c[-1] for c in cells) for (_, p), cells in counts.items() if p == pair
        )
        per_pair.append(
            {
                "verbs": extra["confirmation_verbs"][pair[0]],
                "modifiers": extra["confirmation_modifiers"][pair[1]],
                "quartets": 4,
                "passed": passed,
            }
        )
    flat = [c for cells in counts.values() for c in cells]
    write_json(
        ROOT / f"results/operator-crossed-{arm}.json",
        {
            "provenance": prov,
            "recordings": 4,
            "editions": len(flat),
            **dict(
                zip(
                    ("bound", "span", "audible", "joint"),
                    map(sum, zip(*flat)),
                    strict=True,
                )
            ),
            "quartets": len(counts),
            "all_four": sum(p["passed"] for p in per_pair),
            "by_pair": per_pair,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("factored", "expanded"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / ("crossed-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_panel(a.run, a.arm, a.device)
