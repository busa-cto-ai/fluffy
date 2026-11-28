"""Replay named-branch requests through SEARCH, READ and recorded candidate 05 speech."""

import argparse
import fcntl
from collections import Counter, defaultdict
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .authority_attention_calls import score
from .authority_attention_data import notices
from .clock_roles_branches import SPLIT
from .corpus import FIELDS, ROOT, SERVICES, WORK, write_json
from .decision_cases import DESIGN, protocol, recombinations
from .decision_factors_fit import PARENT
from .governing_audio import replacement
from .hours_review import replay, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .retrieval import catalogue
from .session import Receptionist
from .telephone_eval import path_for
from .voice import read_pcm


def source_sets(panel, field, variant):
    """Use distinct printed values at each branch and in the replacement edition."""
    selected, values = [], set()
    start = (
        protocol()["audio_start"]
        + 3000 * variant
        + (9000 if panel == "decisions" else 0)
    )
    for i in range(90):
        book = start + 3 * i + field
        if panel == "decisions":
            rows = list(notices("development", book, "composed"))
        else:
            rows = list(
                recombinations(
                    book,
                    field,
                    (i + variant) % 4,
                    (i + field + 1) % 4,
                    (i + variant + field) % 2,
                )
            )
        # Both generators retain all four crossings. Name the edits by their meaning.
        indexed = {}
        for row in rows:
            restore = row["factors"][0] if "factors" in row else row["direction"]
            active = row["current"][field]
            approved = bool(restore) == active
            indexed[
                ("restore" if restore else "withdraw")
                + ("-approved" if approved else "-refused")
            ] = row
        if len(indexed) != 4 or rows[0]["target"] != field:
            raise ValueError("Incomplete decision crossing")
        value = indexed["withdraw-refused"]["gold"][field]["value"]
        if value not in values:
            selected.append(indexed)
            values.add(value)
        if len(selected) == 4:
            return selected
    raise ValueError("Could not find distinct branch values")


def trials(panel, field, site, variant):
    start = protocol()["audio_start"] + 100 * variant + field
    initial, refs = catalogue("development", start, 1)
    sets = source_sets(panel, field, variant)
    # Distractors and their versions stay fixed while the selected branch changes.
    pack = initial
    for i in range(len(SERVICES)):
        if i != site:
            pack = replacement(
                pack, {"source": refs[i][0]}, sets[i]["withdraw-refused"]["body"], 101
            )
    for version, edit in enumerate(
        (
            "withdraw-refused",
            "withdraw-approved",
            "restore-refused",
            "restore-approved",
            "new-value",
        ),
        111,
    ):
        row = sets[3 if edit == "new-value" else site][
            "restore-approved" if edit == "new-value" else edit
        ]
        ref = {
            "source": refs[site][0],
            "version": version,
            "spans": dict(zip(FIELDS, row["gold"], strict=True)),
        }
        yield edit, replacement(pack, ref, row["body"], version), ref
    empty, _ = catalogue("development", start, 1, condition="empty")
    yield (
        "empty",
        empty,
        {"source": None, "version": None, "spans": dict.fromkeys(FIELDS)},
    )


def evaluate(run, arm, device):
    weight = PARENT if arm == "parent" else run / arm / "reader.pt"
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        weight,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    inputs = WORK / "callers" / SPLIT
    people = read(inputs / "manifest.json")
    verify_rows(SPLIT, "input", people)
    voices = sorted({r["speaker"] for r in people})
    dest = run / "named" / arm
    scans = dest / "asr"
    scans.mkdir(exist_ok=True, parents=True)
    conditions = {
        "weights": engine.checkpoints,
        "manifest": file_hash(inputs / "manifest.json"),
        "code": file_hash(Path(__file__)),
        "wording": file_hash(DESIGN),
        "generator": file_hash(ROOT / "code/decision_cases.py"),
    }
    marker = dest / "conditions.json"
    if marker.exists() and read(marker) != conditions:
        raise ValueError("Cached caller conditions changed")
    write_json(marker, conditions)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache, report, hashes = {}, {}, {}
    for panel in ("decisions", "recombined"):
        totals = defaultdict(Counter)
        for person in people:
            if person["language"] != "en" or person["split"] != SPLIT:
                raise ValueError("Unexpected recording")
            folder = dest / panel / person["id"]
            folder.mkdir(exist_ok=True, parents=True)
            saved = folder / "turns.json"
            records = read(saved) if saved.exists() else []
            field, site = person["field"], person["site"]
            pcm = read_pcm(inputs / person["wav"])
            for j, (edit, pack, ref) in enumerate(
                trials(panel, field, site, voices.index(person["speaker"]))
            ):
                wav = folder / (edit + ".wav")
                if not saved.exists():
                    sound, events = replay(engine, pack, pcm, 2)
                    write_wav(wav, sound)
                    heard = score_signal(sound, asr, cache, scans)
                    outcome = score(FIELDS[field], ref, events, heard)
                    turns = [e for e in events if e["kind"] == "grounded"]
                    outcome["site"] = (
                        len(turns) == 1 and turns[0]["site"] == SERVICES[site]
                    )
                    outcome["joint"] &= outcome["site"]
                    records.append(
                        {
                            "edit": edit,
                            "ref": ref,
                            "heard": heard,
                            "audio": file_hash(wav),
                            "events": events,
                            "score": outcome,
                        }
                    )
                r = records[j]
                if r["ref"] != ref or r["edit"] != edit or r["audio"] != file_hash(wav):
                    raise ValueError("Changed caller trial")
                for group in ("all", edit):
                    totals[group].update(
                        turns=1,
                        **{
                            k: int(v)
                            for k, v in r["score"].items()
                            if isinstance(v, bool)
                        },
                    )
            if len(records) != 6:
                raise ValueError("Incomplete caller replay")
            if not saved.exists():
                tmp = saved.with_suffix(".partial")
                write_json(tmp, records)
                tmp.replace(saved)
            hashes[f"{panel}/{person['id']}"] = file_hash(saved)
            totals["complete"].update(
                callers=1, joint=all(r["score"]["joint"] for r in records)
            )
        report[panel] = totals
    write_json(
        ROOT / f"results/decision-factors-calls-{arm}.json",
        {"conditions": conditions, "scores": report, "recordings": hashes},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("parent", "status-37", "factors-37"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    with (args.run / (args.arm + "-calls.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(args.run, args.arm, args.device)
