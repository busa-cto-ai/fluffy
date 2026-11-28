"""Prepare and score unseen factual reply phrasings in the single reference voice."""

import argparse
import fcntl
import json
import random
import wave
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from src.admission import file_hash

from .admission import verify_rows
from .clause_data import FOLDER, render
from .corpus import FIELDS, ROOT, WORK, inventory, partition, write_json
from .voice_text import DIGITS, TEENS, TENS, reply

DESIGN = ROOT / "data/short-fact-voice.json"
INDEX = ROOT.parents[2] / "datasets/receptionist-v1/meridiem-v2"

NUMERIC_WORDS = set(DIGITS + TEENS + list(TENS.values())) | {
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "oh",
    "ay",
    "pee",
    "em",
}


def scripts():
    cfg = json.loads(DESIGN.read_text())
    used = set()
    rng = random.Random(cfg["seed"])
    rows = {}
    for field, forms in enumerate(cfg["forms"]):
        for form in forms:
            available = sorted(set(inventory("train", FIELDS[field])) - used)
            if field == 2:
                sample = rng.sample(available, 8)
            else:
                am = [v for v in available if int(v[:2]) < 12]
                pm = [v for v in available if int(v[:2]) >= 12]
                sample = rng.sample(am, 4) + rng.sample(pm, 4)
            for value in sample:
                used.add(value)
                prefix = ("We open at ", "We close at ", "Please use room ")[field]
                spelled = reply(field, value).removeprefix(prefix)
                text = form.format(spelled)
                rows[text] = (FIELDS[field], value, spelled)
    trained = {
        json.loads(line)["text"]
        for name in ("train", "train-rich", "train-clauses", "train-intonation")
        for line in (INDEX / (name + ".jsonl")).read_text().splitlines()
    }
    if (
        len(rows) != 48
        or rows.keys() & trained
        or any(partition(v) != "train" for _, v, _ in rows.values())
    ):
        raise ValueError(
            "Expected 48 unseen word sequences using training-partition values"
        )
    return rows


def admitted():
    split = json.loads(DESIGN.read_text())["split"]
    root = WORK / FOLDER / split
    manifest = json.loads((root / "manifest.json").read_text())
    verify_rows(split, "target_voice", manifest, speech_folder=FOLDER)
    if {r["text"] for r in manifest} != scripts().keys():
        raise ValueError("Voice inventory differs from the registered recipe")
    for r in manifest:
        with wave.open(str(root / r["wav"])) as f:
            if (r["voice"], f.getframerate(), f.getnchannels(), f.getsampwidth()) != (
                "af_heart",
                24000,
                1,
                2,
            ):
                raise ValueError("Unexpected output voice or PCM format")
            f.setpos(f.getnframes() - 12000)
            if f.readframes(12000) != bytes(24000):
                raise ValueError("Reference lacks the required silent ending")
    return file_hash(root / "manifest.json")


def compare(run, device):
    from .acoustic_code_review import BASE
    from .long_voice import command
    from .measure import tokens
    from .voice import CODEC

    cfg = json.loads(
        (ROOT / "results/predicted-prefix-fit-development.json").read_text()
    )
    weights = {
        "parent": BASE,
        "own-prefix": Path("runs/receptionist-predicted-prefix-01/training")
        / f"voice-step-{cfg['selected_step']:06d}.pt",
    }
    if [file_hash(p) for p in weights.values()] != [
        cfg["parent_sha256"],
        cfg["challenger_sha256"],
    ]:
        raise ValueError("Different voice weights")
    manifest = admitted()
    phrases = scripts()
    results = {}
    outcomes = {}
    with (run / "review.log").open("a") as log:
        for arm, voice in weights.items():
            dest = run / arm
            if not dest.exists():
                with TemporaryDirectory(dir=run) as tmp:
                    out = Path(tmp) / "audio"
                    args = [out, "--short-facts", "--voice", voice, "--device", device]
                    if arm != "parent":
                        args.extend(["--controls", run / "parent"])
                    command("clause_review", args, log)
                    out.rename(dest)
            report = json.loads((dest / "report.json").read_text())
            if (
                (
                    report["voice_sha256"],
                    report["references_sha256"],
                    report["codec_sha256"],
                )
                != (file_hash(voice), manifest, file_hash(CODEC))
                or {r["text"] for r in report["rows"]} != phrases.keys()
                or len(report["rows"]) != 48
            ):
                raise ValueError("Different references, utterances or weights")
            groups = {}
            for mode in ("candidate", "codec"):
                rows = []
                for r in report["rows"]:
                    m = r["modes"][mode]
                    wav = (run / "parent" if mode == "codec" else dest) / (
                        mode + "-" + r["wav"]
                    )
                    if file_hash(wav) != m["sha256"]:
                        raise ValueError("Rendered audio fingerprint changed")
                    group, _, spelled = phrases[r["text"]]
                    want = tokens(spelled)
                    heard = tokens(m["transcript"])
                    got = [t for t in heard if t in NUMERIC_WORDS]
                    rows.append(
                        (group, got == want, m["word_errors"] == 0, m["aligned_mel_db"])
                    )
                for label in ("all", "opening", "closing", "room"):
                    selected = [r for r in rows if label == "all" or r[0] == label]
                    groups.setdefault(mode, {})[label] = {
                        "utterances": len(selected),
                        "numeric_exact": sum(r[1] for r in selected),
                        "transcript_exact": sum(r[2] for r in selected),
                        "median_aligned_mel_db": median(r[3] for r in selected),
                    }
            results[arm] = {
                "voice_sha256": file_hash(voice),
                "report_sha256": file_hash(dest / "report.json"),
                "scores": report["scores"],
                "by_field": groups,
            }
            outcomes[arm] = {
                r["text"]: r["modes"]["candidate"]["aligned_mel_db"]
                for r in report["rows"]
            }
    write_json(
        ROOT / "results/short-fact-voice-calibration.json",
        {
            "design_sha256": file_hash(DESIGN),
            "manifest_sha256": manifest,
            "codec_sha256": file_hash(CODEC),
            "arms": results,
            "lower_spectral_error_utterances": sum(
                outcomes["own-prefix"][t] < v for t, v in outcomes["parent"].items()
            ),
            "scope": "Previously unseen calibration sentences with known numeric pronunciation units. Free-running speech measured by local Whisper and against the same frozen Mimi control. No human naturalness rating on these sentences.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("data", "compare"))
    p.add_argument(
        "--run", type=Path, default=Path("runs/receptionist-short-fact-voice-01")
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.action == "data":
            render(
                2,
                inventories={
                    json.loads(DESIGN.read_text())["split"]: sorted(scripts())
                },
            )
            admitted()
        else:
            compare(a.run, a.device)
