"""Trace handbook revisions through retrieval, the selected span and the decoded waveform."""

import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

from src.admission import file_hash

from .corpus import ROOT, write_json
from .listener_review import read
from .long_voice import command
from .reasoning_data import BASE
from .reasoning_review import microphone
from .support_audio import completed
from .wording_scale_data import DESIGN


def original_audio(run, device, log):
    cfg = read(DESIGN)
    reader = Path(cfg["reader"])
    if file_hash(reader) != cfg["reader_sha256"]:
        raise ValueError("Incorrect starting reader")
    root = run / "original"
    root.mkdir(exist_ok=True)
    dest = root / "wording-scale"
    if not dest.exists():
        with TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / "audio"
            args = [
                out,
                "--panel",
                "wording-scale",
                "--reader-query",
                "top1",
                "--speech-folder",
                "speech-meridiem-v2",
                "--device",
                device,
                "--reader",
                reader,
            ]
            for key in ("listener", "retrieval", "voice"):
                args.extend(["--" + key, BASE / (key + ".pt")])
            command("evaluate", args, log)
            out.rename(dest)
    report = read(dest / "report.json")
    if (
        report["trials"] != 72
        or report["recordings"] != 36
        or report["weights"]["reader"] != file_hash(reader)
    ):
        raise ValueError("Unexpected baseline waveform cohort")
    return dest


def review(run, device, log):
    baseline = original_audio(run, device, log)
    text = read(ROOT / "results/wording-scale-development.json")
    if text["design"] != file_hash(DESIGN):
        raise ValueError("The text and speech studies have different designs")
    reader = Path(read(DESIGN)["reader"])
    deletions = (
        Path(read(ROOT / "data/response-support.json")["features"])
        / "baseline/support-deletion"
    )
    arms = {}
    for name in ("narrow", "varied"):
        weight = run / name / "reader.pt"
        if file_hash(weight) != text["weights"][name]:
            raise ValueError("Reader weights differ from the text assessment")
        scores = {}
        for panel, reference in (
            ("wording-scale", baseline),
            ("support-deletion", deletions),
        ):
            scores[panel] = microphone(
                run / name,
                panel,
                weight,
                device,
                log,
                previous=reference,
                previous_reader=reader,
            )
        scores["deletion_triplets"] = completed(run / name / "support-deletion")
        arms[name] = scores
    broad = arms["varied"]
    spoken = broad["wording-scale"]["correctly_spoken_both_revisions"]["supported"]
    old = broad["wording-scale"]["parent"]
    spans = {n: s["supported_both_exact"] for n, s in text["development"].items()}
    criteria = {
        "paired_written": spans["varied"] > max(spans["original"], spans["narrow"]),
        "paired_spoken": spoken["challenger"]
        > max(
            spoken["parent"],
            arms["narrow"]["wording-scale"]["correctly_spoken_both_revisions"][
                "supported"
            ]["challenger"],
        ),
        "missing_spoken_revisions": all(
            broad["wording-scale"]["challenger"][c]["spoken_correct"]
            >= old[c]["spoken_correct"]
            for c in ("missing_first", "missing_second")
        ),
        "requested_deletion": broad["support-deletion"]["challenger"][
            "requested_deleted"
        ]["spoken_correct"]
        >= broad["support-deletion"]["parent"]["requested_deleted"]["spoken_correct"],
    }
    write_json(
        ROOT / "results/wording-scale-replay.json",
        {
            "design": file_hash(DESIGN),
            "weights": text["weights"],
            "original_trace": file_hash(baseline / "traces.jsonl"),
            "original_deletion_triplets": completed(deletions),
            "arms": arms,
            "criteria": criteria,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--original", action="store_true")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (
        (a.run / "audio.lock").open("a") as lock,
        (a.run / "audio.log").open("a") as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (original_audio if a.original else review)(a.run, a.device, log)
