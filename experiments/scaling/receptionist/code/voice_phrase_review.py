"""Score single-voice utterances with the time or room number before or after other words."""

import argparse
import fcntl
from collections import defaultdict
from pathlib import Path
from statistics import median

from src.admission import file_hash

from .carrier_review import render
from .clause_data import FOLDER
from .corpus import ROOT, WORK, write_json
from .listener_review import read
from .measure import tokens
from .reasoning_data import BASE
from .short_fact_voice import NUMERIC_WORDS
from .voice import CODEC
from .voice_phrase_coverage import DESIGN, scripts
from .voice_text import reply

SPLIT = "development-phrase-coverage"


def score_render(folder, weight, metadata, controls):
    report = read(folder / "report.json")
    if (
        report["split"] != SPLIT
        or report["references_sha256"]
        != file_hash(WORK / FOLDER / SPLIT / "manifest.json")
        or report["codec_sha256"] != file_hash(CODEC)
        or report["voice_sha256"] != file_hash(weight)
    ):
        raise ValueError("Unexpected voice, codec or reference corpus")
    if (
        len(report["rows"]) != len(metadata)
        or {r["text"] for r in report["rows"]} != metadata.keys()
    ):
        raise ValueError("Incomplete phrase panel")
    groups = defaultdict(list)
    for row in report["rows"]:
        text = row["text"]
        details = metadata[text]
        field = ("opening", "closing", "room").index(details["field"])
        want = [t for t in tokens(reply(field, details["value"])) if t in NUMERIC_WORDS]
        if [t for t in tokens(text) if t in NUMERIC_WORDS] != want:
            raise ValueError("Utterance contains another numeral")
        placement = "continued" if details["continued"] else "final"
        for mode, v in row["modes"].items():
            wav = (controls if mode == "codec" else folder) / (mode + "-" + row["wav"])
            if file_hash(wav) != v["sha256"]:
                raise ValueError("Scored waveform changed")
            value = [t for t in tokens(v["transcript"]) if t in NUMERIC_WORDS]
            for subset in ("all", placement, details["field"]):
                groups[mode, subset].append(
                    (v["word_errors"] == 0, value == want, v["aligned_mel_db"])
                )
    result = defaultdict(dict)
    for (mode, subset), values in groups.items():
        result[mode][subset] = {
            "utterances": len(values),
            "exact_sentences": sum(v[0] for v in values),
            "exact_values": sum(v[1] for v in values),
            "median_mel_db": median(v[2] for v in values),
        }
    return result


def baseline(run, device, log):
    groups = scripts()[SPLIT]
    source = read(ROOT / "data/voice-loss-balance.json")
    weights = {"active": BASE / "voice.pt", "paired": Path(source["parent"])}
    if (
        file_hash(weights["paired"]) != source["parent_sha256"]
        or file_hash(weights["active"])
        != read(BASE.parents[1] / (BASE.name + ".json"))["files"]["voice.pt"]["sha256"]
    ):
        raise ValueError("Previously reviewed baseline voice required")
    fit_cfg = read(ROOT / "data/voice-phrase-fit.json")
    weights["paired_endpoint"] = (
        Path(fit_cfg["control_run"])
        / "training"
        / f"voice-step-{fit_cfg['step']:06d}.pt"
    )
    summary = {}
    for key, weight in weights.items():
        control = run / "active"
        render(
            run / key,
            weight,
            "phrase-coverage",
            None if key == "active" else control,
            device,
            log,
            timing=True,
        )
        summary[key] = score_render(run / key, weight, groups, control)
    if summary["active"]["codec"] != summary["paired"]["codec"]:
        raise ValueError("Reference transcriptions changed")
    write_json(
        ROOT / "results/voice-phrase-coverage-baseline.json",
        {
            "scope": "Before fitting on the new 576 training utterances. One synthetic American-English voice; Whisper small.en scores the generated audio for the 96 reserved new phrasings and values. Reference-timed output uses the aligned phones.",
            "design": file_hash(DESIGN),
            "weights": {k: file_hash(p) for k, p in weights.items()},
            "scores": summary,
            "reports": {k: file_hash(run / k / "report.json") for k in weights},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (
        (a.run / "review.lock").open("a") as lock,
        (a.run / "review.log").open("a") as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        baseline(a.run, a.device, log)
