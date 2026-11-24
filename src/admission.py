"""Bind speech examples to versioned English and speaker reviews before model use."""

import hashlib
import json
import re
import wave
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "datasets"


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def row_hash(row):
    encoded = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _speaker(value):
    return isinstance(value, str) and value.strip().lower() not in {
        "",
        "unknown",
        "unassigned",
        "multiple",
        "mixed",
        "none",
    }


def _verify_silence(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or any(
            any(block) for block in iter(lambda: wav.readframes(8192), b"")
        ):
            raise ValueError(f"Expected silent PCM16 control: {path}")


class Admission:
    def __init__(self):
        policy = json.loads((DATA / "manifest.json").read_text())["speech_policy"]
        self.voice = policy["production_voice"] or policy["b1_reference_voice"]
        if not _speaker(self.voice) or self.voice == "silence":
            raise ValueError("Choose one named English assistant voice")
        self.contexts = {
            self._digest(item["sha256"])
            for item in policy["replay_contexts"]
            if item["language"] == "en" and item["review"].strip()
        }
        self.rows = {}
        self.codes = {}
        self.inputs = {}
        for path in policy["review_manifests"]:
            with (DATA / path).open() as reviews:
                for n, line in enumerate(reviews, 1):
                    if line.strip():
                        try:
                            self._add(json.loads(line))
                        except (KeyError, ValueError, AttributeError, TypeError) as exc:
                            raise ValueError(
                                f"Invalid admission record {path}:{n}: {exc}"
                            ) from exc

    def _add(self, entry):
        kind = entry["kind"]
        if kind not in {"paired", "mono_target", "input", "panel", "fixture"}:
            raise ValueError(f"Unknown review kind {kind}")
        if entry["split"] not in {
            "train",
            "development",
            "test",
            "evaluation",
            "fixture",
        }:
            raise ValueError("Unknown review split")
        if not entry["review"].strip() or not entry["id"].strip():
            raise ValueError("Missing review provenance or example ID")
        if kind == "fixture":
            if entry["split"] != "fixture" or not entry.get("codec_sha256"):
                raise ValueError("Structural fixtures require pinned codec bytes")
        else:
            if not entry["source"].strip():
                raise ValueError("Missing recording source")
            if entry["source"] == "librispeech" and (
                kind != "input"
                or entry["input_speaker"]
                != "librispeech-reader-" + entry["id"].split("-")[0]
            ):
                raise ValueError(
                    "LibriSpeech readers are eligible only as identified inputs"
                )
            if (
                entry["split"] == "fixture"
                or entry["language"] != "en"
                or not _speaker(entry["input_speaker"])
            ):
                raise ValueError(
                    f"Expected reviewed English and input speaker for {entry['id']}"
                )
            if kind == "paired" and not _speaker(entry["target_speaker"]):
                raise ValueError(f"Missing assistant speaker for {entry['id']}")

            fields = ["row_sha256", "input_sha256"]
            if kind == "paired":
                fields.append("target_sha256")
            for field in fields:
                self._digest(entry[field])
            key = (entry["row_sha256"], entry["input_sha256"])
            if key in self.rows:
                raise ValueError(f"Duplicate reviewed example {entry['id']}")
            self.rows[key] = entry
            self.inputs.setdefault(entry["input_sha256"], []).append(entry)
        if "codec_sha256" in entry:
            digest = self._digest(entry["codec_sha256"])
            if digest in self.codes:
                raise ValueError(f"Duplicate reviewed codec payload {entry['id']}")
            self.codes[digest] = entry

    @staticmethod
    def _digest(value):
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("Expected a complete SHA-256 digest")
        return value

    def _check_voice(self, entry):
        if entry["kind"] == "mono_target" and entry["input_speaker"] != self.voice:
            raise ValueError(
                "Mono continuation targets must use the fixed assistant voice"
            )
        if entry["kind"] == "paired" and entry["target_speaker"] not in {
            self.voice,
            "silence",
        }:
            raise ValueError(f"Unapproved assistant voice for {entry['id']}")

    def source(self, root, row, kinds, splits=None):
        paired = "user_wav" in row
        audio = root / row["user_wav" if paired else "wav"]
        entry = self.rows.get((row_hash(row), file_hash(audio)))
        if (
            not entry
            or paired != (entry["kind"] == "paired")
            or entry["kind"] not in kinds
            or (splits and entry["split"] not in splits)
        ):
            raise ValueError(f"Unreviewed or ineligible speech example: {audio}")
        if str(row.get("group", "")).startswith("librispeech-reader-") and (
            entry["source"] != "librispeech" or entry["input_speaker"] != row["group"]
        ):
            raise ValueError(
                "LibriSpeech speaker provenance does not match the manifest"
            )
        if "session_id" in row and row["session_id"] != entry["id"]:
            raise ValueError("Session ID differs from review")
        self._check_voice(entry)
        if paired and file_hash(root / row["assistant_wav"]) != entry["target_sha256"]:
            raise ValueError(f"Assistant WAV differs from review for {entry['id']}")
        if entry["input_speaker"] == "silence":
            _verify_silence(audio)
        if paired and entry["target_speaker"] == "silence":
            if row["speech_intervals"]:
                raise ValueError("A silence control has voiced target intervals")
            _verify_silence(root / row["assistant_wav"])
        return entry

    def replay_context(self, path, role, concepts):
        pack = json.loads(path.read_text())
        if (
            row_hash({"role": role, "concepts": concepts, "pack": pack})
            not in self.contexts
        ):
            raise ValueError(
                "Unreviewed role, concepts or evidence pack for WAV replay"
            )

    def prompt(self, path, splits, continuation=False):
        entries = self.inputs.get(file_hash(path), ())
        if not any(
            e["split"] in splits
            and (
                not continuation
                or (e["kind"] == "mono_target" and e["input_speaker"] == self.voice)
            )
            for e in entries
        ):
            raise ValueError(f"Unreviewed or ineligible prompt: {path}")

    def codec(self, rows, split, kind):
        for row in rows:
            entry = self.codes.get(row["sha256"])
            if not entry or entry["id"] != row["session_id"]:
                raise ValueError(f"Unreviewed codec example: {row['session_id']}")
            self._check_voice(entry)
            if entry["split"] != split or entry["kind"] != kind:
                raise ValueError(
                    f"Ineligible {entry['kind']} from {entry['split']} for {split}/{kind}: {entry['id']}"
                )


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--index", type=Path, nargs="+", help="One or more codec indices"
    )
    source.add_argument(
        "--manifest", type=Path, help="Source JSONL or evidence panel JSON"
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=("train", "development", "test", "evaluation", "fixture"),
    )
    parser.add_argument(
        "--kind",
        required=True,
        choices=("paired", "input", "mono_target", "panel", "fixture"),
    )
    args = parser.parse_args()
    admission = Admission()
    if args.index:
        from .shards import Corpus

        corpus = Corpus(args.index)
        corpus.admit(admission, args.split, args.kind)
        count = len(corpus)
    else:
        with args.manifest.open() as f:
            rows = (
                json.load(f)
                if args.kind == "panel"
                else (json.loads(line) for line in f if line.strip())
            )
            count = 0
            for row in rows:
                admission.source(args.manifest.parent, row, {args.kind}, {args.split})
                count += 1
        if not count:
            raise ValueError("Empty source manifest")
    print(f"Admitted {count} {args.kind} examples for {args.split}.")


if __name__ == "__main__":
    main()
