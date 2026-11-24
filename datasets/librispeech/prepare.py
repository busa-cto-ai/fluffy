"""Materialize the locked human-speech continuation split from official LibriSpeech archives."""

import argparse
import hashlib
import io
import json
import re
import tarfile
import tempfile
import wave
from collections import Counter
from pathlib import Path

import soundfile as sf
import soxr

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / "work"
OUTPUT = WORK / "librispeech-clean"
# Process the blind test first so its membership takes priority during deduplication.
PARTITIONS = (
    ("test", "test-clean", "32fa31d27d2e1cad72775fee3f4849a9"),
    ("dev", "dev-clean", "42e2234ba48799c1f50f24a7926300a1"),
    ("train", "train-clean-100", "2a93770f6d5c6c964bc36631d331a522"),
)


def load_partition(archive, subset, dest):
    chapters = {}
    texts = {}
    clips = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            if member.name == "LibriSpeech/CHAPTERS.TXT":
                for line in tar.extractfile(member).read().decode().splitlines():
                    if line.strip() and not line.startswith(";"):
                        chapter, reader, _, partition, project, book, *_ = map(
                            str.strip, line.split("|")
                        )
                        if partition == subset:
                            chapters[chapter] = (reader, project, book)
            elif member.name.endswith(".trans.txt"):
                for line in tar.extractfile(member).read().decode().splitlines():
                    key, text = line.split(maxsplit=1)
                    if key in texts:
                        raise ValueError(f"Duplicate transcript {key}")
                    texts[key] = text
            elif member.name.endswith(".flac"):
                key = Path(member.name).stem
                if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", key) or key in clips:
                    raise ValueError(f"Unexpected utterance {key}")
                reader, chapter, _ = key.split("-")
                if member.name != f"LibriSpeech/{subset}/{reader}/{chapter}/{key}.flac":
                    raise ValueError(member.name)
                data = tar.extractfile(member).read()
                pcm, sr = sf.read(io.BytesIO(data), dtype="int16")
                if sr != 16000 or pcm.ndim != 1 or not len(pcm):
                    raise ValueError(f"Unexpected waveform {key}")
                folder = dest / "audio" / reader
                folder.mkdir(exist_ok=True, parents=True)
                with wave.open(str(folder / f"{key}.wav"), "wb") as wav:
                    wav.setparams((1, 2, 24000, 0, "NONE", "PCM"))
                    wav.writeframes(
                        soxr.resample(pcm, sr, 24000, quality="HQ")
                        .astype("<i2")
                        .tobytes()
                    )
                clips[key] = (
                    len(pcm),
                    hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest(),
                )
    if not clips or clips.keys() != texts.keys():
        raise ValueError(f"Incomplete transcript/audio join for {subset}")
    rows = []
    for key in sorted(clips):
        reader, chapter, _ = key.split("-")
        source_reader, project, book = chapters[chapter]
        if source_reader != reader or not project.isdigit() or not book.isdigit():
            raise ValueError(f"Missing source identity for {key}")
        n, pcm_hash = clips[key]
        rows.append(
            {
                "session_id": key,
                "group": f"librispeech-reader-{reader}",
                "project": project,
                "book": book,
                "samples_16k": n,
                "pcm16_sha256": pcm_hash,
                "transcript": texts[key],
                "wav": f"../../work/librispeech-clean/audio/{reader}/{key}.wav",
            }
        )
    return rows


def prepare(archives):
    if OUTPUT.exists():
        raise FileExistsError(f"Prepared corpus already exists: {OUTPUT}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    blocked = {
        k: set() for k in ("group", "project", "book", "pcm16_sha256", "transcript")
    }
    summary = {}
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        dest = Path(tmp) / "corpus"
        for split, subset, checksum in PARTITIONS:
            archive = archives / f"{subset}.tar.gz"
            with archive.open("rb") as f:
                if hashlib.file_digest(f, "md5").hexdigest() != checksum:
                    raise ValueError(f"Wrong publisher checksum: {archive}")
            rows = load_partition(archive, subset, dest)
            rejected = Counter()
            retained = []
            local_hashes = set()
            for row in rows:
                reason = next(
                    (key for key, values in blocked.items() if row[key] in values), None
                )
                if row["pcm16_sha256"] in local_hashes:
                    reason = "duplicate_audio"
                if reason:
                    rejected[reason] += 1
                    (
                        dest
                        / "audio"
                        / row["session_id"].split("-")[0]
                        / Path(row["wav"]).name
                    ).unlink()
                else:
                    retained.append(row)
                    local_hashes.add(row["pcm16_sha256"])
            if not retained:
                raise ValueError(f"Empty {split} selection")
            for key, values in blocked.items():
                values.update(row[key] for row in rows)
            name = f"{split}.jsonl"
            target = dest / name
            target.write_text(
                "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in retained)
            )
            locked = HERE / name
            if locked.read_bytes() != target.read_bytes():
                raise ValueError(f"Different membership or metadata: {name}")
            summary[split] = {
                "upstream": subset,
                "archive_md5": checksum,
                "upstream_clips": len(rows),
                "excluded": dict(rejected),
                "clips": len(retained),
                "speakers": len({r["group"] for r in retained}),
                "books": len({r["book"] for r in retained}),
                "hours": sum(r["samples_16k"] for r in retained) / 16000 / 3600,
                "manifest_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
            print(split, summary[split], flush=True)
        (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        dest.rename(OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=WORK / "data-review/raw")
    prepare(parser.parse_args().archives)
