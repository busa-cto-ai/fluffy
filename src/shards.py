"""Stream prepared sessions into seekable shards. Each index entry addresses one record."""

import argparse
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import torch

from .admission import Admission
from .fixtures import CODEC


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Corpus:
    def __init__(self, indices):
        self.entries = []
        self.fingerprints = []
        self.groups = set()
        seen = set()
        for index in indices:
            path = Path(index)
            path = path / "index.json" if path.is_dir() else path
            raw = path.read_bytes()
            self.fingerprints.append(digest(raw))
            manifest = json.loads(raw)
            if manifest["codec"] != CODEC:
                raise ValueError(f"Unexpected codec in {path}")
            for row in manifest["sessions"]:
                key = row["session_id"]
                if key in seen or row["ticks"] < 1:
                    raise ValueError(f"Duplicate or empty session {key}")
                seen.add(key)
                self.groups.add(row.get("group", key))
                self.entries.append((path.parent, row))
        if not self.entries:
            raise ValueError("Empty corpus")

    def admit(self, admission, split, kind):
        admission.codec((row for _, row in self.entries), split, kind)
        for i in range(len(self.entries)):
            self.raw(i)

    def __len__(self):
        return len(self.entries)

    def raw(self, idx):
        root, row = self.entries[idx]
        with (root / row["file"]).open("rb") as f:
            if "offset" in row:
                f.seek(row["offset"])
                raw = f.read(row["bytes"])
            else:
                raw = f.read()
        if digest(raw) != row["sha256"]:
            raise ValueError(f"Changed session {row['session_id']}")
        return raw

    def __getitem__(self, idx):
        _, row = self.entries[idx]
        return self.decode(self.raw(idx), row)

    @staticmethod
    def decode(raw, row):
        s = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        if (
            s["codec"] != CODEC
            or s["session_id"] != row["session_id"]
            or len(s.get("mono", s.get("user", ()))) != row["ticks"]
        ):
            raise ValueError("Session header mismatch")
        return s


def write_shards(samples, out, limit):
    def records():
        for sample in samples:
            if sample["codec"] != CODEC:
                raise ValueError(f"Unexpected codec for {sample['session_id']}")
            buf = io.BytesIO()
            torch.save(sample, buf)
            yield (
                {
                    "session_id": sample["session_id"],
                    "group": sample.get("group", sample["session_id"]),
                    "ticks": len(
                        sample["mono"] if "mono" in sample else sample["user"]
                    ),
                },
                buf.getbuffer(),
            )

    write_records(records(), out, limit)


def write_records(records, out, limit):
    out = Path(out)
    if out.exists() or limit < 1:
        raise ValueError("Choose a new output directory and a positive shard size")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "ready"
        dest.mkdir()
        rows = []
        ids = set()
        file = None
        shard = 0
        try:
            for meta, raw in records:
                sid = meta["session_id"]
                if sid in ids:
                    raise ValueError(f"Invalid or duplicate session {sid}")
                ids.add(sid)
                if file is None or file.tell() + len(raw) > limit:
                    if file is not None:
                        file.close()
                    name = f"shard-{shard:05d}.bin"
                    file = (dest / name).open("wb")
                    shard += 1
                rows.append(
                    {
                        "file": name,
                        "offset": file.tell(),
                        "bytes": len(raw),
                        "sha256": digest(raw),
                        **meta,
                    }
                )
                file.write(raw)
        finally:
            if file is not None:
                file.close()
        if not rows:
            raise ValueError("Empty corpus")
        (dest / "index.json").write_text(
            json.dumps({"codec": CODEC, "sessions": rows}, indent=2) + "\n"
        )
        os.rename(dest, out)


def mono_samples(manifest, device):
    from .codec import MimiCodec
    from .prepare import encode

    admission = Admission()
    codec = None
    with manifest.open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                admission.source(manifest.parent, row, {"input", "mono_target"})
                if codec is None:
                    codec = MimiCodec(device, threads=2 if device == "cpu" else None)
                codes, _ = encode(codec, manifest.parent / row["wav"])
                yield {
                    key: row[key]
                    for key in ("session_id", "group", "words")
                    if key in row
                } | {"mono": codes, "codec": CODEC}


def _packed_records(indices):
    corpus = Corpus(indices)
    for i, (_, row) in enumerate(corpus.entries):
        raw = corpus.raw(i)
        sample = corpus.decode(raw, row)
        group = row.get("group", sample.get("group", row["session_id"]))
        yield sample | {"group": group}, row["ticks"], raw


def packed_samples(indices):
    for sample, _, _ in _packed_records(indices):
        yield sample


def repack(indices, out, limit):
    records = (
        (
            {
                "session_id": sample["session_id"],
                "ticks": ticks,
                "group": sample["group"],
            },
            raw,
        )
        for sample, ticks, raw in _packed_records(indices)
    )
    write_records(records, out, limit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--index", type=Path, nargs="+")
    source.add_argument("--mono-manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard-mib", type=int, default=128)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    limit = a.shard_mib * 1024**2
    if a.index:
        repack(a.index, a.out, limit)
    else:
        write_shards(mono_samples(a.mono_manifest, a.device), a.out, limit)
