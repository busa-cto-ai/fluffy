"""Fetch the five pinned human clips for local review and retain their provenance."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

SOURCES = Path(__file__).with_name("listening-sources.json")
BASE = "https://datasets-server.huggingface.co"
MAX_FILE = 8 * 1024 * 1024


def fetch(source, entry, dest):
    offset = entry["offset"]
    dataset, split, config = (
        source["dataset"],
        source["upstream_split"],
        source["config"],
    )
    query = urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": 1,
        }
    )
    with urlopen(BASE + "/rows?" + query, timeout=45) as response:
        item = json.load(response)["rows"][0]
    row = item["row"]
    if item["row_idx"] != offset or row["id"] != entry["id"]:
        raise ValueError("Publisher row changed; review the acquisition manifest")
    url = next(a["src"] for a in row["audio"] if a["type"] == "audio/flac")
    parsed = urlsplit(url)
    prefix = f"/cached-assets/{dataset}/--/{source['revision']}/--/{config}/{split}/{offset}/"
    if (
        parsed.scheme != "https"
        or parsed.netloc != urlsplit(BASE).netloc
        or not parsed.path.startswith(prefix)
    ):
        raise ValueError("Viewer revision or source changed; review before fetching")
    with urlopen(url, timeout=45) as response:
        data = response.read(MAX_FILE + 1)
    if len(data) > MAX_FILE or not data.startswith(b"fLaC"):
        raise ValueError("Expected a bounded FLAC recording")
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError("Listening file differs from the reviewed artifact")
    name = f"{source['id']}-{offset}.flac"
    (dest / name).write_bytes(data)
    return {
        "file": name,
        "sha256": digest,
        "source": dataset,
        "revision": source["revision"],
        "upstream_split": split,
        "source_id": row["id"],
        "speaker_id": row.get("speaker_id"),
        "chapter_id": row.get("chapter_id"),
        "transcript": row["text"],
        "fluffy_split": None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    if out.exists():
        p.error("--out must be a new directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "ready"
        dest.mkdir()
        rows = [
            fetch(source, entry, dest)
            for source in json.loads(SOURCES.read_text())
            for entry in source["rows"]
        ]
        (dest / "manifest.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        dest.rename(out)


if __name__ == "__main__":
    main()
