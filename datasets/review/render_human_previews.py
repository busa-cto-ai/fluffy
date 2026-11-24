"""Render the ten first-fit listening copies with half a second of trailing silence."""

import json
import wave
from pathlib import Path
from tempfile import NamedTemporaryFile

REVIEW = Path(__file__).resolve().parent
SELECTION = REVIEW.parents[1] / "work/data-review/selection"


def render(source, destination):
    with wave.open(str(source), "rb") as reader:
        params = reader.getparams()
        if params.sampwidth != 2 or params.comptype != "NONE":
            raise ValueError(f"Expected PCM16 audio in {source}")
        audio = reader.readframes(params.nframes)
        frame_bytes = params.nchannels * params.sampwidth
        if len(audio) != params.nframes * frame_bytes:
            raise ValueError(f"Incomplete waveform in {source}")
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        with wave.open(str(pending), "wb") as writer:
            writer.setparams(params)
            writer.writeframes(audio + bytes(params.framerate // 2 * frame_bytes))
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def main():
    report = json.loads((REVIEW / "first-fit.json").read_text())
    manifest = REVIEW.parent / "librispeech/train.jsonl"
    sources = {}
    with manifest.open() as rows:
        for line in rows:
            row = json.loads(line)
            sources[row["session_id"]] = manifest.parent / row["wav"]
    dest = SELECTION / "human-blind"
    dest.mkdir(parents=True, exist_ok=True)
    for corpus, review in report["human_asr"]["corpora"].items():
        for clip in review["utterances"]:
            uid = clip["id"]
            source = sources[uid] if corpus == "LibriSpeech" else SELECTION / f"{uid}.wav"
            render(source, dest / clip["preview"])


if __name__ == "__main__":
    main()
