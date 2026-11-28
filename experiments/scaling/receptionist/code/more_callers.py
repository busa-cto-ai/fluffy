"""Additional training callers and paraphrases. Each recording contains a question without an answer."""

import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.admission import file_hash

from .corpus import DAYS, FIELDS, SERVICES, WORK, write_json

FORMS = (
    (
        "On {day}, when can I get into the {site}?",
        "On {day}, when do I have to leave the {site}?",
        "On {day}, where is the room for the {site}?",
    ),
    (
        "What's the opening hour at the {site} for {day}?",
        "What's the closing hour at the {site} for {day}?",
        "What's the room number at the {site} for {day}?",
    ),
    (
        "I'll visit the {site} on {day}. When do the doors open?",
        "I'll visit the {site} on {day}. When do the doors close?",
        "I'll visit the {site} on {day}. Where is the room?",
    ),
    (
        "When is opening time for the {site} this {day}?",
        "When is closing time for the {site} this {day}?",
        "What room is used by the {site} this {day}?",
    ),
    (
        "Does the handbook say when the {site} opens on {day}?",
        "Does the handbook say when the {site} closes on {day}?",
        "Does the handbook give the room for the {site} on {day}?",
    ),
)


def extra_rows():
    for family, forms in enumerate(FORMS):
        for site, s in enumerate(SERVICES):
            for day, d in enumerate(DAYS):
                for field, f in enumerate(FIELDS):
                    for voice in (
                        "kal",
                        "rms",
                        ("am_michael", "af_bella")[(site + day + field + family) % 2],
                    ):
                        yield {
                            "id": f"extra-{family}-{site}-{day}-{field}-{voice}",
                            "site": site,
                            "day": day,
                            "field": field,
                            "text": forms[field].format(site=s, day=d),
                            "split": "train-extra",
                            "speaker": voice,
                            "language": "en",
                        }


def render_rows(scripts, root):
    import subprocess
    import tempfile
    from pathlib import Path

    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    root.mkdir(parents=True, exist_ok=True)
    paths = WORK / "teacher"
    ops = ort.SessionOptions()
    ops.intra_op_num_threads = 3
    ops.inter_op_num_threads = 1
    teacher = Kokoro.from_session(
        ort.InferenceSession(
            str(paths / "kokoro-v1.0.onnx"),
            sess_options=ops,
            providers=["CPUExecutionProvider"],
        ),
        str(paths / "voices-v1.0.bin"),
    )

    # Kokoro's lazy NPZ reader shares a file cursor. Resolve styles before the
    # worker threads begin; the ONNX session can then synthesize concurrently.
    scripts = list(scripts)
    neural = [r for r in scripts if r["speaker"] not in ("kal", "rms")]
    styles = {
        name: teacher.get_voice_style(name)
        for name in sorted({r["speaker"] for r in neural})
    }
    phonemes = {
        text: teacher.tokenizer.phonemize(text, "en-us")
        for text in sorted({r["text"] for r in neural})
    }

    def generate(row):
        path = root / (row["id"] + ".wav")
        if row["speaker"] in ("kal", "rms"):
            with tempfile.TemporaryDirectory() as tmp:
                words = Path(tmp) / "text"
                words.write_text(row["text"])
                pcm = np.frombuffer(
                    subprocess.check_output(
                        [
                            "ffmpeg",
                            "-nostdin",
                            "-v",
                            "error",
                            "-f",
                            "lavfi",
                            "-i",
                            f"flite=textfile={words}:voice={row['speaker']}",
                            "-ac",
                            "1",
                            "-ar",
                            "24000",
                            "-f",
                            "s16le",
                            "pipe:1",
                        ]
                    ),
                    dtype="<i2",
                )
        else:
            x, rate = teacher.create(
                phonemes[row["text"]],
                voice=styles[row["speaker"]],
                lang="en-us",
                speed=1.0,
                trim=False,
                is_phonemes=True,
            )
            assert rate == 24000
            pcm = np.rint(np.clip(x, -1, 1) * 32767).astype("<i2")
        active = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 70)
        pcm = np.pad(pcm[max(0, active[0] - 320) : active[-1] + 321], (3840, 12000))
        with wave.open(str(path), "wb") as w:
            w.setparams((1, 2, 24000, 0, "NONE", "PCM"))
            w.writeframes(pcm.tobytes())
        return {**row, "wav": path.name, "sha256": file_hash(path)}

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(generate, scripts))
    write_json(root / "manifest.json", rows)


def render():
    render_rows(extra_rows(), WORK / "callers/train-extra")


if __name__ == "__main__":
    render()
