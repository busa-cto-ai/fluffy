"""Render single-speaker references and export actual phoneme durations for supervision."""

import re
import wave

import numpy as np

from src.admission import file_hash

from .corpus import SPLITS, WORK, write_json
from .voice_text import phrases

VOICE = "af_heart"
SOURCE = "kokoro-onnx/model-files-v1.0"
RATE = 24000

# English clock words absent from the five-minute training lexicon. These are
# the existing Kokoro tokenizer's en-us phonemize/tokenize results for each word.
CLOCK_PHONES = {
    "thirteen": [119, 156, 87, 158, 62, 51, 158, 56],
    "fourteen": [48, 156, 76, 158, 123, 62, 51, 158, 56],
    "sixteen": [61, 156, 102, 53, 61, 62, 51, 158, 56],
    "seventeen": [61, 156, 86, 64, 83, 56, 62, 157, 51, 158, 56],
    "eighteen": [156, 47, 102, 62, 51, 158, 56],
    "nineteen": [56, 156, 43, 102, 56, 62, 51, 158, 56],
}


def annotated_graph():
    import onnx

    root = WORK / "teacher"
    source = onnx.load(root / "kokoro-v1.0.onnx")
    # The v1.0 export sends clipped integer phoneme durations into cumulative alignment.
    source.graph.output.append(
        onnx.helper.make_tensor_value_info(
            "/encoder/Cast_output_0", onnx.TensorProto.INT64, None
        )
    )
    onnx.save(source, root / "aligned.onnx")


def vocabulary(text):
    return re.findall(
        r"[a-z]+(?:'[a-z]+)?|[.,?!]",
        text.lower().replace("a.m.", "ay em.").replace("p.m.", "pee em."),
    )


def aligned_voice(threads=2):
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    root = WORK / "teacher"
    if not (root / "aligned.onnx").exists():
        annotated_graph()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(root / "aligned.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    return session, Kokoro.from_session(session, str(root / "voices-v1.0.bin"))


def phone_ids(text, lexicon):
    ids = [0]
    for i, word in enumerate(vocabulary(text)):
        if i and word not in ".,?!":
            ids.append(16)
        ids.extend(lexicon[word] if word in lexicon else CLOCK_PHONES[word])
    return [*ids, 0]


def render():
    root = WORK / "teacher"
    session, teacher = aligned_voice(4)
    tokenizer = teacher.tokenizer
    style = teacher.get_voice_style(VOICE)
    spelling = {}
    speed = np.array([1.0], dtype=np.float32)
    for split in SPLITS:
        dest = WORK / "speech" / split
        dest.mkdir(parents=True, exist_ok=True)
        rows = []
        for idx, text in enumerate(sorted(set(phrases(split)))):
            words = vocabulary(text)
            for word in words:
                if word not in spelling:
                    if split != "train":
                        raise ValueError(
                            f"Pronunciation missing from training lexicon: {word}"
                        )
                    ph = word if word in ".,?!" else tokenizer.phonemize(word, "en-us")
                    spelling[word] = list(tokenizer.tokenize(ph))
            ids = []
            for i, word in enumerate(words):
                if i and word not in ".,?!":
                    ids.append(16)
                ids.extend(spelling[word])
            phones = [0, *ids, 0]
            wave_out, durations = session.run(
                None,
                {
                    "tokens": np.array([phones], dtype=np.int64),
                    "style": style[len(ids)],
                    "speed": speed,
                },
            )
            durations = durations.flatten()
            assert len(durations) == len(phones) and len(wave_out) == 600 * int(
                durations.sum()
            )
            pcm = np.rint(np.clip(wave_out, -1, 1) * 32767).astype("<i2")
            pcm = np.pad(pcm, (0, RATE // 2))
            path = dest / f"{idx:04}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
                wav.writeframes(pcm.tobytes())
            rows.append(
                {
                    "text": text,
                    "phones": phones,
                    "durations": durations.tolist(),
                    "voice": VOICE,
                    "language": "en",
                    "split": split,
                    "wav": path.name,
                    "sha256": file_hash(path),
                }
            )
        write_json(dest / "manifest.json", rows)
        if split == "train":
            write_json(WORK / "speech/lexicon.json", spelling)
        print(split, len(rows), flush=True)
    write_json(
        WORK / "speech/provenance.json",
        {
            "teacher": SOURCE,
            "voice": VOICE,
            "language": "en-US",
            "model_sha256": file_hash(root / "kokoro-v1.0.onnx"),
            "voice_file_sha256": file_hash(root / "voices-v1.0.bin"),
            "duration_samples": 600,
            "sample_rate": RATE,
            "tail_silence_ms": 500,
        },
    )


if __name__ == "__main__":
    render()
