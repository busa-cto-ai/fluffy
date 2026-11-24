"""Measure the effect of an aligned answer token on frozen speech prediction."""
import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from moshi.models.loaders import get_moshi_lm

from experiments.phase_a.mimi_codec.code.codec import FRAME, RATE, REPO, REVISION, MimiCodec
from experiments.runs import new_run_path

DATA = Path(__file__).resolve().parents[1] / "data"


def load_pcm(path):
    with wave.open(str(path)) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"Expected 24 kHz mono PCM16 in {path}")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def prepare_tracks(codec, word):
    user = load_pcm(DATA / f"user-{word}.wav")
    answer = load_pcm(DATA / f"assistant-{word}.wav")
    # Round up to a codec boundary and give the assistant two frames to respond.
    start = ((len(user) + FRAME - 1) // FRAME + 2) * FRAME
    ticks = (start + len(answer) + FRAME - 1) // FRAME + 2
    tracks = np.zeros((2, ticks * FRAME), dtype="<i2")
    tracks[0, start:start + len(answer)] = answer
    tracks[1, :len(user)] = user
    active = torch.from_numpy(tracks[0].astype(np.int32).reshape(-1, FRAME)).abs().amax(1) >= 128
    if not active.any():
        raise ValueError(f"No audible assistant frames for {word}")
    encoded = []
    for track in tracks:
        with codec.stream():
            frames = torch.from_numpy(track.astype(np.float32) / 32768).split(FRAME)
            encoded.append(torch.cat([codec.model.encode(x[None, None]) for x in frames], dim=-1))
    return torch.cat(encoded, dim=1), active, hashlib.sha256(tracks.tobytes()).hexdigest()


@torch.inference_mode()
def run(args):
    codec = MimiCodec(threads=args.threads)
    words = ("red", "blue")
    examples = {word: prepare_tracks(codec, word) for word in words}
    del codec

    def weight(name):
        return hf_hub_download(REPO, name, revision=REVISION)

    tokenizer = spm.SentencePieceProcessor(model_file=weight("tokenizer_spm_32k_3.model"))
    model = get_moshi_lm(weight("model.safetensors"), device="cpu", dtype=torch.bfloat16)
    tokens = {word: tokenizer.encode(word) for word in words}
    if any(len(ids) != 1 for ids in tokens.values()):
        raise ValueError(f"Expected single-token answers, got {tokens}")
    trials = []
    for word, other in (words, words[::-1]):
        audio, active, pcm_hash = examples[word]
        onset = int(active.nonzero()[0].item())
        scores = {}
        for condition, token in (("matching", tokens[word][0]), ("swapped", tokens[other][0]),
                                 ("padding", model.text_padding_token_id)):
            text = torch.full_like(audio[:, :1], model.text_padding_token_id)
            text[0, 0, onset] = token
            prediction = model(torch.cat((text, audio), dim=1))
            mask = prediction.mask[0, 0] & active
            if not torch.equal(mask, active):
                raise ValueError("Invalid prediction on one or more scored frames")
            logits = prediction.logits[0, 0, mask].float()
            loss = torch.nn.functional.cross_entropy(logits, audio[0, 0, mask])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite primary audio loss")
            scores[condition] = loss.item()
        trials.append(dict(answer=word, paired_pcm_sha256=pcm_hash, onset_tick=onset,
                           active_ticks=active.nonzero().flatten().tolist(), primary_audio_nll=scores))
        print(word, scores, flush=True)
    return dict(checkpoint=f"{REPO}@{REVISION}", device="cpu", dtype="bfloat16",
                torch_version=torch.__version__, cpu_threads=args.threads, frame_samples=FRAME,
                token_ids=tokens, padding_id=model.text_padding_token_id, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = run(args)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
