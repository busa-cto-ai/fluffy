"""Compare recorded and model-generated assistant histories on matched speech."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from moshi.models.lm import LMGen
from moshi.models.loaders import get_moshi_lm

from experiments.phase_a.mimi_codec.code.codec import FRAME, RATE, REPO, REVISION, MimiCodec
from experiments.phase_b.text_conditioning.code.run import load_pcm
from experiments.phase_b.voice_adaptation.code.fixtures import synthesize, encode
from experiments.phase_b.voice_adaptation.code.run import CONTEXT, SEED, apply_adapter, fit, generate, weight
from experiments.runs import new_run_path

DATA = Path(__file__).resolve().parents[1] / "data"
TRAIN_SEED = 17


def place(pcm, start, ticks):
    track = np.zeros(ticks * FRAME, dtype="<i2")
    track[start * FRAME:start * FRAME + len(pcm)] = pcm
    return track


def prepare(codec, split):
    train, evaluation = [], []
    ticks = split["evaluation_ticks"]
    for group in ("train", "evaluation"):
        for voice, template in split[group]:
            for word in split["words"]:
                prompt = template.format(word)
                pcm = (synthesize(voice, prompt) if group == "train"
                       else load_pcm(DATA / f"{voice}-{word}.wav"))
                prompt_ticks = (len(pcm) + FRAME - 1) // FRAME
                for start in split["prompt_start_ticks"]:
                    if group == "evaluation":
                        track = place(pcm, start, ticks)
                        if (ticks - start - prompt_ticks) * FRAME < RATE * 3:
                            raise ValueError("Budget at least three seconds for a reply")
                        case = dict(id=f"{voice}-{word}-{start}", expected=word, prompt=prompt,
                                    voice=voice, prompt_start_tick=start, prompt_samples=len(pcm),
                                    input_pcm_sha256=hashlib.sha256(track.tobytes()).hexdigest())
                        evaluation.append((case, encode(codec, track)))
                        continue
                    reply = synthesize("slt", word)
                    reply_start = start + prompt_ticks + 2
                    length = reply_start + (len(reply) + FRAME - 1) // FRAME + 5
                    assistant = place(reply, reply_start, length)
                    active = np.abs(assistant.astype(np.int32)).reshape(-1, FRAME).max(1) >= 128
                    onset = int(np.flatnonzero(active)[0])
                    user = encode(codec, place(pcm, start, length))
                    train.append((word, onset, torch.cat([encode(codec, assistant), user], 1)))
    return train, evaluation


@torch.no_grad()
def replace_histories(model, train, token_ids):
    generator = LMGen(model)
    last_tick = max(onset for _, onset, _ in train) + generator.max_delay
    # Rows past their splice point only fill out the batch; their output is discarded.
    inputs = torch.cat([torch.nn.functional.pad(audio[:, 8:], (0, max(0, last_tick-audio.shape[-1])),
                                                mode="replicate")[:, :, :last_tick]
                        for _, _, audio in train])
    frames = []
    torch.manual_seed(TRAIN_SEED)
    with generator.streaming(len(train)):
        for tick in range(last_tick):
            frame = generator.step(inputs[:, :, tick:tick + 1])
            if frame is not None:
                frames.append(frame.clone())
    generated = torch.cat(frames, -1)
    changed, texts, prefix_stats = [], [], []
    for i, (word, onset, audio) in enumerate(train):
        prefix = generated[i:i + 1, :, :onset]
        if prefix.shape != (1, 9, onset):
            raise ValueError("Incomplete model history")
        pair = audio.clone()
        pair[:, :8, :onset] = prefix[:, 1:]
        text = torch.full_like(pair[:, :1], model.text_padding_token_id)
        text[:, :, :onset] = prefix[:, :1]
        text[0, 0, onset] = token_ids[word]
        changed.append((word, onset, pair))
        texts.append(text)
        prefix_stats.append(dict(word=word, ticks=onset, nonpadding_tokens=int(
            ((prefix[:, 0] != model.text_padding_token_id) & (prefix[:, 0] != 0)).sum())))
    return changed, texts, prefix_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    split = json.loads((DATA / "split.json").read_text())
    codec = MimiCodec(threads=args.threads)
    train, evaluation = prepare(codec, split)
    print("Prepared training and held-out audio", flush=True)
    tokenizer = spm.SentencePieceProcessor(model_file=weight("tokenizer_spm_32k_3.model"))
    token_ids = {}
    for word in split["words"]:
        token_ids[word], = tokenizer.encode(word)
    model = get_moshi_lm(weight("model.safetensors"), device="cpu",
                         lm_kwargs_overrides={"context": CONTEXT}).requires_grad_(False)
    generated, texts, stats = replace_histories(model, train, token_ids)
    report = dict(checkpoint=f"{REPO}@{REVISION}", torch_version=torch.__version__,
                  conditions="CPU BF16 dialogue, FP32 Mimi, LMGen default sampling",
                  prefix_seed=TRAIN_SEED, evaluation_seed=SEED, prefix_stats=stats, fits={})
    for arm, examples, history in (("recorded", train, None), ("generated", generated, texts)):
        adapter, report["fits"][arm] = fit(model, examples, token_ids, True, history)
        torch.save(adapter, args.out / f"{arm}.pt")
        print(arm, report["fits"][arm], flush=True)
    rows = torch.tensor(list(token_ids.values()))
    original = model.text_linear.weight.index_select(0, rows)
    for arm in ("frozen", "recorded", "generated"):
        model.text_linear.weight.index_copy_(0, rows, original)
        if arm != "frozen":
            apply_adapter(model, torch.load(args.out / f"{arm}.pt", weights_only=True))
        report[arm] = generate(model, codec, tokenizer, evaluation, args.out / arm, record_text_ticks=True)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
