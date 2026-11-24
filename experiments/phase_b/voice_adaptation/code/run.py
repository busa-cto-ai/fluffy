"""Fit a small aligned-text output adapter and replay held-out speech through LMGen."""
import argparse
import json
import time
import wave
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from moshi.models.lm import LMGen
from moshi.models.lm_utils import _delay_sequence
from moshi.models.loaders import get_moshi_lm

from experiments.phase_a.mimi_codec.code.codec import FRAME, RATE, REPO, REVISION, MimiCodec
from experiments.runs import new_run_path
from .fixtures import EVAL_TICKS, prepare

SEED = 41
CONTEXT = 160


def weight(name):
    return hf_hub_download(REPO, name, revision=REVISION)


@torch.no_grad()
def training_features(model, train, token_ids, assistant_text=None):
    # The pinned model predicts the aligned text token without a text delay.
    assert model.delays[0] == 0 and model.fuser is None
    features, bases, labels = [], [], []
    for i, (word, onset, audio) in enumerate(train):
        text = torch.full_like(audio[:, :1], model.text_padding_token_id)
        text[0, 0, onset] = token_ids[word]
        history_text = text if assistant_text is None else assistant_text[i]
        codes = torch.cat([history_text, audio], 1)
        if codes.shape[-1] >= CONTEXT:
            raise ValueError("Training example exceeds the experiment's context")
        initial = model._get_initial_token()
        delayed = _delay_sequence(model.delays, codes, initial)
        history = torch.cat([initial, delayed[:, :, :-1]], -1)
        hidden, logits = model.forward_text(history)
        features.append(hidden[0].float())
        bases.append(logits[0, 0].float())
        labels.append(text.flatten())
    return torch.cat(features), torch.cat(bases), torch.cat(labels)


def fit(model, train, token_ids, freeze_padding, assistant_text=None):
    features, base, targets = training_features(model, train, token_ids, assistant_text)
    trainable_ids = list(token_ids.values())
    if not freeze_padding:
        trainable_ids.append(model.text_padding_token_id)
    rows = torch.tensor(trainable_ids)
    delta = torch.nn.Parameter(torch.zeros(len(rows), features.shape[-1]))
    optimizer = torch.optim.AdamW([delta], lr=0.001)
    # Give answer onset and all other ticks equal total weight.
    onset = targets != model.text_padding_token_id

    def objective():
        logits = base.index_add(1, rows, F.linear(features, delta))
        losses = F.cross_entropy(logits, targets, reduction="none")
        return (losses[onset].mean() + losses[~onset].mean()) / 2

    first_loss = objective().item()
    for _ in range(80):
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        optimizer.step()
    last_loss = objective().item()
    if not 0 <= last_loss < first_loss:
        raise RuntimeError(f"Failed to reduce training loss: {first_loss} -> {last_loss}")
    return dict(revision=REVISION, rows=rows, delta=delta.detach()), dict(
        examples=len(train), ticks=len(targets), trainable_parameters=delta.numel(),
        optimizer="AdamW", steps=80, learning_rate=0.001, padding_row_frozen=freeze_padding, initial_loss=first_loss, final_loss=last_loss)


@torch.no_grad()
def apply_adapter(model, adapter):
    if adapter["revision"] != REVISION:
        raise ValueError("Adapter requires the pinned Moshiko revision")
    w = model.text_linear.weight
    rows = adapter["rows"].to(w.device)
    updated = w.index_select(0, rows).float() + adapter["delta"].to(w.device)
    w.index_copy_(0, rows, updated.to(w.dtype))


@torch.inference_mode()
def generate(model, codec, tokenizer, evaluation, out, record_text_ticks=False):
    inputs = torch.cat([codes for _, codes in evaluation], 0)
    generator = LMGen(model)
    torch.manual_seed(SEED)
    frames = []
    started = time.monotonic()
    with generator.streaming(len(evaluation)):
        for tick in range(inputs.shape[-1]):
            output = generator.step(inputs[:, :, tick:tick + 1])
            if output is not None:
                frames.append(output.clone())
            if (tick + 1) % 25 == 0:
                print(out.name, tick + 1, "/", inputs.shape[-1], flush=True)
    if len(frames) != inputs.shape[-1] - generator.max_delay:
        raise RuntimeError("Unexpected number of generated frames")
    generation_seconds = time.monotonic() - started
    tokens = torch.cat(frames, -1)
    cases = []
    for index, (case, _) in enumerate(evaluation):
        dest = out / case["id"]
        dest.mkdir(parents=True)
        speech = []
        with codec.stream():
            for frame in tokens[index:index + 1, 1:].split(1, dim=-1):
                speech.append(codec.model.decode(frame))
        pcm = torch.cat(speech, -1).flatten().float().mul(32768).round().clamp(-32768, 32767).short()
        if len(pcm) != FRAME * len(frames):
            raise RuntimeError("Decoded audio length mismatch")
        with wave.open(str(dest / "response.wav"), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
            wav.writeframes(pcm.numpy().astype("<i2").tobytes())
        text = tokens[index, 0].tolist()
        native = tokenizer.decode([t for t in text if t not in (0, model.text_padding_token_id)])
        if record_text_ticks:
            events = [[tick, tokenizer.id_to_piece(token)] for tick, token in enumerate(text)
                      if token not in (0, model.text_padding_token_id)]
            case = dict(**case, text_events=events)
        cases.append(dict(**case, native_text=native, output_frames=len(frames),
                          output_seconds=len(pcm)/RATE, pcm_peak=int(pcm.int().abs().max())))
    return dict(generation_seconds=generation_seconds, cases=cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--freeze-padding", action="store_true", help="adapt only the two answer-token rows")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    codec = MimiCodec(threads=args.threads)
    train, evaluation = prepare(codec)
    print("Prepared", len(train), "training and", len(evaluation), "held-out tracks", flush=True)
    tokenizer = spm.SentencePieceProcessor(model_file=weight("tokenizer_spm_32k_3.model"))
    word_ids = {word: tokenizer.encode(word) for word, _, _ in train}
    if any(len(ids) != 1 for ids in word_ids.values()):
        raise ValueError("Each target word must map to one text token")
    model = get_moshi_lm(weight("model.safetensors"), device="cpu",
                         lm_kwargs_overrides={"context": CONTEXT}).requires_grad_(False)
    adapter, fit_stats = fit(model, train, {word: ids[0] for word, ids in word_ids.items()}, args.freeze_padding)
    torch.save(adapter, args.out / "adapter.pt")
    print("Fit", fit_stats, flush=True)
    report = dict(checkpoint=f"{REPO}@{REVISION}", torch_version=torch.__version__,
                  context_ticks=CONTEXT, evaluation_ticks=EVAL_TICKS, seed=SEED,
                  conditions="CPU BF16 dialogue, FP32 Mimi, LMGen default sampling",
                  fit=fit_stats)
    for arm in ("frozen", "adapted"):
        if arm == "adapted":
            apply_adapter(model, torch.load(args.out / "adapter.pt", weights_only=True))
        report[arm] = generate(model, codec, tokenizer, evaluation, args.out / arm)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
