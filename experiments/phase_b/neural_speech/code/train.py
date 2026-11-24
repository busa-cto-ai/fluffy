"""Train an acoustic head and the final policy readout on synchronized synthetic tracks."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.phase_b.composed_times.code.train import DATA as TIMES
from experiments.phase_b.owned_duplex.code.model import FRAME, WINDOW, features
from experiments.phase_b.owned_duplex.code.session import load
from experiments.phase_b.owned_duplex.code.train import utterance
from experiments.runs import new_run_path

from .acoustic import BANDS, analyze
from .model import NeuralSpeechPolicy
from .teacher import Teacher

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "utterance_memory/results/fit-cross-voice/policy.pt"
DATA = ROOT / "data/curriculum.json"


def phones_at(phones, durations, positions, vocab):
    bounds = torch.tensor(durations).cumsum(0)
    t = positions * bounds[-1]
    i = torch.searchsorted(bounds, t).clamp_max(len(phones) - 1)
    phase = (t - F.pad(bounds[:-1], (1, 0))[i]) / torch.tensor(durations)[i]
    ids = torch.tensor([0, *(vocab[p] for p in phones), 0])
    return torch.stack([ids[i], ids[i + 1], ids[i + 2]], -1), phase


def teacher_tracks(spec, split, segments, units):
    teacher = Teacher()
    vocab = {"<boundary>": 0}
    sequences, durations, tracks = {}, defaultdict(list), {}
    for fact in spec["train_times"]:
        hour, minute = fact.split(":")
        words = [spec["prefix"], split["hours"][hour], split["minutes"][minute]]
        alignment, pcm, rate = teacher.render(" ".join(words) + ".")
        codes = analyze(pcm, rate)
        segments_by_word = []
        start = 0.0
        for word, phone, end in alignment:
            if word != "0":
                if not segments_by_word or segments_by_word[-1][0] != word:
                    segments_by_word.append((word, []))
                segments_by_word[-1][1].append((phone, start, end))
                vocab.setdefault(phone, len(vocab))
            start = end
        if [w for w, _ in segments_by_word] != " ".join(words).split():
            raise ValueError(f"Unexpected teacher alignment for {fact}")
        offset, targets = 0, []
        for key, phrase in zip(("prefix", hour, minute), words):
            count = len(phrase.split())
            phones = [
                x
                for _, group in segments_by_word[offset : offset + count]
                for x in group
            ]
            offset += count
            names, starts, ends = zip(*phones)
            lengths = torch.tensor(ends) - torch.tensor(starts)
            if sequences.setdefault(key, names) != names:
                raise ValueError("Inconsistent pronunciation within a slot")
            durations[key].append(lengths)
            n = len(segments[key]) * 4
            positions = (torch.arange(n) + 0.5) / n
            ids, phase = phones_at(names, lengths.tolist(), positions, vocab)
            times = starts[0] + positions * (ends[-1] - starts[0])
            targets.append((ids, phase, codes[(times * 100).long()]))
        tracks[fact] = tuple(torch.cat(group) for group in zip(*targets))
    schedule = torch.zeros(units, 4, 3, dtype=torch.long)
    progress = torch.zeros(units, 4)
    for key, ids in segments.items():
        n = len(ids) * 4
        phones, phase = phones_at(
            sequences[key],
            torch.stack(durations[key]).mean(0).tolist(),
            (torch.arange(n) + 0.5) / n,
            vocab,
        )
        schedule[ids] = phones.view(-1, 4, 3)
        progress[ids] = phase.view(-1, 4)
    return tracks, list(vocab), schedule, progress


@torch.no_grad()
def trajectory(model, prompt, path):
    # Duplex clock includes a quiet lookup interval, all teacher-forced output and EOS.
    silence = torch.zeros(1, FRAME, dtype=torch.int16)
    audio = torch.cat(
        [silence.expand(4, -1), prompt, silence.expand(10 + len(path) + 1, -1)]
    )
    begin = len(audio) - len(path) - 1
    target = torch.zeros(len(audio), dtype=torch.long)
    target[begin:-1] = torch.tensor(path, dtype=torch.long)
    previous = F.pad(target[:-1], (1, 0))
    user = (
        F.pad(features(audio), (0, 0, WINDOW - 1, 0))
        .unfold(0, WINDOW, 1)
        .transpose(1, 2)
    )
    own = F.pad(previous, (WINDOW - 1, 0)).unfold(0, WINDOW, 1)
    state = torch.cat([model.core(u, h) for u, h in zip(user.split(64), own.split(64))])
    return state, previous, target, begin


def train(out):
    spec = json.loads(DATA.read_text())
    split = json.loads(TIMES.read_text())
    torch.set_num_threads(2)
    torch.manual_seed(spec["seed"])
    base = torch.load(BASE, weights_only=True, map_location="cpu")
    old, bank, _ = load(BASE)
    segments = base["segments"]
    tracks, phones, schedule, progress = teacher_tracks(
        spec, split, segments, len(bank)
    )
    model = NeuralSpeechPolicy(
        len(bank),
        segments,
        base["hours"],
        base["minutes"],
        len(phones),
        schedule,
        progress,
    )
    missing, extra = model.load_state_dict(old.state_dict(), strict=False)
    assert not extra and all(k.startswith("acoustic_head.") for k in missing)
    model.requires_grad_(False)
    model.speech[-1].requires_grad_(True)
    model.acoustic_head.requires_grad_(True)
    acoustic, policy = [], []
    for v, voice in enumerate(spec["input_voices"]):
        prompts = [
            utterance(t.format(name), voice)
            for t in spec["requests"]
            for name in spec["names"]
        ]
        for j, fact in enumerate(spec["train_times"]):
            path = segments["prefix"] + segments[fact[:2]] + segments[fact[3:]]
            state, previous, target, begin = trajectory(
                old, prompts[(v + j) % len(prompts)], path
            )
            ids, phase, codes = tracks[fact]
            acoustic.append(
                (ids, phase, state[begin:-1].repeat_interleave(4, 0), codes)
            )
            evidence = torch.stack(
                [old.tokenize("" if i < begin else fact) for i in range(len(state))]
            )
            policy.append((state, previous, target, evidence))
        state, previous, target, _ = trajectory(old, utterance("hello", voice), [])
        policy.append(
            (state, previous, target, old.tokenize("")[None].expand(len(state), -1))
        )
    ids, phase, conditioning, codes = [torch.cat(v) for v in zip(*acoustic)]
    states, prev, labels, evidence = [torch.cat(v) for v in zip(*policy)]
    opt = torch.optim.AdamW(model.acoustic_head.parameters(), lr=0.002)
    target = codes.float() / 255
    for _ in range(1600):
        ix = torch.randint(len(ids), (192,))
        y = model.acoustic_head(ids[ix], phase[ix], conditioning[ix])
        t = target[ix]
        loss = (
            F.mse_loss(y[:, :BANDS], t[:, :BANDS]) * 4
            + F.mse_loss(y[:, BANDS], t[:, BANDS])
            + ((y[:, BANDS + 1] - t[:, BANDS + 1]).square() * t[:, -1]).mean()
            + F.mse_loss(y[:, -1], t[:, -1])
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    opt = torch.optim.AdamW(model.speech[-1].parameters(), lr=0.0003)
    for _ in range(120):
        ix = torch.randint(len(states), (128,))
        mem, mask = model.evidence(evidence[ix])
        logits = model.output(states[ix], prev[ix], mem, mask)
        with torch.no_grad():
            teacher = old.output(states[ix], prev[ix], mem, mask)
        policy_loss = F.cross_entropy(logits, labels[ix]) + F.kl_div(
            logits.log_softmax(-1), teacher.softmax(-1), reduction="batchmean"
        )
        opt.zero_grad()
        policy_loss.backward()
        opt.step()
    saved = {k: v for k, v in base.items() if k not in ("bank", "weights", "format")}
    torch.save(
        dict(
            saved,
            format="neural-speech-v1",
            weights=model.state_dict(),
            unit_count=len(bank),
            phone_names=phones,
            phone_schedule=schedule,
            phone_progress=progress,
        ),
        out / "policy.pt",
    )
    report = {
        "base_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
        "seed": spec["seed"],
        "train_times": spec["train_times"],
        "held_out_times": spec["held_out_times"],
        "aligned_dialogues": len(policy),
        "policy_ticks": len(states),
        "acoustic_subframes": len(ids),
        "unique_assistant_utterances": len(tracks),
        "phones": phones,
        "acoustic_loss": loss.item(),
        "policy_loss": policy_loss.item(),
        "acoustic_parameters": sum(p.numel() for p in model.acoustic_head.parameters()),
        "policy_parameters_updated": sum(
            p.numel() for p in model.speech[-1].parameters()
        ),
    }
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train(args.out)
