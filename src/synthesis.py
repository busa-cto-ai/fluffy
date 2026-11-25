"""Word embedding to free-running Mimi frames for the B1 content diagnostic."""

import argparse
import re
import wave
from itertools import groupby
from pathlib import Path

import torch
from torch import nn

from .admission import Admission
from .codec import RATE, MimiCodec
from .model import decode_books

BOOKS = 8
CODES = 2048
START = CODES


class ContentSpeech(nn.Module):
    """A single-voice acoustic head with one 80 ms output tick per step."""

    def __init__(self, words, max_ticks, width=128, connected=False):
        super().__init__()
        self.connected = connected
        if connected:
            self.neighbors = nn.Sequential(
                nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, width)
            )
        self.words = tuple(words)
        self.ids = {word: i for i, word in enumerate(words)}
        self.content = nn.Embedding(len(words), width)
        self.position = nn.Embedding(max_ticks, width)
        self.duration = nn.Linear(width, max_ticks)
        self.codes = nn.Embedding(BOOKS * (CODES + 1), width)
        self.register_buffer("offsets", torch.arange(BOOKS) * (CODES + 1))
        self.state = nn.Sequential(
            nn.Linear(2 * width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
            nn.LayerNorm(width),
        )
        self.depth = nn.GRUCell(width, width)
        self.heads = nn.ModuleList(nn.Linear(width, CODES) for _ in range(BOOKS))

    def text_embeddings(self, text):
        if not re.fullmatch(r"[A-Za-z ,.!?]+", text):
            raise ValueError("Expected spelled-out English words")
        words = re.findall(r"[a-z]+", text.lower())
        if not words or any(w not in self.ids for w in words):
            raise ValueError(
                f"Expected words from the checkpoint vocabulary: {self.words}"
            )
        return self.content(
            torch.tensor([self.ids[w] for w in words], device=self.offsets.device)
        )

    def combine_neighbors(self, left, center, right):
        return center + self.neighbors(torch.cat([left, center, right], dim=-1))

    def contextualize(self, embeddings):
        if not self.connected:
            return embeddings
        padding = torch.zeros_like(embeddings[:1])
        left = torch.cat([padding, embeddings[:-1]])
        right = torch.cat([embeddings[1:], padding])
        return self.combine_neighbors(left, embeddings, right)

    def forward(self, content, tick, previous, targets=None):
        pos = self.position(tick)
        context = content + pos + content * pos
        feedback = self.codes(previous + self.offsets).mean(1)
        state = self.state(torch.cat([context, feedback], dim=-1))
        return decode_books(
            state, self.codes, self.offsets, self.depth, self.heads, targets
        )

    @torch.inference_mode()
    def frames(self, embeddings):
        """Yield (reset codec stream, [1, 8, 1] generated codes), with no audio inputs."""
        if embeddings.ndim != 2 or embeddings.shape[1] != self.content.embedding_dim:
            raise ValueError("Expected one content embedding per word")
        embeddings = self.contextualize(embeddings)
        previous = self.offsets.new_full((1, BOOKS), START)
        first = True
        for vector, count in zip(
            embeddings, self.duration(embeddings).argmax(-1).tolist(), strict=True
        ):
            if not self.connected:
                previous = self.offsets.new_full((1, BOOKS), START)
            for tick in range(count + 1):
                logits = self(vector[None], self.offsets.new_tensor([tick]), previous)
                previous = logits.argmax(-1)
                yield (
                    first or (not self.connected and tick == 0),
                    previous.unsqueeze(-1),
                )
                first = False


@torch.inference_mode()
def pcm_chunks(model, codec, embeddings):
    # Reset at the same boundaries used when encoding the training targets.

    def words():
        index = -1
        for first, codes in model.frames(embeddings):
            index += int(first)
            yield index, codes

    for _, frames in groupby(words(), key=lambda pair: pair[0]):
        with codec.stream():
            for _, codes in frames:
                pcm = codec.model.decode(codes).flatten()
                yield pcm.mul(32768).round().clamp(-32768, 32767).short().cpu()
    yield torch.zeros(RATE // 2, dtype=torch.int16)


def save_audio(model, codec, text, path):
    embeddings = model.text_embeddings(text)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        for chunk in pcm_chunks(model, codec, embeddings):
            wav.writeframes(chunk.numpy().astype("<i2", copy=False).tobytes())


def load(path, device):

    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["voice"] != Admission().voice or bundle["language"] != "en":
        raise ValueError("Checkpoint differs from the admitted English assistant voice")
    model = ContentSpeech(**bundle["config"])
    model.load_state_dict(bundle["weights"])
    return model.eval().to(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("text")
    parser.add_argument("wav", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    save_audio(
        load(args.checkpoint, args.device), MimiCodec(args.device), args.text, args.wav
    )
