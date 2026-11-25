"""One live causal input stream plus independently cancellable neural speech output."""

import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from src.admission import file_hash
from src.codec import FRAME, MimiCodec
from src.synthesis import load, pcm_chunks

from .listener import LABELS, QUIET_TICKS, RMS_GATE, Listener, features

REVIEWED = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "content_speech/results/connected-01/fit.json"
    ).read_text()
)["checkpoint_sha256"]
PLAYOUT_TICKS = 3
AUDIBLE = 128


class Engine:
    def __init__(self, listener_path, speech_path, device):
        if file_hash(speech_path) != REVIEWED:
            raise ValueError("Expected the human-reviewed connected-speech checkpoint")
        bundle = torch.load(listener_path, map_location="cpu", weights_only=True)
        if tuple(bundle["labels"]) != LABELS:
            raise ValueError("Unexpected listener labels")
        self.listener = Listener(bundle["inputs"]).to(device).eval()
        self.listener.load_state_dict(bundle["weights"])
        self.speech = load(speech_path, device)
        self.input = MimiCodec(device)
        self.output = MimiCodec(device)
        self.listener_hash = file_hash(listener_path)
        self.device = device

    def reply(self, color):
        ids = [self.speech.ids[w] for w in ("please", "find", "the", color, "light")]
        vectors = self.speech.content.weight.detach()[ids]
        return pcm_chunks(self.speech, self.output, vectors)


class Session:
    def __init__(self, engine):
        self.engine = engine
        self.input_stream = engine.input.model.streaming(1)
        self.input_stream.__enter__()
        self.stream = None
        self.epoch = 0
        self.tick = 0
        self.preroll = deque(maxlen=2)
        self.turn = []
        self.quiet = 0
        self.last_signal = -100
        self.overflow = False

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        self.input_stream.__exit__(None, None, None)

    def decide(self, seq):
        engine = self.engine
        events = []
        scores = engine.listener(
            seq, torch.tensor([seq.shape[1]], device=engine.device)
        ).softmax(-1)[0]
        which = int(scores.argmax())
        color = (
            LABELS[which]
            if not self.overflow and float(scores[which]) >= 0.65
            else "other"
        )
        events.append(
            {
                "kind": "decision",
                "label": color,
                "confidence": round(float(scores[which]), 4),
            }
        )
        if color != "other":
            self.epoch += 1
            self.stream = engine.reply(color)
            events.append(
                {"kind": "reply", "epoch": self.epoch, "label": color}
            )
        return events

    def before_output(self, events):
        """Optional speech conditioning after the current input tick has been processed."""

    @torch.inference_mode()
    def step(self, pcm):
        engine = self.engine
        x = torch.from_numpy(pcm.astype(np.float32) / 32768).to(engine.device)[
            None, None
        ]
        codes = engine.input.model.encode(x)
        vector = features(engine.input, codes)[0, 0]
        rms = float(np.sqrt(np.mean(np.square(pcm.astype(float)))) / 32768)
        voiced = rms >= RMS_GATE
        events = []
        if voiced and not self.turn:
            self.turn.extend(self.preroll)
            indices = np.flatnonzero(np.abs(pcm.astype(np.int32)) > AUDIBLE)
            onset = self.tick * FRAME + (int(indices[0]) if len(indices) else 0)
            events.append({"kind": "onset", "sample": onset})
            if self.stream is not None or self.tick - self.last_signal <= PLAYOUT_TICKS:
                old = self.epoch
                if self.stream is not None:
                    self.stream.close()
                    self.stream = None
                self.epoch += 1
                self.last_signal = -100
                events.append(
                    {
                        "kind": "interrupt",
                        "old_epoch": old,
                        "epoch": self.epoch,
                        "sample": onset,
                    }
                )
        if self.turn or voiced:
            self.turn.append(vector)
            self.quiet = 0 if voiced else self.quiet + 1
            if len(self.turn) > 75:
                self.turn = self.turn[-75:]
                self.overflow = True
            if self.quiet == QUIET_TICKS:
                seq = torch.stack(self.turn)[None]
                events.extend(self.decide(seq))
                self.turn.clear()
                self.overflow = False
                self.quiet = 0
        self.preroll.append(vector)
        self.before_output(events)
        out = np.zeros(FRAME, dtype="<i2")
        if self.stream is not None:
            block = next(self.stream, None)
            # The synthesis wrapper's final half second of digital silence is
            # supplied by the ongoing duplex clock after the last learned frame.
            if block is None or len(block) != FRAME:
                self.stream.close()
                self.stream = None
            else:
                out = block.numpy().astype("<i2", copy=False)
                if np.max(np.abs(out.astype(np.int32))) > AUDIBLE:
                    self.last_signal = self.tick
        self.tick += 1
        return self.epoch, out, [dict(e, tick=self.tick - 1) for e in events]
