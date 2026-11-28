"""Decide whether microphone activity during browser playout can start a turn."""

from collections import deque

import numpy as np

from experiments.phase_b.b2_duplex.code.listener import RMS_GATE
from experiments.phase_b.b2_duplex.code.session import AUDIBLE, PLAYOUT_TICKS
from experiments.phase_b.b3_evidence.code.data import NOTES
from src.codec import FRAME

from .runtime import GUIDED_PROFILES, guided_catalog
from .session import Session


class PlayoutGuard:
    quiet_barge_frames = 7

    def __init__(self):
        silence = np.zeros(FRAME, dtype=np.float32)
        self.history = deque([silence] * 3, maxlen=3)
        self.pending_frames = 0
        self.clear_frames = 0
        self.start_offset = 0
        self.peak_level = 0.0

    def allow(self, mic, played, in_turn, replying=False):
        reference = played.astype(np.float32) / 32768
        blocks = [*self.history, reference]
        self.history.append(reference)
        loudest = max(float(np.sqrt(np.mean(b * b))) for b in blocks)
        x = mic.astype(np.float32) / 32768
        energy = float(x @ x)
        if in_turn or energy < FRAME * RMS_GATE**2:
            self.pending_frames = self.clear_frames = 0
            return in_turn

        playout = loudest >= RMS_GATE
        overlap = replying or playout
        power = np.mean(x.reshape(4, -1) ** 2, axis=1)
        if playout:
            residual = self.remove_echo(blocks, x)
            power = np.minimum(power, np.mean(residual.reshape(4, -1) ** 2, axis=1))
        levels = np.sqrt(power)
        weak = max(0.009, 0.08 * loudest) if overlap else RMS_GATE
        if overlap and self.pending_frames:
            # A short loud sound and its fading tail count as one burst.
            weak = max(weak, 0.18 * self.peak_level)
        active = np.flatnonzero(levels >= weak)
        if len(active) < 2:
            self.pending_frames = self.clear_frames = 0
            return False
        level = float(np.partition(levels, -2)[-2])
        if not self.pending_frames:
            self.peak_level = level
            start = int(active[0]) * (FRAME // 4)
            audible = np.flatnonzero(np.abs(mic[start:].astype(np.int32)) > AUDIBLE)
            self.start_offset = start + int(audible[0])
        else:
            self.peak_level = max(self.peak_level, level)
        self.pending_frames += 1
        strong = max(0.025, 0.25 * loudest) if overlap else 0.020
        clear = level >= strong
        self.clear_frames = self.clear_frames + 1 if clear else 0
        if overlap:
            return (
                self.clear_frames >= 3 or self.pending_frames >= self.quiet_barge_frames
            )
        return clear or self.pending_frames >= 3

    @staticmethod
    def remove_echo(blocks, x):
        # Compare with the actual rendered samples, allowing 0–240 ms of speaker
        # and capture delay. Remove the best aligned single-gain copy for the
        # onset decision only. The codec always encodes the original microphone.
        window = np.concatenate(blocks)
        dots = np.correlate(window, x, mode="valid")
        energy_sum = np.concatenate(
            ([0.0], np.cumsum(window * window, dtype=np.float64))
        )
        powers = energy_sum[FRAME:] - energy_sum[:-FRAME]
        explained = dots**2 / np.maximum(powers, 1e-8)
        offset = int(explained.argmax())
        return x - window[offset : offset + FRAME] * (
            dots[offset] / max(powers[offset], 1e-8)
        )


class LiveSession(Session):
    profiles = GUIDED_PROFILES
    catalog = staticmethod(guided_catalog)
    question_intents = ("hours", "badge", "light")
    # The same recorded hours question has lower confidence at some positions
    # inside the 80 ms codec frame during continuous microphone capture.
    confidence_by_intent = {"hours": 0.93, "badge": 0.97, "light": 0.97}
    spoken_facts = frozenset(
        value for topic in question_intents for value in NOTES[topic]["values"]
    )

    def __init__(self, engine):
        super().__init__(engine)
        self.guard = PlayoutGuard()
        self.preroll = deque(maxlen=2 + self.guard.quiet_barge_frames)
        self.allow_onset = True
        self.silence = np.zeros(FRAME, dtype="<i2")

    def unmatched_turn(self, seq, intent, confidence, direct_turn):
        self.memory = None
        self.epoch += 1
        self.stream = self.engine.say_fact("unknown")
        if self.overflow:
            reason = "turn_too_long"
        elif direct_turn:
            reason = "direct_route"
        elif intent not in self.question_intents:
            reason = "unsupported_topic"
        else:
            reason = "low_topic_confidence"
        return [
            {
                "kind": "abstain",
                "reason": reason,
                "intent": intent,
                "confidence": round(confidence, 4),
            },
            {"kind": "reply", "label": "unknown", "epoch": self.epoch},
        ]

    def answer_label(self, logits):
        if self.notes.bank is None:
            return "unknown"
        answer = super().answer_label(logits)
        return answer if answer in self.spoken_facts else "unknown"

    def step_capture(self, mic, played):
        # Retain the two original preroll frames plus the candidate's speech
        # while the gate waits. The listener hears the beginning of the question.
        while len(self.preroll) > 2 + self.guard.pending_frames:
            self.preroll.popleft()
        replying = (
            self.stream is not None or self.tick - self.last_signal <= PLAYOUT_TICKS
        )
        self.allow_onset = self.guard.allow(mic, played, bool(self.turn), replying)
        epoch, out, events = self.step(mic)
        if self.guard.pending_frames > 1 and self.allow_onset:
            start = (
                self.tick - self.guard.pending_frames
            ) * FRAME + self.guard.start_offset
            for event in events:
                if event["kind"] in ("onset", "interrupt"):
                    event["sample"] = start
                    event["confirmed_sample"] = self.tick * FRAME
        return epoch, out, events

    def step_features(self, pcm, vector):
        # Only the runtime onset detector sees silence on a rejected frame.
        # The original acoustic vector is still available in the listener preroll.
        return super().step_features(pcm if self.allow_onset else self.silence, vector)
