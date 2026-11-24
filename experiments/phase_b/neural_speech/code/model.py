from experiments.phase_b.utterance_memory.code.model import UtterancePolicy

from .acoustic import AcousticHead, StreamingRenderer


class NeuralSpeechPolicy(UtterancePolicy):
    def __init__(self, units, segments, hours, minutes, phone_count, phones, progress):
        super().__init__(units, segments, hours, minutes)
        self.acoustic_head = AcousticHead(phone_count)
        self.register_buffer("phone_schedule", phones, persistent=False)
        self.register_buffer("phone_progress", progress, persistent=False)

    def make_renderer(self):
        return StreamingRenderer(
            self.acoustic_head, self.phone_schedule, self.phone_progress
        )
