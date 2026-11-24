"""Offline Flite teacher. Read segment boundaries and PCM from the same synthesis."""

import ctypes as C
import tempfile
import wave
from ctypes.util import find_library
from pathlib import Path

import torch


class Teacher:
    def __init__(self):
        lib = C.CDLL(find_library("flite"))
        voice = C.CDLL(find_library("flite_cmu_us_slt"))
        ptr, string = C.c_void_p, C.c_char_p

        def bind(name, result, *args):
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = result, args
            return fn

        bind("flite_init", C.c_int)()
        voice.register_cmu_us_slt.restype = ptr
        voice.register_cmu_us_slt.argtypes = [string]
        self.voice = voice.register_cmu_us_slt(None)
        self.synth = bind("flite_synth_text", ptr, string, ptr)
        self.wave = bind("utt_wave", ptr, ptr)
        self.save = bind("cst_wave_save_riff", C.c_int, ptr, string)
        self.relation = bind("utt_relation", ptr, ptr, string)
        self.head = bind("relation_head", ptr, ptr)
        self.next = bind("item_next", ptr, ptr)
        self.name = bind("ffeature_string", string, ptr, string)
        self.end = bind("item_feat_float", C.c_float, ptr, string)
        self.release = bind("delete_utterance", None, ptr)

    def render(self, text):
        utterance = self.synth(text.encode(), self.voice)
        if not utterance:
            raise ValueError(f"Teacher could not synthesize {text}")
        try:
            segments = []
            item = self.head(self.relation(utterance, b"Segment"))
            while item:
                phone = self.name(item, b"name").decode()
                word = self.name(item, b"R:SylStructure.parent.parent.name").decode()
                segments.append((word, phone, self.end(item, b"end")))
                item = self.next(item)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "teacher.wav"
                self.save(self.wave(utterance), bytes(path))
                with wave.open(str(path)) as wav:
                    rate = wav.getframerate()
                    pcm = torch.frombuffer(
                        bytearray(wav.readframes(wav.getnframes())), dtype=torch.int16
                    )
            return segments, pcm, rate
        finally:
            self.release(utterance)
