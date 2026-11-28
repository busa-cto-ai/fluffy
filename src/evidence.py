"""Pinned pretrained BERT for whole, immutable READ passages and retained passages."""

import hashlib
import os
from pathlib import Path

import torch
from torch import nn

from .context import bounded

REPO = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
FILES = {
    "config.json": "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414",
}
ENCODER_ID = f"{REPO}@{REVISION}"


def asset_dir():
    return Path(
        os.environ.get(
            "FLUFFY_BERT_DIR", Path(__file__).resolve().parents[1] / "work/bert-tiny"
        )
    )


def verify(directory):
    for name, expected in FILES.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run python -m src.evidence to prepare the pinned encoder."
            )
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected SHA-256 for {path}")


class PassageEncoder(nn.Module):
    """Body WordPieces attend to the complete body and typed metadata in one forward pass."""

    def __init__(self, output_dim, *, directory=None):
        super().__init__()
        from transformers import BertConfig, BertModel, BertTokenizerFast

        root = directory or asset_dir()
        verify(root)
        self.tokenizer = BertTokenizerFast(
            vocab_file=str(root / "vocab.txt"),
            do_lower_case=True,
            split_special_tokens=True,
        )
        config = BertConfig.from_json_file(str(root / "config.json"))
        # Deterministic publication and chunk replay during fine-tuning.
        config.hidden_dropout_prob = config.attention_probs_dropout_prob = 0.0
        self.bert, info = BertModel.from_pretrained(
            root,
            config=config,
            local_files_only=True,
            use_safetensors=True,
            add_pooling_layer=False,
            output_loading_info=True,
        )
        if any(info[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Incomplete pretrained BERT encoder: {info}")
        self.kv = nn.Linear(config.hidden_size, 2 * output_dim)

    def inputs(self, record, byte_limit, pinned):
        body = bounded(record.text, byte_limit)
        if not body:
            raise ValueError("Empty READ passage")
        tok = self.tokenizer

        def pieces(text):
            return tok.encode(text, add_special_tokens=False)

        prefix = [tok.cls_token_id]
        for name, value, limit in (
            ("source", record.row.source, 64),
            ("title", record.row.title, 64),
            ("section", record.section, 32),
        ):
            prefix.extend(pieces(name + ": " + bounded(value, limit)))
            prefix.append(tok.sep_token_id)
        label = "pinned" if pinned else "evidence"
        if record.truncated or body != record.text:
            label += " truncated"
        prefix.extend(pieces(label + ":"))
        body_ids = pieces(body) or [tok.unk_token_id]
        ids = prefix + body_ids + [tok.sep_token_id]
        if len(ids) > self.bert.config.max_position_embeddings:
            raise ValueError("Full typed READ exceeds the BERT position limit")
        device = self.kv.weight.device
        segments = [0] * len(prefix) + [1] * (len(body_ids) + 1)
        return (
            torch.tensor([ids], device=device),
            torch.tensor([segments], device=device),
            slice(len(prefix), len(ids) - 1),
        )

    def contextual_states(self, record, byte_limit, pinned):
        ids, segments, body = self.inputs(record, byte_limit, pinned)
        # Single unpadded sequence; encoder self-attention sees every position.
        states = self.bert(input_ids=ids, token_type_ids=segments).last_hidden_state
        return states[0, body]

    def forward(self, record, byte_limit, pinned):
        return self.kv(self.contextual_states(record, byte_limit, pinned)).chunk(2, -1)


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download

    directory = asset_dir()
    try:
        verify(directory)
    except FileNotFoundError:
        for name in FILES:
            hf_hub_download(REPO, name, revision=REVISION, local_dir=directory)
        verify(directory)
    print(f"Verified {ENCODER_ID} in {directory}")
