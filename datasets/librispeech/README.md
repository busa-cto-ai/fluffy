# First speech continuation corpus

The first substantive data selection uses English audiobook speech from LibriSpeech. Use it to learn and validate prediction of subsequent Mimi codes. Each recording has an utterance transcript. Word alignment and conversational responses require separate supervision.

## Frozen splits

The three JSONL files are the actual training inputs, one utterance per line. Each row names the speaker group, LibriVox project, Gutenberg book, transcript, source sample count, native PCM digest and derived WAV path. The speaker and chapter are also encoded in the utterance ID. The paths resolve relative to the manifest.

| Split | Manifest | Audio | Readers | Source |
| --- | --- | ---: | ---: | --- |
| Training | [train.jsonl](train.jsonl) | 85.01 h | 221 | Eligible utterances in SLR12 train-clean-100 |
| Development | [dev.jsonl](dev.jsonl) | 4.93 h | 38 | Eligible utterances in SLR12 dev-clean |
| Blind test | [test.jsonl](test.jsonl) | 5.40 h | 40 | SLR12 test-clean, reserved for final evaluation |

Preserve test first, then development, then training. Exclude a lower-priority row if its reader, source project, book, native PCM hash or exact publisher transcript occurs in a higher-priority source partition. Drop duplicate waveforms within each retained split. Counts by first exclusion reason and manifest digests are in the [split summary](summary.json). These custom filtered splits should be identified in reported results.

## Reproduce the WAVs

Run from the repository root. Allow about 30 GB of free space for archives, temporary conversion and the prepared corpus. Install the preparation dependencies in a Python environment. The script verifies publisher checksums and joins canonical FLAC recordings to their transcriptions and book metadata. It resamples each full 16 kHz recording to mono 24 kHz PCM16 with SoXR HQ, checks the regenerated lists against Git and publishes the output once complete. Use a fresh destination on a new checkout.

```bash
python -m pip install -r datasets/librispeech/requirements.txt
mkdir -p work/data-review/raw
for split in train-clean-100 dev-clean test-clean; do
  curl -fL --retry 2 -C - -o "work/data-review/raw/$split.tar.gz" \
    "https://openslr.magicdatatech.com/resources/12/$split.tar.gz" || exit 1
done
python datasets/librispeech/prepare.py
python datasets/librispeech/verify.py
```

## Prepare the training rig

Install the model's audio requirements and prepare its pinned evidence weights as described in the [run guide](../../src/README.md). Transfer the materialized `work/librispeech-clean/audio/` directory with its relative layout intact or regenerate it on the host. For a full run, encode the training and development splits once with frozen Mimi. Each output directory must be new. Keep the test archive out of training and checkpoint selection.

```bash
python -m src.shards --mono-manifest datasets/librispeech/train.jsonl --device cuda --out work/librispeech-codes/train
python -m src.shards --mono-manifest datasets/librispeech/dev.jsonl --device cuda --out work/librispeech-codes/dev
python -m src.train_stage --stage continuation --config src/presets/pilot.json \
  --train-data work/librispeech-codes/train --val-data work/librispeech-codes/dev \
  --steps 1 --batch 1 --val-sessions 2 --check-only --out runs/librispeech-preflight
```

The check runs forward/backward and validation with zero optimizer updates. Select the actual run budget from measured valid ticks per second and desired exposure. The transcripts have no word-end timestamps in these manifests, so this setup trains codec continuation. The separate [two-word B1 diagnostic](../../experiments/phase_b/b1_speech/README.md) already has encoded inputs and can run on one remote GPU independently.

## Attribution

LibriSpeech © 2014 Vassil Panayotov. Source recordings, transcripts and metadata are distributed under CC BY 4.0. This selection filters the partitions, adds provenance fields and resamples the waveforms. [Publisher and mirrors](https://www.openslr.org/12/) · [Publisher checksums](https://www.openslr.org/resources/12/md5sum.txt) · [Original license notice](LICENSE.txt) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
