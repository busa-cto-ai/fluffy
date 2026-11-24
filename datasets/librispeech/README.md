# LibriSpeech source pool

These English audiobook partitions contain occasional other-language dialogue. For example, training utterance `2136-5147-0014` starts with “Vous savez les malades”. Hold all three splits for utterance-level language review before admitting examples to a training or evaluation set. Each recording has an utterance transcript. Word alignment and conversational responses require separate supervision.

## Frozen splits

The three JSONL files freeze the source candidates, one utterance per line. Each row names the speaker group, LibriVox project, Gutenberg book, transcript, source sample count, native PCM digest and derived WAV path. The speaker and chapter are also encoded in the utterance ID. The paths resolve relative to the manifest.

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

## Eligible use

The training partition has 221 readers. After English review, use diverse speakers on the listening side. The current continuation objective sends each reader’s next codec frame to the speech output head. Using this whole partition as continuation targets would train that head to reproduce many voices. For output training and voice evaluation, choose recordings from the same approved English target speaker across splits, keeping recording sessions and text disjoint. The earlier six-clip continuation preflight performed zero optimizer updates. [Objective](../../src/stages.py) · [B1 single-voice diagnostic](../../experiments/phase_b/b1_speech/README.md)

## Attribution

LibriSpeech © 2014 Vassil Panayotov. Source recordings, transcripts and metadata are distributed under CC BY 4.0. This selection filters the partitions, adds provenance fields and resamples the waveforms. [Publisher and mirrors](https://www.openslr.org/12/) · [Publisher checksums](https://www.openslr.org/resources/12/md5sum.txt) · [Original license notice](LICENSE.txt) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
