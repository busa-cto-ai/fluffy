# Fluffy 0.3 dataset review

**Review status.** The only prepared speech training split is the tiny historical B1 diagnostic. The substantial v0.3 training, development and final-test selections are empty. The 5,000-hour figure is an acquisition proposal. Both repository paths lead here. `datasets/fluffy/0.3` is a symlink to `src/fluffy/0.3/datasets`. [Dataset inventory, candidate sources and split status](manifest.json)

## What is already here?

| Material | Contents | Current use |
| --- | --- | --- |
| B1 paired Flite audio | 11 training sessions (46.64 s) and six held-out sessions (26.24 s). The assistant speaks for just 4.16 s and 2.08 s respectively. Two answer words, one synthetic assistant voice. | Check overfitting, silence and generated feedback. Each JSONL row points to synchronized user/assistant WAVs. [Training manifest](../../../../experiments/phase_b/b1_speech/data/paired-v1/train/manifest.jsonl) · [Held-out manifest](../../../../experiments/phase_b/b1_speech/data/paired-v1/heldout/manifest.jsonl) |
| B3 spoken questions | Three Flite/SLT questions. Original/swapped/withheld conditions reuse the same audio, giving nine trials. The three OpenAI versions repeat those exact questions. | Both voices include a one-second silent tail. Compare voices for intelligibility. All variants of one question belong together. The files are user prompts. Assistant replies are produced by the policy during replay. [Panel cases](evidence-panel/panel.json) · [Flite provenance](evidence-panel/provenance.json) · [OpenAI reference provenance](evidence-panel-openai-v1/provenance.json) |
| Tool wiring | One 36-tick artificial codec trajectory and a two-document library pack. | Check training machinery and evidence visibility. [Fixture index](fixture/index.json) · [Searchable documents](catalog.json) |
| Human source previews | Two LibriSpeech and three People's Speech recordings from publisher training partitions. | Local listening and transcript inspection. Fluffy split unassigned. [Pinned rows and checksums](review/listening-sources.json) |

The B1 manifests live in the repository-level experiment. An export of only the v0.3 source directory includes the B3 fixtures and the review recipes. Retrieve the B1 experiment separately to reproduce those historical paired sessions.

## Listen before selecting

Start with the same question in [Flite](evidence-panel/friday.wav) and [OpenAI Marin](evidence-panel-openai-v1/friday.wav). The OpenAI files are **AI-generated** with the speech API. Use them as prospective reference prompts. Target-voice training needs a separate source selection and rights decision. To audition these prompts in the release replay, pass `--panel datasets/evidence-panel-openai-v1/panel.json` from the release directory. Replay schedules READ after the last input frame, including the silent tail. For the published timing experiment, use the original Flite WAVs from commit `fa94b07`. [Speech API](https://developers.openai.com/api/docs/guides/text-to-speech) · [Replay](../evals/evidence_panel.py)

Both sets can be replayed offline. From the release directory, render a fresh set with `python evals/make_reference_panel.py --engine flite --out work/data-review/new-flite` (requires FFmpeg with Flite), or use `--engine openai --out work/data-review/new-openai` with a configured API key. Each render keeps the complete waveform and appends 24,000 zero samples. Per-voice provenance records the original sample count and the shipped WAV hash.

Blind Whisper transcription recovered every word in all six regenerated questions, including “Friday”, “badge” and “code”. Each file decoded as 24 kHz mono PCM16, had zero full-scale samples, and ended with at least one second of digital silence. Whole-clip Friday RMS was −16.83 dBFS for Flite and −26.24 dBFS for OpenAI. Match listening volume when comparing the final consonants, pacing and naturalness. Listener acceptance of the regenerated recordings is pending. [Per-file transcripts, measurements and hashes](review/audio-audit.json)

The human samples total 72.35 seconds. The LibriSpeech transcripts are narration from two identified readers. The People's Speech samples include meeting speech and excerpts ending mid-sentence. Their source rows expose a recording ID and transcript but no speaker ID. Inspect speech/transcript agreement and whether each segment retains enough context. Mono excerpts cannot establish interruption timing. These five clips illustrate recording and annotation differences. Extend the review across speakers, recording conditions and clip lengths before choosing a mixture.

## Acquisition strategy

Run from `src/fluffy/0.3`. This review fetch retrieves five original-format FLAC clips, verifies the pinned source IDs, revisions and SHA-256 digests, and writes `manifest.jsonl` with local paths, available speaker metadata and transcripts. The ignored `work/` directory holds the media. Use a fresh output path for a repeat.

```bash
python datasets/review/fetch_listening.py --out work/data-review/human-v1
```

| Candidate | First acquisition unit if selected | What to resolve |
| --- | --- | --- |
| LibriSpeech | Use the two reviewed clips first. The next public unit is SLR12 `train-clean-100.tar.gz`, listed as 6.3 GB with publisher MD5. | CC BY 4.0. Track reader, book and chapter. Reserve upstream dev/test and check shared LibriVox material across corpora. [Publisher and mirrors](https://www.openslr.org/12/) · [Checksums](https://www.openslr.org/resources/12/md5sum.txt) |
| People's Speech | Fetch one pinned `clean/train-*.parquet` shard. Inspect IDs, durations, transcripts and source provenance before requesting further shards. | Separate source recordings and license subsets. A clean subset label addresses audio selection. Attribution and speaker leakage still need review. [Publisher](https://mlcommons.org/datasets/peoples-speech/) · [Pinned files](https://huggingface.co/datasets/MLCommons/peoples_speech/tree/f10597c5d3d3a63f8b6827701297c3afdf178272/clean) |
| Hi-Fi TTS or consented target voice | SLR109 is a 41 GB archive, 44.1 kHz audiobook speech from ten speakers. Audition one candidate speaker across sessions, or commission a short consented conversational recording first. | Prosody, voice rights and compatibility with the intended single assistant voice. [Hi-Fi TTS](https://www.openslr.org/109/) |
| Fisher English | Confirm LDC access first. Obtain one two-channel SPHERE conversation with its matching transcript for a channel/timing audit. | 8 kHz telephone speech can teach turn timing. Preserve both channels, pauses and overlap. Additional human recordings should include actual interruptions and corrected answers. [Speech and companion catalog](https://catalog.ldc.upenn.edu/LDC2004S13) |
| Libri-Light | Defer broader archive acquisition until the supervised sources have been reviewed and book-level deduplication is available. | Large-scale audiobook continuation; transcription and conversational timing need other sources. [Release and download instructions](https://github.com/facebookresearch/libri-light) |
| Spoken instructions and grounded tool use | Collect synchronized question/reply, repair and no-call sessions. Author versioned source passages, searches, reads and publication events, then record matched answers. | Existing B3 questions cover three known families. Final evaluation requires fresh human questions and unseen documents. [Current panel](evidence-panel/panel.json) |

Example acquisition commands for a **later** tranche, once selected. These larger downloads were not needed for this review.

```bash
mkdir -p work/data-review/raw
curl -fL --retry 2 -C - -o work/data-review/raw/train-clean-100.tar.gz \
  https://www.openslr.org/resources/12/train-clean-100.tar.gz
echo '2a93770f6d5c6c964bc36631d331a522  work/data-review/raw/train-clean-100.tar.gz' | md5sum -c -
hf download MLCommons/peoples_speech clean/train-00000-of-00804.parquet --repo-type dataset \
  --revision f10597c5d3d3a63f8b6827701297c3afdf178272 --local-dir work/data-review/raw/peoples-speech
```

## From reviewed recordings to a training manifest

1. Keep the native media, upstream split, corpus revision, recording ID, speaker, transcript, duration, attribution, license/consent and file hash. For paired tasks also record channel identities, task family and evidence variants. Mark unknown speakers explicitly.
2. After listening, document accepted and rejected sources and why. Group by source recording, speaker or dialogue participants and prompt family as appropriate. Deduplicate across corpora and keep synthetic re-voicings, swapped facts and augmentations of the same example together. Keep any reviewed/tuned panel out of a fresh blind confirmation set.
3. Freeze split membership, then derive 24 kHz mono PCM16 tracks. Resample each duplex channel on the same time base. Write one mono JSONL row per clip with `session_id`, `group`, `wav` and optional aligned `words`. A plain transcript supplies no word-end ticks. Paired JSONL uses two synchronized WAVs, speech intervals and timestamped events. Report unique hours, assistant-voiced hours and overlap separately.
4. Encode each approved split independently with `python -m fluffy.shards --mono-manifest <split.jsonl> --out <codes>` or `python -m fluffy.prepare <paired.jsonl> --out <codes>`. Record the resulting `index.json` under its split in the inventory. The trainer consumes those codec indices. [Mono encoder](../fluffy/shards.py) · [Paired compiler](../fluffy/prepare.py)
