# Dataset review

The frozen LibriSpeech source pool is reserved for input-side work. English admission is per utterance. The telephone listener study reviewed 44 training clips and used 29 that passed its word and endpoint checks. [Admitted use and controls](../experiments/scaling/receptionist/telephone-listener.md) Training contains 24,058 recordings (85.01 h), development 2,472 (4.93 h), and the sealed test split 2,620 (5.40 h). All three contain resampled 24 kHz mono audio and publisher transcripts. The complete per-utterance manifests are in Git. Media lives under `work/librispeech-clean/`. [Training rows](librispeech/train.jsonl) · [Development rows](librispeech/dev.jsonl) · [Test rows](librispeech/test.jsonl) · [Reproduction and usage limits](librispeech/README.md)

## Language and assistant voice

Use English throughout training, development, blind testing and evaluation, including user speech, transcripts, tool evidence, prompts and expected replies. Include varied English input speakers and accents. Use one fixed English speaker for all voiced assistant targets across splits. Silence controls have no speaker. Keep speaker identity and language separate from answer correctness when listening to generated replies.

For B1 the reference is Flite SLT. The preflight checks the English prompt WAVs and both reviewed answer waveforms. The production voice still needs to be selected and cleared for use. For new corpora, record per-utterance language review and speaker/channel provenance before admission. Set aside mixed-language or uncertain examples. Both trainers check reviewed split, role and codec bytes before any optimizer update. Preparation and scored replay check the source recordings and their reviewed annotations. Language and speaker identity come from corpus review. [Admission commands and review format](review/README.md) · [B1 audit](review/first-fit.json) · [Specification §4.1](../Retargetable_Speech_Native_Tool_Models_Consolidated_v0.2.md#41-why-the-one-output-voice-choice-matters)

## Decisions from the first review

| Capability | Decision and evidence |
| --- | --- |
| No-tool B1 diagnostic | Keep the paired Flite fixture. The operator accepted “red” and “blue” by ear. Unprompted Whisper recognized both distinct answer waveforms and the color in all four answer-bearing held-out questions. The two answers repeat across recordings, so use this fit to test feedback, silence and simple discrimination. |
| Listening and speech continuation | Keep these source partitions for screened listening inputs. On eight training excerpts from eight readers, blind ASR differed from the publisher transcripts by 19 word edits across 262 words, including names and contractions. This is a source spot check. No word-end alignments are supplied. Defer People's Speech until the contributing recordings and speakers can be separated reliably. |
| Assistant voice | Keep the two LJ Speech publisher examples as a single-voice reference. Blind ASR reproduced all 37 reference words. They are read nonfiction. Select a conversational target voice and document permission for that use before freezing voice adaptation data. Keep generated OpenAI questions in the listening panel. [LJ Speech, Ito and Johnson](https://keithito.com/LJ-Speech-Dataset/) |
| Duplex timing | Select HCRC Map Task dialogue `q1ec1` as a reviewed timing example. Its 265.09 s stereo recording has 4.46 s of overlapping annotated words. Giver-only and follower-only word intervals have the strongest signal on different channels. Retain both channels on one clock. Expand by disjoint participant groups and annotate interruptions and repairs before choosing a training split. Reserve this reviewed conversation for development. [HCRC audio and annotations](https://groups.inf.ed.ac.uk/maptask/maptasknxt.html) |
| Turn-completion confirmation | Reserve `q2ec1` and `q3ec1` for timing evaluation with four other English speakers. Verify audio hashes, participant IDs and the stronger channel for each speaker before scoring. [Pinned sources](review/map-task-endpoints.json) · [Download instructions](review/README.md#spontaneous-english-turn-timing) |

The full B1 diagnostic still awaits a remote GPU. For the new human corpus, a CPU preflight encoded four training and two development utterances with frozen Mimi and exercised the pilot continuation trainer with zero optimizer updates. The larger 5,000-hour acquisition remains a proposal. [Review measurements and sample IDs](review/first-fit.json) · [Inventory](manifest.json)

## What is already here?

| Material | Contents | Current use |
| --- | --- | --- |
| B1 paired Flite audio | 11 training sessions (46.64 s) and six held-out sessions (26.24 s). The assistant speaks for just 4.16 s and 2.08 s respectively. Two answer words, one synthetic assistant voice. | Check overfitting, silence and generated feedback. Each JSONL row points to synchronized user/assistant WAVs. [Training manifest](../experiments/phase_b/b1_speech/data/paired-v1/train/manifest.jsonl) · [Held-out manifest](../experiments/phase_b/b1_speech/data/paired-v1/heldout/manifest.jsonl) |
| B3 spoken questions | Three Flite/SLT questions. Original/swapped/withheld conditions reuse the same audio, giving nine trials. The three OpenAI versions repeat those exact questions. | Both voices include a one-second silent tail. Compare voices for intelligibility. All variants of one question belong together. The files are user prompts. Assistant replies are produced by the policy during replay. [Panel cases](evidence-panel/panel.json) · [Flite provenance](evidence-panel/provenance.json) · [OpenAI reference provenance](evidence-panel-openai-v1/provenance.json) |
| Tool wiring | One 36-tick artificial codec trajectory and a two-document library pack. | Check training machinery and evidence visibility. [Fixture index](fixture/index.json) · [Searchable documents](catalog.json) |
| Human source previews | Two LibriSpeech and three People's Speech recordings from publisher training partitions. | Local listening and transcript inspection. Fluffy split unassigned. [Pinned rows and checksums](review/listening-sources.json) |

The B1 manifests live in the repository-level experiment. Include the experiment alongside the dataset when reproducing those historical paired sessions.

## Listen before selecting

Replay the ten first-fit human excerpts in `work/data-review/selection/human-blind/`. Each listening copy contains the entire source utterance followed by 0.5 seconds of digital silence. The listener reported that this pause made the final word noticeably easier to hear. To regenerate them, prepare the LibriSpeech WAVs, place the two LJ Speech publisher examples in `work/data-review/selection/` under their original filenames, and run `python3 datasets/review/render_human_previews.py`. The recorded ASR scores used the original excerpts. [Sample IDs, preview filenames and LJ source URLs](review/first-fit.json)

Start with the same question in [Flite](evidence-panel/friday.wav) and [OpenAI Marin](evidence-panel-openai-v1/friday.wav). The OpenAI files are **AI-generated** with the speech API. Use them as prospective reference prompts. Target-voice training needs a separate source selection and rights decision. To audition these prompts in the release replay, pass `--panel datasets/evidence-panel-openai-v1/panel.json` from the repository root. Replay schedules READ after the last input frame, including the silent tail. For the published timing experiment, use the original Flite WAVs from commit `fa94b07`. [Speech API](https://developers.openai.com/api/docs/guides/text-to-speech) · [Replay](../evals/evidence_panel.py)

Both sets can be replayed offline. From the repository root, render a fresh set with `python evals/make_reference_panel.py --engine flite --out work/data-review/new-flite` (requires FFmpeg with Flite), or use `--engine openai --out work/data-review/new-openai` with a configured API key. Each render keeps the complete waveform and appends 24,000 zero samples. Per-voice provenance records the original sample count and the shipped WAV hash.

Blind Whisper transcription recovered every word in all six regenerated questions, including “Friday”, “badge” and “code”. Each file decoded as 24 kHz mono PCM16, had zero full-scale samples, and ended with at least one second of digital silence. Whole-clip Friday RMS was −16.83 dBFS for Flite and −26.24 dBFS for OpenAI. Match listening volume when comparing the final consonants, pacing and naturalness. Listener acceptance of the regenerated recordings is pending. [Per-file transcripts, measurements and hashes](review/audio-audit.json)

The human samples total 72.35 seconds. The LibriSpeech transcripts are narration from two identified readers. The People's Speech samples include meeting speech and excerpts ending mid-sentence. Their source rows expose a recording ID and transcript but no speaker ID. Inspect speech/transcript agreement and whether each segment retains enough context. Mono excerpts cannot establish interruption timing. These five clips illustrate recording and annotation differences. Extend the review across speakers, recording conditions and clip lengths before choosing a mixture.

## Acquisition strategy

Run from the repository root. This review fetch retrieves five original-format FLAC clips, verifies the pinned source IDs, revisions and SHA-256 digests, and writes `manifest.jsonl` with local paths, available speaker metadata and transcripts. The ignored `work/` directory holds the media. Use a fresh output path for a repeat.

```bash
python datasets/review/fetch_listening.py --out work/data-review/human-v1
```

| Candidate | Acquisition status or next unit | What to resolve |
| --- | --- | --- |
| LibriSpeech | The checksum-verified SLR12 archives are staged for English input selection. | CC BY 4.0. Track reader, book and chapter. Reserve upstream dev/test and check shared LibriVox material across corpora. [Publisher and mirrors](https://www.openslr.org/12/) · [Checksums](https://www.openslr.org/resources/12/md5sum.txt) |
| People's Speech | Fetch one pinned `clean/train-*.parquet` shard. Inspect IDs, durations, transcripts and source provenance before requesting further shards. | Separate source recordings and license subsets. A clean subset label addresses audio selection. Attribution and speaker leakage still need review. [Publisher](https://mlcommons.org/datasets/peoples-speech/) · [Pinned files](https://huggingface.co/datasets/MLCommons/peoples_speech/tree/f10597c5d3d3a63f8b6827701297c3afdf178272/clean) |
| Hi-Fi TTS or consented target voice | SLR109 is a 41 GB archive, 44.1 kHz audiobook speech from ten speakers. Audition one candidate speaker across sessions, or commission a short consented conversational recording first. | Prosody, voice rights and compatibility with the intended single assistant voice. [Hi-Fi TTS](https://www.openslr.org/109/) |
| Fisher English | Confirm LDC access first. Obtain one two-channel SPHERE conversation with its matching transcript for a channel/timing audit. | 8 kHz telephone speech can teach turn timing. Preserve both channels, pauses and overlap. Additional human recordings should include actual interruptions and corrected answers. [Speech and companion catalog](https://catalog.ldc.upenn.edu/LDC2004S13) |
| Libri-Light | Defer broader archive acquisition until the supervised sources have been reviewed and book-level deduplication is available. | Large-scale audiobook continuation; transcription and conversational timing need other sources. [Release and download instructions](https://github.com/facebookresearch/libri-light) |
| Spoken instructions and grounded tool use | Collect synchronized question/reply, repair and no-call sessions. Author versioned source passages, searches, reads and publication events, then record matched answers. | Existing B3 questions cover three known families. Final evaluation requires fresh human questions and unseen documents. [Current panel](evidence-panel/panel.json) |

The [source preparation recipe](librispeech/README.md) covers all three selected archives. For a later People's Speech tranche, select a shard and retain its revision before download.

```bash
mkdir -p work/data-review/raw
hf download MLCommons/peoples_speech clean/train-00000-of-00804.parquet --repo-type dataset \
  --revision f10597c5d3d3a63f8b6827701297c3afdf178272 --local-dir work/data-review/raw/peoples-speech
```

## From reviewed recordings to a training manifest

1. Keep the native media, upstream split, corpus revision, recording ID, speaker, transcript, duration, attribution, license/consent and file hash. For paired tasks also record channel identities, task family and evidence variants. Mark unknown speakers explicitly.
2. After listening, document accepted and rejected sources and why. Group by source recording, speaker or dialogue participants and prompt family as appropriate. Deduplicate across corpora and keep synthetic re-voicings, swapped facts and augmentations of the same example together. Keep any reviewed/tuned panel out of a fresh blind confirmation set.
3. Freeze split membership, then derive 24 kHz mono PCM16 tracks. Resample each duplex channel on the same time base. Write one mono JSONL row per clip with `session_id`, `group`, `wav` and optional aligned `words`. A plain transcript supplies no word-end ticks. Paired JSONL uses two synchronized WAVs, speech intervals and timestamped events. Report unique hours, assistant-voiced hours and overlap separately.
4. Encode each approved split independently with `python -m src.shards --mono-manifest <split.jsonl> --out <codes>` or `python -m src.prepare <paired.jsonl> --out <codes>`. Record the resulting `index.json` under its split in the inventory. The trainer consumes those codec indices. [Mono encoder](../src/shards.py) · [Paired compiler](../src/prepare.py)
