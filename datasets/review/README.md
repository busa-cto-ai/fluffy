# Speech dataset admission

A review admits one exact example for one split and use. The trusted review files are listed in the [dataset inventory](../manifest.json). The [current reviews](admitted.jsonl) cover the B1 English pairs, the two B3 prompt panels and one separately identified structural fixture. A source manifest or codec index cannot authorize itself.

## Check a dataset locally

Run from the repository root. Source checks use the Python standard library. Codec checks also require PyTorch and read every indexed payload.

```bash
b1=experiments/phase_b/b1_speech/data/paired-v1
python -m src.admission --manifest "$b1/train/manifest.jsonl" --split train --kind paired
python -m src.admission --index "$b1/train/codec" --split train --kind paired
python -m src.admission --index "$b1/heldout/codec" --split evaluation --kind paired
python -m src.admission --manifest datasets/evidence-panel/panel.json --split evaluation --kind panel
python -m evals.admission
```

Both trainers repeat admission before creating the model or updating weights. Training accepts the `train` split and checkpoint selection accepts `development`. Use `test` for blind testing and `evaluation` for diagnostic panels. B1 can also render its admitted training prompts to diagnose overfitting.

## Admit a new example

1. Review the utterance, its transcript, and any paired reply, prompt or tool evidence for English. Record the recording source, identity of each speaker and the evidence used for review. Withhold mixed-language, uncertain or unidentified speech. Named entities and exact identifiers can occur in English sentences.
2. Add a JSONL record to a versioned review file. Include `id`, `source`, `review`, `language` (`en`), `split`, `kind` and `input_speaker`. Use `src.admission.row_hash(row)` for `row_sha256` and `src.admission.file_hash(wav_path)` for `input_sha256`. The row digest covers transcript, role, evidence, answers, intervals and other fields present. For a new review file, list it under `speech_policy.review_manifests`.
3. Set `kind` to `input` for listening-only mono speech, `mono_target` for assistant-voice continuation, `paired` for synchronized tracks, or `panel` for an evidence question. Paired reviews also require `target_speaker` and `target_sha256`. Use the literal `silence` only for a silent channel. The selected output voice is `production_voice` when configured, otherwise the B1 reference `flite/slt`. The same selection applies across splits. A `mono_target` recording must come from that speaker.
4. Run the source check, then encode through `src.prepare` or `src.shards --mono-manifest`. Match each resulting session ID to the reviewed source and record its index entry’s `sha256` as `codec_sha256` in that review. Run the index check before transfer. Repacking with `src.shards --index` preserves the payload hashes. A changed recording, annotation or serialized payload needs a matching review update.

LibriSpeech stays in the source pool. For each screened input, use `source: librispeech`, its original utterance ID and its manifest’s `librispeech-reader-…` group as the input speaker. No rows from the 221-reader training partition are admitted yet. A reviewed listening input remains ineligible for the current continuation loss, which predicts the source reader’s next audio codes.

B3 binds both the prompt WAV and the case JSON, including all READ variants and expected facts. Standalone WAV replay checks the input and the English context against `speech_policy.replay_contexts`. For a reviewed new context, add the digest of `row_hash({"role": role, "concepts": concepts, "pack": pack})`, language and review reference. Structural tensor and tone checks exercise model wiring separately. Generated model speech still requires independent listening for language and speaker identity.

The [content-speech reviews](content-speech.jsonl) bind the three 32-word acoustic target preparations and 93 complete English SLT sentences to their source WAVs and alignments. The [experiment](../../experiments/phase_b/content_speech/README.md) lists the corpus recipes, vocabulary and reserved prompts.

## Spontaneous English turn timing

The receptionist study uses the University of Edinburgh’s HCRC Map Task audio and NXT timed-unit annotations. Keep the original `q1ec1` audio and annotation archive under `work/data-review/selection/`. The two confirmation recordings use different participants and maps. The scorer verifies each WAV and the annotation archive against the recorded SHA-256 digests. It also checks giver/follower participant assignments and determines channel order from the measured level during each speaker’s solo words. [Source inventory](map-task-endpoints.json) · [Timing study](../../experiments/scaling/receptionist/turn-completion.md)

```bash
dest=work/receptionist/map-task-confirmation
mkdir -p "$dest"
for id in q2ec1 q3ec1; do
  curl --fail --location --output "$dest/$id.mix.wav" \
    "https://groups.inf.ed.ac.uk/maptask/signals/dialogues/$id.mix.wav"
done
```
