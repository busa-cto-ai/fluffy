# Model weights

Training writes resumable checkpoints to `runs/<run-id>/`. The shared-policy stage trainer writes `last.pt`, the best validation snapshot to `best.pt`, and provenance to `run.json`. The modular fits produce named files such as `reader.pt`. Keep optimizer state and intermediate candidates with their training run.

Two earlier studies have different paths. The 12-layer B1 speech checkpoint is `runs/b1-laptop-5090-01/fit/last.pt`. The separate pooled/token office-hours comparison wrote its listener and per-seed reader heads to `work/matched-grounding/`. Those fitted heads belong to the manuscript comparison. The B4 release below serves the autonomous retrieval model. [B1 run](../experiments/phase_b/b1_speech/README.md) · [Matched readers](../experiments/phase_b/matched_grounding/README.md)

An inference release has a small manifest in Git and a directory of weights outside Git. The manifest identifies the files by SHA-256 and records their sources, the baseline revision and the evaluation scorecard. `b4-handbook-v1` is the modular English feasibility baseline. Its seven fitted components, frozen Mimi, BERT-Tiny configuration, weights and vocabulary occupy about 421 MiB. The handbook lives in the checkout so it can be revised independently. [Manifest](b4-handbook-v1.json) · [Handbook](../experiments/phase_b/b4_retrieval/data/catalog.json) · [Baseline scorecard](../experiments/phase_b/b4_retrieval/results/primary/report.json)


The receptionist study keeps acoustic weights, voice identity and pronunciation lexicon in each run’s `voice.pt`. A new refinement from a parent inference checkpoint starts a fresh AdamW optimizer. The long waveform run resumes its own optimizer and random generators from `runs/receptionist-voice-long-wave-01/training/last.pt`. Its `training/voice-step-*.pt` snapshots correspond to individual development evaluations in `progress.json`. The evidence reader keeps its own `last.pt` and development-selected `reader.pt` in `runs/receptionist-reader-long-01/`. [Receptionist training and audition](../experiments/scaling/receptionist/README.md)

## Download the B4 release

On a machine with Python 3.12, run these commands from the checkout. The downloader fetches the seven Fluffy-fitted checkpoints (38.4 MB, MIT) from Hugging Face, the frozen Mimi codec from Kyutai (CC BY 4.0) and the three frozen BERT-Tiny files from Google (Apache 2.0). All three repositories are public. The installer pins each upstream revision and verifies all 11 SHA-256 digests before installing the bundle. [Fluffy checkpoints and model card](https://huggingface.co/natbusa/fluffy-b4-handbook-v1) · [Kyutai model card](https://huggingface.co/kyutai/moshiko-pytorch-bf16) · [Google model card](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) · [Release manifest](b4-handbook-v1.json)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-audio.txt
python -m src.model_store download b4-handbook-v1
python -m src.model_store verify b4-handbook-v1
```

## Prepare or restore B4

On the machine with the original fits, run these commands from the repository root in the audio environment. Preparation copies from the local training runs, `work/bert-tiny/` and the pinned Mimi snapshot in the Hugging Face cache. It verifies the copies before publishing the directory. Repeating the command checks the existing release. [Environment setup](../src/README.md) · [Rebuild the original fits](../experiments/phase_b/b4_retrieval/README.md#reproduce)

```bash
python -m src.model_store prepare b4-handbook-v1
python -m src.model_store verify b4-handbook-v1
```

To restore on another host, copy the complete `models/weights/b4-handbook-v1/` directory and use the checkout containing its manifest and loader. Run `verify` there. For a different storage volume, pass the exact release directory with `--directory /path/to/b4-handbook-v1`. The checked-in manifest identifies the required bytes. Back up the verified directory to a private artifact store for use beyond this laptop.

## Use the same release for evaluation and serving

```bash
bundle=models/weights/b4-handbook-v1
python -m experiments.phase_b.b4_retrieval.code.evaluate runs/b4-release-replay \
  --handbook reserved --model-dir "$bundle"
python -m experiments.phase_b.b4_retrieval.code.serve --model-dir "$bundle" --port 9023
```

Use a fresh replay output path. Offline scoring also needs FFmpeg and the pinned Whisper small.en files under `work/whisper-small.en/`. Whisper only scores the generated audio. The server loads all neural weights from the release and reads its code, handbook and web assets from the checkout. [Whisper revision and file check](../experiments/phase_b/b1_speech/code/score_crossed.py) · [Browser and interruption checks](../experiments/phase_b/b4_retrieval/README.md#reproduce)

## Guided B4 handbook demo

Start the server from the repository root in the audio environment. It verifies the frozen release at `models/weights/b4-handbook-v1` during startup. On the laptop the guided B4 demo uses port 9038 and the scaled receptionist uses port 9037.

```bash
python -m experiments.phase_b.b4_retrieval.code.serve --model-dir models/weights/b4-handbook-v1 --port 9038 --traces runs/b4-handbook-voice-lab/live
```

Open the [B4 voice lab](http://127.0.0.1:9038/). Choose office hours, badge pickup or light color. **Run recorded question** sends the displayed wording through the audio input. **Start microphone** lets you ask it yourself. Expand **Facts in this handbook** under the passage to inspect the selected handbook’s entries. With the microphone on, switch to **Updated handbook** and repeat the question to hear the new fact. Switch to **Empty handbook** to hear “I do not know.” The topic buttons supply examples. B4 infers the request from speech and uses its original voice throughout.

## Frozen receptionist development candidate

The current-schedule development bundle, `receptionist-candidate-05`, adds a learned sentence-status classifier to candidate 03's ModernBERT reader. All existing span-reader weights, the listener, search policy, single American-English renderer and Mimi match candidate 03. Candidate 04 retains the narrower training vocabulary for comparison. Candidate 03 remains the baseline for the clause-trained voice and the pending blind listen. Candidate 02 retains the earlier renderer and candidate 01 the earlier listener. [Candidate 05 manifest](receptionist-candidate-05.json) · [Matched development scorecard](../experiments/scaling/receptionist/results/candidate-05-development.json) · [Candidate 03 baseline](receptionist-candidate-03.json)

```bash
python -m src.model_store prepare receptionist-candidate-05
python -m src.model_store verify receptionist-candidate-05
python -m experiments.scaling.receptionist.code.serve --model-dir models/weights/receptionist-candidate-05 --traces runs/receptionist-candidate-05/live --port 9031 --passage-context
```

Open `http://localhost:9031` for the microphone trial. In passage-context mode, ask when the office opens on Monday, then repeat the question for each successive menu entry. The handbook moves from current rules at the end to superseded rules only, then restores the current rules at the beginning. Omit the flag to run the original receptionist correction and revision scenarios. For offline replay, pass the same `--model-dir` to `experiments.scaling.receptionist.code.evaluate`. A renamed bundle directory requires `--release receptionist-candidate-05`.

## Live test of the speech-conditioned receptionist

From the repository root in the receptionist audio environment, start the local GPU server and open [the voice lab](http://localhost:9037).

```bash
python -m experiments.scaling.receptionist.code.service_fusion_live
```

Choose **Start microphone** to speak or **Run recorded question** to send the study’s Monday telephone-hours question through the same audio path. With **Original hours**, the published time is 10 a.m. Select **Swapped service hours** and repeat it for 9 a.m. Select **Empty handbook** to test abstention. The page displays the planned reply, the emitted SEARCH, the READ source and the selected excerpt. The audible-frame counter measures actual browser playout.

The server loads the evaluated `speech-37` reader and lexical listener alongside candidate 05’s retrieval policy, voice and frozen assets. It checks their hashes against the replay scorecard. The default research run is `runs/receptionist-service-fusion-01/`. Its `replay/speech-37/caller-kal-0-1.wav` enables the recorded-question control. The microphone works independently. Stopped sessions save their rendered audio and timing under `live/<session>/` in that run. [Scaling appendix](../archived/Fluffy_Scaling_Study.md) · [Launcher](../experiments/scaling/receptionist/code/service_fusion_live.py)
