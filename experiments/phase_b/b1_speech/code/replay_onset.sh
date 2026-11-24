#!/usr/bin/env bash
# Replay one checkpoint into a new arm directory. Run from the repository root.
set -euo pipefail
arm=${1:?usage: replay_onset.sh parent|ordinary|weighted RUN_DIRECTORY}
run=${2:?missing run directory}
ex=experiments/phase_b/b1_speech
modules=experiments.phase_b.b1_speech.code
case "$arm" in
    parent) checkpoint=runs/b1-phrasing-01/fit/last.pt ;;
    ordinary|weighted) checkpoint="$run/fit/$arm.pt" ;;
    *) echo "Unknown arm: $arm" >&2; exit 2 ;;
esac
dest="$run/$arm"
python -m "$modules.crossed_panel" render --panel onset-confirmation --checkpoint "$checkpoint" --out "$dest/fresh"
python -m "$modules.score_crossed" --crossed "$dest/fresh" --whisper work/whisper-small.en --out "$dest/fresh/score.json"
if [[ $arm != parent ]]; then
    manifest=work/b1-phrasing/clean-train/manifest.jsonl
    python -m "$modules.crossed_panel" render --training-manifest "$manifest" --checkpoint "$checkpoint" --out "$dest/training"
    python -m "$modules.score_crossed" --manifest "$manifest" --crossed "$dest/training" --whisper work/whisper-small.en --out "$dest/training/score.json"
    python -m "$modules.evaluate" render --data "$ex/data/paired-v1" --split heldout --device cuda --checkpoint "$checkpoint" --out "$dest/controls"
fi
