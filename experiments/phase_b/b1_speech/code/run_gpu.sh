#!/usr/bin/env bash
# Run from an activated PyTorch/Mimi environment on the designated training host.
set -euo pipefail
experiment=$(cd -- "$(dirname -- "$0")/.." && pwd)
repo=$(cd -- "$experiment/../../.." && pwd)
export PYTHONPATH="$repo/src/fluffy/0.2${PYTHONPATH:+:$PYTHONPATH}"
run_dir=${1:?usage: run_gpu.sh RUN_DIRECTORY [TOTAL_STEPS]}
steps=${2:-550}
if ! [[ $steps =~ ^[1-9][0-9]*$ ]] || (( steps <= 4 )); then
    echo 'TOTAL_STEPS must be an integer above four' >&2
    exit 2
fi
data="$experiment/data/paired-v1"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU required"; print(torch.cuda.get_device_name(0), torch.__version__)'
mkdir -p "$run_dir"
python "$experiment/code/verify.py" --data "$data" --out "$run_dir/data-audit.json"
fit="$run_dir/fit"
if [[ ! -f "$fit/last.pt" ]]; then
    python -m fluffy.train --config "$repo/src/fluffy/0.2/experiments/pilot.json" --data "$data/train/codec" \
        --device cuda --steps 4 --save-every 4 --out "$fit" | tee "$run_dir/smoke.log"
fi
python -m fluffy.train --config "$repo/src/fluffy/0.2/experiments/pilot.json" --data "$data/train/codec" \
    --device cuda --steps "$steps" --save-every 55 --out "$fit" --resume | tee -a "$run_dir/fit.log"
actual=$(python -c 'import sys,torch; print(torch.load(sys.argv[1],weights_only=True,map_location="cpu",mmap=True)["step"])' "$fit/last.pt")
if [[ $actual != "$steps" ]]; then
    echo "Checkpoint is at step $actual, requested $steps" >&2
    exit 1
fi
for split in train heldout; do
    dest="$run_dir/step-$actual-$split"
    if [[ ! -f "$dest/scores.json" ]]; then
        # Publish a complete split only after rendering succeeds. Interrupted attempts remain inspectable.
        pending=$(mktemp -d "$run_dir/.render-$split-XXXXXX")
        python "$experiment/code/evaluate.py" render --checkpoint "$fit/last.pt" --device cuda --paced \
            --data "$data" --split "$split" --out "$pending/panel"
        mv -T "$pending/panel" "$dest"
        rmdir "$pending"
    fi
done
