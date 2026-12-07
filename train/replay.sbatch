#!/bin/bash -l
#SBATCH --job-name=trace-replay
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=outputs/plan3/replay-%j.log

# Usage: sbatch train/replay.sbatch RUN_DIRECTORY [VARIANTS] [CHECKPOINT_DIRECTORY] [REPLAY_DIRECTORY]
# Resubmit with the same RUN_DIRECTORY to resume; finished shots are skipped.
set -euo pipefail
run=${1:?run directory}
variants=${2:-base,step-300,step-500}
checkpoints=${3:-outputs/plan3/train-v2}
replay=${4:-outputs/plan3/replay-v1}
module load cuda
export DIFFSYNTH_SKIP_DOWNLOAD=True
export PYTHONUNBUFFERED=1
trainer="$PWD/.temp/DiffSynth-Studio"
expected=$(.temp/diffsynth-venv/bin/python -c 'from train.animate_probe import DIFFSYNTH_COMMIT; print(DIFFSYNTH_COMMIT)')
[[ $(git -C "$trainer" rev-parse HEAD) == "$expected" ]] || { echo "DiffSynth revision mismatch" >&2; exit 1; }
export PYTHONPATH="$trainer${PYTHONPATH:+:$PYTHONPATH}"
exec .temp/diffsynth-venv/bin/python -m train.replay render --run "$run" --replay "$replay" --variants "$variants"     --checkpoints "$checkpoints" --seed 0
