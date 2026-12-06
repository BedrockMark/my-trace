#!/bin/bash -l
#SBATCH --job-name=trace-compare
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=outputs/plan3/compare-%j.log

set -euo pipefail
module load cuda
export DIFFSYNTH_SKIP_DOWNLOAD=True
export PYTHONUNBUFFERED=1
trainer="$PWD/.temp/DiffSynth-Studio"
expected=$(.temp/diffsynth-venv/bin/python -c 'from train.animate_probe import DIFFSYNTH_COMMIT; print(DIFFSYNTH_COMMIT)')
[[ $(git -C "$trainer" rev-parse HEAD) == "$expected" ]] || { echo "DiffSynth revision mismatch" >&2; exit 1; }
export PYTHONPATH="$trainer${PYTHONPATH:+:$PYTHONPATH}"
exec .temp/diffsynth-venv/bin/python -m train.animate_compare --seed 0 --out "outputs/plan3/compare-$SLURM_JOB_ID"
