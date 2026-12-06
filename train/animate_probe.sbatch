#!/bin/bash -l
#SBATCH --job-name=trace-animate-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --mail-type=END,FAIL

set -euo pipefail

if [[ $# -lt 4 || $# -gt 7 ]]; then
    echo 'Submit with python -m pipeline.slurm.submit [--train [--epochs N]] --out RUN_DIRECTORY' >&2
    exit 2
fi

module load cuda

export PYTHONUNBUFFERED=1
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/.temp/diffsynth-models"
export DIFFSYNTH_DOWNLOAD_SOURCE=modelscope
exec "$1" train/animate_probe.py --dataset "$2" --trainer "$3" --out "$4" "${@:5}"
