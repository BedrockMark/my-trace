#!/bin/bash
# Usage, from the cluster checkout root:
#   bash train/submit_render.sh compare
#   bash train/submit_render.sh gate [RUN_DIRECTORY] [VARIANTS] [CHECKPOINT_DIRECTORY] [DATASET] [RIG_DIRECTORY]
set -euo pipefail
python=.temp/diffsynth-venv/bin/python
if ! "$python" -c 'import av; av.codec.Codec("libx264", "w")'; then
    echo "PyAV with the libx264 encoder is required. On the login node, run:" >&2
    echo "  $python -m pip install --upgrade av" >&2
    exit 2
fi
email=$("$python" -c 'from pipeline.env import require; print(require("EMAIL"))')
if [[ "$email" != *@* || "$email" =~ [[:space:]] ]]; then
    echo "Set EMAIL in the checkout's .env" >&2
    exit 2
fi
case "${1:-}" in
    compare) exec sbatch --mail-user="$email" train/animate_compare.sbatch ;;
    gate) exec sbatch --mail-user="$email" train/gate.sbatch "${2:-outputs/plan3/gate-v1}" "${3:-base,step-72,step-120}" "${4:-outputs/plan3/train-v1}" "${5:-outputs/plan3/dataset}" "${6:-outputs/plan3/rig}" ;;
    *) echo "Usage: bash train/submit_render.sh compare | gate [RUN_DIRECTORY] [VARIANTS] [CHECKPOINT_DIRECTORY] [DATASET] [RIG_DIRECTORY]" >&2; exit 2 ;;
esac
