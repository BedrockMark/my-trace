#!/bin/bash
# Run from the cluster checkout root.
set -euo pipefail
email=$(.temp/diffsynth-venv/bin/python -c 'from pipeline.env import require; print(require("EMAIL"))')
if [[ "$email" != *@* || "$email" =~ [[:space:]] ]]; then
    echo "Set EMAIL in the checkout's .env" >&2
    exit 2
fi
exec sbatch --mail-user="$email" train/animate_compare.sbatch
