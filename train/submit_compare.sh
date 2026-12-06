#!/bin/bash
# Run from the cluster checkout root.
set -euo pipefail
if ! .temp/diffsynth-venv/bin/python -c 'import av; av.codec.Codec("libx264", "w")'; then
    echo "PyAV with the libx264 encoder is required. On the login node, run:" >&2
    echo "  .temp/diffsynth-venv/bin/python -m pip install --upgrade av" >&2
    exit 2
fi
email=$(.temp/diffsynth-venv/bin/python -c 'from pipeline.env import require; print(require("EMAIL"))')
if [[ "$email" != *@* || "$email" =~ [[:space:]] ]]; then
    echo "Set EMAIL in the checkout's .env" >&2
    exit 2
fi
exec sbatch --mail-user="$email" train/animate_compare.sbatch
