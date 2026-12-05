# Plan 3 cluster run

The first job checks whether Wan2.2-Animate can train a LoRA on one L40S. DiffSynth-Studio's upstream Animate example documents a larger multi-GPU configuration. This probe uses 384×384 video, 9 frames at 16 fps, rank 8, BF16 weights, CPU model offload and gradient checkpointing. The separate training reference enters `input_image`; pose and face clips come from the target drawings. [Upstream Animate LoRA example](https://github.com/modelscope/DiffSynth-Studio/blob/32ef37e4fc38400f9fe14b1affd335dad9cdf50d/examples/wanvideo/model_training/lora/Wan2.2-Animate-14B.sh)

## Prepare the inputs locally

Run from the repository root with the project's local Python environment. Regenerate the expression crops with `python -m pipeline.prep.faces` if `data/faces/` is missing. Each export takes a new output directory.

```text
python -m pipeline.prep.wan_dataset --out outputs/plan3/dataset
python -m pipeline.pose.shot --pose wave --expression neutral --size 384 --frames 33 --out outputs/plan3/rig/wave
python -m pipeline.pose.shot --pose jump --expression shocked --size 384 --frames 33 --out outputs/plan3/rig/jump
python -m pipeline.pose.shot --shot-script train/gate_side_view.py --expression neutral --size 384 --frames 33 --out outputs/plan3/rig/side-view
```

`bundle.json` identifies each clip's sequence, matched frame IDs, reference ID and files. `train.csv` includes only reviewed, unique cat-ear drawings. Clips preserve the source drawing holds at 16 fps. The exporter breaks the clip at a cut, a missing face crop or an excluded drawing. `probe.csv` selects two of the training clips. `holdout.csv` contains clips from the full-body sequence `43969809945/s001` and the close-up sequence `40931624627/s057`. The rig shots use the full-body reference `40931624627/0017`.

## Submit the compatibility probe

Sync the checkout and `outputs/plan3/dataset/` to the cluster. Copy `.env.example` to `.env` there if needed and set `EMAIL`. Use a cluster Python environment with CUDA-enabled PyTorch. The batch job runs `module load CUDA` before starting Python. Install the pinned DiffSynth checkout and submit from the repository root.

```bash
git clone https://github.com/modelscope/DiffSynth-Studio.git .temp/DiffSynth-Studio
git -C .temp/DiffSynth-Studio checkout --detach 32ef37e4fc38400f9fe14b1affd335dad9cdf50d
python -m pip install -e .temp/DiffSynth-Studio pandas
python -m pipeline.slurm.submit --out outputs/plan3/probe
```

The job requests one `gpu:l40s:1`, 96 GB system RAM and at most three hours. The submit command passes `.env`'s email to Slurm for end and failure notifications. Add `--dry-run` to inspect the submission without queuing it. Model files download from ModelScope to `.temp/diffsynth-models/`. If compute nodes lack ModelScope access, pre-stage the Animate `diffusion_pytorch_model*.safetensors` shards under `Wan-AI/Wan2.2-Animate-14B/` and the tokenizer under `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/`. DiffSynth redirects the shared VAE, T5 and CLIP files to `DiffSynth-Studio/Wan-Series-Converted-Safetensors/` using the stems in `animate_probe.py` with a `.safetensors` extension. Run submission with `DIFFSYNTH_SKIP_DOWNLOAD=True` to use pre-staged files. [DiffSynth Wan model loader](https://github.com/modelscope/DiffSynth-Studio/blob/32ef37e4fc38400f9fe14b1affd335dad9cdf50d/diffsynth/pipelines/wan_video.py)

Sync back the Slurm log from `outputs/plan3/slurm-logs/` and the probe output directory. A successful run writes `probe-result.json`, `loss.csv` and `step-2.safetensors`. The result records GPU capacity, peak CUDA reserved memory and elapsed time. Use a new `--out` directory for retries. Use the measured headroom and step timing to choose the first training run's clip size and checkpoint interval. If the memory check fails, the next candidate in the design is pose-guided Wan2.1 VACE.

## Review the first trained adapter

Generate samples from the three held-out clips and the three rig shots. In each contact sheet, show the generated drawing and input pose beside the matched held-out drawing or, for rig shots, the canonical reference. For every generated drawing, record whether the expected ears, tail, hair length and face are consistent and whether the pose matches. Mark regions outside the framing as unobservable, and include the numerator and denominator for the 80% identity threshold. Include a pencil-style verdict based on the side-by-side frames. The user decides sample sufficiency from those sheets and verdicts before any reserve data is added.
