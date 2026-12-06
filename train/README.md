# Plan 3 cluster run

The first job checks whether Wan2.2-Animate can train a LoRA on one L40S. DiffSynth-Studio's upstream Animate example documents a larger multi-GPU configuration. This probe uses 384×384 video, 9 frames at 16 fps, rank 8, BF16 weights, CPU model offload and gradient checkpointing. The separate training reference enters `input_image`; pose and face clips come from the target drawings. [Upstream Animate LoRA example](https://github.com/modelscope/DiffSynth-Studio/blob/32ef37e4fc38400f9fe14b1affd335dad9cdf50d/examples/wanvideo/model_training/lora/Wan2.2-Animate-14B.sh)

## Status

Cluster setup is complete and `train-v1` has finished on one L40S: 120 optimizer steps in 15 minutes, peak CUDA reserved memory 15.6 GB of 47.7 GB, and LoRA checkpoints every 24 steps. Mean loss per 24 steps fell from 0.137 to 0.074. Four steps logged exactly 0.0; the pinned DiffSynth loss weight is zero at the noisiest timestep, which bf16 rounding selects about 1% of the time.

Comparison job 2829692 rendered the held-out close-up and the rig wave at 384² with 20 sampling steps. The wave at step 120 follows the pose in the trained pencil style. The close-up failed for both models because the pose sat at the bottom edge of the frame; the renderer now reframes it.

## Pending

### 1. Render the revised comparison

From the cluster checkout root, after pulling the latest code, run `bash train/submit_compare.sh` and retrieve `outputs/plan3/compare-<job-id>/` and its log as described in [Compare base Wan and step 120](#compare-base-wan-and-step-120). Check that the reframed close-up keeps the face and paws in frame and that step 120 is closer to the held-out drawing than base Wan.

### 2. Build the sample-sufficiency review

Generate samples from the three held-out clips and the three rig shots. In each contact sheet, show the generated drawing and input pose beside the matched held-out drawing or, for rig shots, the canonical reference. For every generated drawing, record whether the expected ears, tail, hair length and face are consistent and whether the pose matches. Mark regions outside the framing as unobservable, and include the numerator and denominator for the 80% identity threshold. Include a pencil-style verdict based on the side-by-side frames. The user decides sample sufficiency from those sheets and verdicts before any reserve data is added.

This needs code that is not written yet: the comparison renders only the close-up and the wave. It must also render the two `43969809945/s001` held-out clips and the jump and side-view rig shots, then build the contact sheets.

## Compare base Wan and step 120

For the paired close-up and wave, run `bash train/submit_compare.sh` from the cluster checkout root.
It checks PyAV and the H.264 encoder before requesting a GPU. If that check fails, run
`.temp/diffsynth-venv/bin/python -m pip install --upgrade av` on the login node and retry.
The submitter requests end and failure emails at the address in `.env`.
Slurm writes the log to `outputs/plan3/compare-<job-id>.log`.
The renderer writes `close-up.mp4` and `wave.mp4` to the adjacent `compare-<job-id>/` folder.
Both clips run for 33 frames at 16 fps. The close-up reframes the nine held-out
frames around the face and paws. It runs the synchronized pose, face and target
forward and backward twice. Both model variants generate all 33 frames.
Each model renders at 512×512 with 32 sampling steps. The comparison preserves
that resolution in each generated panel. These settings take more GPU time than
the initial 384×384, 20-step comparison.
For earlier jobs submitted with the original script, check `./slurm-<job-id>.out` in the submission directory.

## Cluster setup (done)

### Upload the dataset in WinSCP

On the server, enter the root of the fresh Git checkout and create the upload destination.

```bash
cd my-trace
mkdir -p outputs/plan3 .temp
```

In WinSCP, open `E:\school\playground\my_trace\outputs\plan3` in the **local** pane and `my-trace/outputs/plan3` inside the server checkout in the **remote** pane. Drag the whole **`dataset`** folder from left to right. The remote `dataset/` folder should directly contain `bundle.json`, `probe.csv`, `train.csv`, `holdout.csv`, and the `train/` and `holdout/` subfolders.

### Set your email and install the trainer

Run on the server from the same checkout. Replace `you@example.com` with the email address that should receive the Slurm completion and failure messages. Use a cluster Python 3.11 or newer for the virtual environment.

```bash
printf 'EMAIL=%s\n' 'you@example.com' > .env
module load cuda
python3 -m venv .temp/diffsynth-venv
source .temp/diffsynth-venv/bin/activate
git clone https://github.com/modelscope/DiffSynth-Studio.git .temp/DiffSynth-Studio
git -C .temp/DiffSynth-Studio checkout --detach 32ef37e4fc38400f9fe14b1affd335dad9cdf50d
python -m pip install -e .temp/DiffSynth-Studio pandas
python -c 'import torch; assert torch.version.cuda, "Install a CUDA-enabled PyTorch build"; print("PyTorch CUDA build", torch.version.cuda)'
```

If the last command reports a CPU-only build, use the Linux pip command for the CUDA version available on your cluster, then repeat the check. This check reads the installed build's CUDA version without opening a GPU on the login node. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

### Stage the model files

Run this from the server checkout on a host that can reach ModelScope. It downloads the four Animate shards, the converted VAE, T5 and CLIP weights, and the UMT5 tokenizer into `.temp/diffsynth-models/`. This step uses no GPU.

```bash
.temp/diffsynth-venv/bin/python -m train.animate_models
```

If the login node also blocks ModelScope, run `uv run --with modelscope python -m train.animate_models` from the local checkout on a machine that can reach it. Then copy `.temp/diffsynth-models/` into `.temp/` in the server checkout with WinSCP. Keep the repository and tokenizer subdirectories intact.

### Submit the probe

Run these commands from the server checkout root. The submitter checks the staged files before it calls `sbatch` and tells DiffSynth to load them offline. The batch job runs `module load cuda` before starting Python on the GPU node.

```bash
probe_python=.temp/diffsynth-venv/bin/python
"$probe_python" -c 'from pathlib import Path; from train.animate_probe import read_probe; print("Probe dataset (size, frames)", read_probe(Path("outputs/plan3/dataset")))'
"$probe_python" -m pipeline.slurm.submit --out outputs/plan3/probe --dry-run
"$probe_python" -m pipeline.slurm.submit --out outputs/plan3/probe
```

Slurm prints the job ID. Check the queue with `squeue -u "$USER"` or wait for the email. When the job ends, use WinSCP to download `outputs/plan3/probe/` and the matching `outputs/plan3/slurm-logs/trace-animate-probe-<job-id>.log` from the server. A successful run writes `probe-result.json`, `tensorboard_log/loss.csv` and `step-2.safetensors` in `probe/`. Send back the log if the job fails before it creates the output folder. Bring the result and log into this chat so we can choose the first training configuration.

### Cluster notes

The job requests one `gpu:l40s:1`, 96 GB system RAM and at most three hours. On clusters where compute nodes can reach ModelScope, set `DIFFSYNTH_SKIP_DOWNLOAD=False` when submitting to allow downloads in the batch job. [DiffSynth Wan model loader](https://github.com/modelscope/DiffSynth-Studio/blob/32ef37e4fc38400f9fe14b1affd335dad9cdf50d/diffsynth/pipelines/wan_video.py)

Use a new `--out` directory for retries. The probe measures GPU capacity, peak CUDA reserved memory and elapsed time. Use the measured headroom and step timing to choose the first training run's clip size and checkpoint interval. If the memory check fails, the next candidate in the design is pose-guided Wan2.1 VACE.

## Train the first adapter (done)

After a successful probe, sync this code to the cluster and use the same staged models and dataset. Run from the server checkout root.

```bash
probe_python=.temp/diffsynth-venv/bin/python
"$probe_python" -m pipeline.slurm.submit --train --out outputs/plan3/train-v1 --dry-run
"$probe_python" -m pipeline.slurm.submit --train --out outputs/plan3/train-v1
```

The first run starts a fresh rank-8 LoRA. It uses every clip in `train.csv` for 10 epochs at the probe's 384×384 resolution, 9 frames and learning rate of `1e-4`. With the current 12 clips, it runs 120 optimizer steps and saves every 24 steps. The run still requests one L40S and keeps CPU model offload and gradient checkpointing.

Use the printed job ID to find `outputs/plan3/slurm-logs/trace-animate-train-<job-id>.log`. On success, retrieve `outputs/plan3/train-v1/`, which contains `tensorboard_log/loss.csv`, `training-result.json` and the LoRA checkpoints through `step-120.safetensors`. Use the three clips in `holdout.csv` and the rig shots for the review below.

## Prepare the inputs locally

Run from the repository root with the project's local Python environment. Regenerate the expression crops with `python -m pipeline.prep.faces` if `data/faces/` is missing. Each export takes a new output directory.

```text
python -m pipeline.prep.wan_dataset --out outputs/plan3/dataset
python -m pipeline.pose.shot --pose wave --expression neutral --size 384 --frames 33 --out outputs/plan3/rig/wave
python -m pipeline.pose.shot --pose jump --expression shocked --size 384 --frames 33 --out outputs/plan3/rig/jump
python -m pipeline.pose.shot --shot-script train/gate_side_view.py --expression neutral --size 384 --frames 33 --out outputs/plan3/rig/side-view
```

`bundle.json` identifies each clip's sequence, matched frame IDs, reference ID and files. `train.csv` includes only reviewed, unique cat-ear drawings. Clips preserve the source drawing holds at 16 fps. The exporter breaks the clip at a cut, a missing face crop or an excluded drawing. `probe.csv` selects two of the training clips. `holdout.csv` contains clips from the full-body sequence `43969809945/s001` and the close-up sequence `40931624627/s057`. The rig shots use the full-body reference `40931624627/0017`.
