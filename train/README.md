# Plan 3 cluster run

The first job checks whether Wan2.2-Animate can train a LoRA on one L40S. DiffSynth-Studio's upstream Animate example documents a larger multi-GPU configuration. This probe uses 384×384 video, 9 frames at 16 fps, rank 8, BF16 weights, CPU model offload and gradient checkpointing. The separate training reference enters `input_image`; pose and face clips come from the target drawings. [Upstream Animate LoRA example](https://github.com/modelscope/DiffSynth-Studio/blob/32ef37e4fc38400f9fe14b1affd335dad9cdf50d/examples/wanvideo/model_training/lora/Wan2.2-Animate-14B.sh)

## Pending

### Done

- Cluster setup -> venv, pinned DiffSynth, staged models, dataset upload, `.env` email
- `train-v1` -> 120 steps / 15 min on one L40S; peak 15.6 / 47.7 GB; LoRA every 24 steps
- Loss (mean per 24 steps): 0.137 -> 0.074
- 4 steps logged 0.0 <- pinned DiffSynth weight = 0 at noisiest timestep (bf16 rounding, ~1%); harmless
- Compare job 2829692 (384², 20 sampling steps):
  - wave @ step 120 -> follows pose, pencil style ✓
  - close-up -> failed for both models <- pose at bottom edge of frame
- Renderer fix (commit `4203796`): close-up reframed; 9 -> 33 frames (forward/back ×2); 384² -> 512²; 20 -> 32 steps
- Rendering device fix (commit `b733bcd`): motion-encoder weights -> GPU

- Compare job 2839362 (512², 32 steps, 33 frames):
  - Base Wan -> ink/colour artifacts, junk backgrounds ✗
  - wave @ step 120 -> pencil ✓, clean background ✓, ears/hair/face ✓; tail ✗; hoodie -> dress + tie ✗
  - close-up @ step 120 -> pencil ✓; composition follows the kneeling reference, not the held-out framing ✗; frame 0 washed out
  - close-up pose -> small upper-body skeleton at the bottom -> weak conditioning (not a training-depth issue)
- Six-shot gate renderer -> `train/gate.py` (render / sheets / summary), `train/gate.sbatch`, `train/submit_render.sh`

- Gate-v1 job (18 renders, ~2.2 min each) -> sheets in `outputs/plan3/gate-v1/sheets/`:
  - pose ✗ -> wave arm ghosted, jump arms barely move, close-up framing ignored
  - identity ~ -> ears / hair / clip ✓; tail ✗ in front views; hoodie -> dress + tie ✗
  - style ~ -> pencil but faint, furry hair hatching; frame 0 washed out in every variant
  - step-72 ≈ step-120 -> more steps on the same 12 clips won't help
- Cause -> exporter used 56 of 186 usable drawings:
  - 45 of 89 sequences = 1 drawing; most others 2-6 drawings -> < 9 samples -> dropped
  - duplicate rows skipped -> replayed halves of sequences cut off
- Exporter fix -> duplicates replay their original; short runs ping-pong to 9 frames; single drawings -> static clips; end-aligned tail window
  - `outputs/plan3/dataset-v2` (512², 9 frames) -> 100 train clips (32 regular, 22 padded, 46 static), 168 drawings; holdout clips unchanged
  - 17 frames rejected -> close-up holdout too short; most clips would be padding
- Training -> 384² or 512² datasets; `--epochs` (default 5); checkpoint every epoch
- Renderer -> 4-frame held lead-in rendered and dropped (frame-0 washout); gate takes a checkpoint directory

### Next: train-v2 on dataset-v2

1. WinSCP -> upload `outputs/plan3/dataset-v2/` to the server checkout's `outputs/plan3/`
2. Server checkout root -> `git pull`
3. Dry run -> `.temp/diffsynth-venv/bin/python -m pipeline.slurm.submit --train --dataset outputs/plan3/dataset-v2 --out outputs/plan3/train-v2 --dry-run`
4. Submit -> same command without `--dry-run` -> 5 epochs × 100 clips = 500 steps, checkpoints `step-100` … `step-500`
   - estimate ~2-2.5 h at 512² (384² ran 7.5 s/step); timeout -> last epoch checkpoint still usable
5. Gate -> `bash train/submit_render.sh gate outputs/plan3/gate-v2 base,step-300,step-500 outputs/plan3/train-v2` (~0.7 GPU-h)
6. Download `outputs/plan3/train-v2/` (loss CSV, result JSON) + `outputs/plan3/gate-v2/` -> locally `uv run python -m train.gate sheets --run outputs/plan3/gate-v2`
   - also writes `compare/<shot>.mp4`: guide (held-out drawing or input pose) | base | mid (`--mid`, default middle checkpoint) | final
7. Compare gate-v2 with gate-v1 -> if pose still fails -> pose renderer next (face + hand keypoints, bigger rig motion), then spec §7 routes

### Gate-v2 result (train-v2, step-300 / step-500)

- Held-out full-body clips -> source drawings barely move (pose centroid 6-8 px, tail flick) -> near-static output is faithful
- Flicker -> per-frame change of LoRA renders (1.4-3.3) below the held-out drawings' own boil (1.8-7.6) -> learned pencil style
- `wave` -> rig input too small (elbow fixed, wrist ~85 px of 1080) -> input issue
- `jump` -> input lifts the body ~22 % and raises arms overhead; base and LoRA keep hands at the chin -> pose following fails
- Identity -> hair/face morph between frames; step-500 drops the tail in `wave` / `jump`

### Next: synthetic hands + wider wave

Wan's pose encoder only saw pose images with hands; ours had none. `--hands` draws a template
hand along the elbow -> wrist direction (`pipeline/pose/render.py`), identical for drawings and rig.

- Built locally -> `outputs/plan3/dataset-v3/` (dataset-v2 clips, 512², 9 frames, hands) + `outputs/plan3/rig-v2/` (hands, new wave: wrist sweeps ~150 px)
1. WinSCP -> upload `dataset-v3/` and `rig-v2/` to the server's `outputs/plan3/`; `git pull`
2. Cheap check (~0.5 GPU-h) -> `bash train/submit_render.sh gate outputs/plan3/gate-v3b base,step-500 outputs/plan3/train-v2 outputs/plan3/dataset-v3 outputs/plan3/rig-v2`
   - gate-v3a (job before `git pull`) rendered the old inputs -> byte-identical to gate-v2; discard it
   - first log lines print `Inputs: {...}` -> must name `dataset-v3` and `rig-v2`; each run records `inputs.json` and refuses a resume with other inputs
   - base is the clean signal (step-500 never saw hands) -> does base now follow `jump` arms and the wider `wave`?
3. Hands help -> train-v3: `python -m pipeline.slurm.submit --train --dataset outputs/plan3/dataset-v3 --out outputs/plan3/train-v3` (~1.2 GPU-h)
4. Gate-v3 -> `... gate outputs/plan3/gate-v3 base,step-300,step-500 outputs/plan3/train-v3 outputs/plan3/dataset-v3 outputs/plan3/rig-v2`
5. Locally -> `uv run python -m train.gate sheets --run outputs/plan3/gate-v3 --dataset outputs/plan3/dataset-v3 --rig outputs/plan3/rig-v2` -> review `compare/`
6. Hands don't help -> spec §7 routes

### Next: in-dataset replay (capacity check)

`train/replay.py` -> the longest unbroken training stretch: video `43969809945` frames 83-556 = shots s002-s019, 15.8 s, 253 frames at 16 fps.
- One generation per shot (whole shot, no 9-frame windows; longest = s009, 49 frames); stitched back in source order
- s010 replays held-out s001 -> kept for continuity, labelled and scored apart
- s009 -> 23 frames borrow the nearest face crop (12 drawings had none)
- Score -> line F (pencil-line pixels matched within ~2 px, 1.0 = same drawing) per shot and variant

1. Built locally -> `outputs/plan3/replay-v1/` (512², no hands = matches train-v2); WinSCP -> server `outputs/plan3/`; `git pull`
2. Submit (~1.2 GPU-h for 3 variants) -> `bash train/submit_render.sh replay outputs/plan3/replay-v1-run base,step-300,step-500 outputs/plan3/train-v2 outputs/plan3/replay-v1`
3. Download `replay-v1-run/` -> `uv run python -m train.replay sheets --replay outputs/plan3/replay-v1 --run outputs/plan3/replay-v1-run`
   - `replay.mp4` (source | pose | base | step-300 | step-500), `sheet.png` (middle frame per shot), `scores.csv`, `summary.md`
4. Read -> step-500 line F ≫ base on trained shots = memorized; ≈ base = adapter too weak -> proposals below

### Proposals for train-v3+

train-v2 facts: loss flat after ~step 50 (0.07 ± 0.05), peak 16 / 48 GB, 8.8 s/step, rank 8 on q/k/v/o only, 9-frame clips, 46 of 100 clips static.
- Longer clips -> 9 -> 17 or 25 frames; fill missing face crops (as in replay) -> s009 becomes one 49-frame run; fewer ping-pong / static clips
  - 9 frames = 2 latents -> motion and temporal identity barely trained; memory headroom covers it
- Capacity -> rank 8 -> 32, add `ffn.0,ffn.2` targets -> identity traits (tail, hoodie) live outside attention
- Static clips -> sample at ≤ 1/4 weight (or drop half) -> 46 % of steps teach "do not move"
- Hands -> train-v3 on dataset-v3 only if gate-v3b base follows hands better; else keep dataset-v2 poses
- LR / steps -> 1e-4 -> 2e-4 with cosine decay; judge by replay line F per checkpoint, not loss (flat, noise-dominated)
- Overfit probe first (cheap) -> train only on replay shots ~300 steps; if replay line F stays near base -> conditioning/pipeline limit, not data

### Gate shots

| Shot | Source | Target column |
| --- | --- | --- |
| `close-up` | held-out `40931624627/s057/0126-0000`, reframed | held-out drawing |
| `full-body-a` | held-out `43969809945/s001/0015-0000` | held-out drawing |
| `full-body-b` | held-out `43969809945/s001/0015-0008` | held-out drawing |
| `wave`, `jump`, `side-view` | rig shots in `outputs/plan3/rig/` | canonical reference `40931624627/0017` |

- Held-out clips -> 9 drawings forward/back ×2 -> 33 frames; sheet rows = drawings 0, 2, 4, 6, 8 + frame 24 (drift check)
- Rig shots -> 33 frames; sheet rows = frames 0, 6, 12, 18, 24, 32
- Identity per drawing -> pass if no observable trait = n; all u -> excluded; threshold 80 %
- Pose -> must hold on every judged drawing

## Compare base Wan and step 120

For the paired close-up and wave, run `bash train/submit_render.sh compare` from the cluster checkout root.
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
# hands variants (dataset-v3, rig-v2): add --hands; dataset-v3 uses --size 512
```

`bundle.json` identifies each clip's sequence, matched frame IDs, reference ID and files. `train.csv` includes only reviewed, unique cat-ear drawings. Clips preserve the source drawing holds at 16 fps. The exporter breaks the clip at a cut, a missing face crop or an excluded drawing. `probe.csv` selects two of the training clips. `holdout.csv` contains clips from the full-body sequence `43969809945/s001` and the close-up sequence `40931624627/s057`. The rig shots use the full-body reference `40931624627/0017`.
