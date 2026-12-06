# Wan training and sample-sufficiency gate implementation plan

**Goal** Establish whether Wan2.2-Animate LoRA training can run on one L40S and prepare the inputs for the first sample-sufficiency review.

**Architecture** Package reviewed drawings and synchronized pose and face clips locally. Run a short, instrumented DiffSynth-Studio job on Slurm. Use its measurements to select the production training configuration.

**Spec** [Cat-ear girl animation pipeline](../specs/2026-12-05-cat-girl-animation-pipeline-design.md), §§4, 6.3, 7 and 9.

## 1. Prepare training and test data

- [x] Add `pipeline.prep.wan_dataset` to export the cat-ear clips at 16 fps from the source holds. Start at 9 frames and 384² pixels to establish a low-memory baseline.
- [x] Hold out all of `43969809945/s001` (full-body) and `40931624627/s057` (close-up). Exclude them and their duplicate drawings from training clips and reference selection. Use reviewed, unique reference drawings from a different sequence in the same video.
- [x] Verify on the real dataset and with tests for media synchronization, missing face crops, discontinuities and holdout leakage.

## 2. Run the trainer compatibility check

- [x] Add a Slurm submission command under `pipeline/slurm/` and a single-L40S job under `train/` with a three-hour ceiling and `.env` email notifications.
- [x] Pin DiffSynth-Studio. Wire the reference image into Animate's `input_image`; its stock training script uses the first target frame. Start with rank 8, BF16 weights, CPU model offload and gradient checkpointing. At the pinned revision, FP8 wrappers inherit the CPU initialization device and the layer offload runner does not change their computation device.
- [x] On the cluster, complete two optimizer steps on distinct training clips. Record finite loss, peak CUDA reserved memory, elapsed time, and a loadable LoRA with nonzero, finite update weights. Confirm sufficient VRAM headroom and sustainable per-step timing before choosing the production configuration.
  - Met by the full `train-v1` run (no separate probe output was kept): all 120 losses finite, peak CUDA reserved 15.6 GB of 47.7 GB, about 6.8 s per step after a 91 s first step, 907 s total, and a nonzero, finite `step-120` LoRA.

## 3. Prepare the sample-sufficiency review

- [x] Export three new rig shots and document the two held-out sequences and corresponding poses for the gate.
- [x] After the cluster result, choose an Animate configuration for the first training run, or test Wan2.1 VACE with pose control if Animate cannot fit. Split training into jobs with checkpoint resume within the three-hour limit. A non-memory failure calls for diagnosing the job before choosing a fallback.
  - Animate fits, so VACE is not needed. `train-v1`: rank-8 LoRA, 384², 9 frames, 12 clips × 10 epochs = 120 steps, lr 1e-4, checkpoints every 24 steps. Mean loss per 24-step block fell from 0.137 to 0.074. Four steps logged exactly 0.0 because the pinned DiffSynth weight is zero at the noisiest timestep, which bf16 rounding hits about 1% of the time; this is upstream behavior. The run took 15 minutes, so checkpoint resume is deferred until a configuration approaches the three-hour limit.
- [ ] Generate held-out and rig-shot samples from the first adapter. Assemble side-by-side contact sheets and record identity, pencil style and pose verdicts for user approval.
  - Partial: `train/animate_compare.py` renders base Wan and `step-120` for the held-out close-up and the rig wave. Job 2829692 (384², 20 steps): the wave follows the pose with the trained pencil style; the close-up failed for both models because the pose sat at the frame edge. The revised close-up (reframed, 33 frames, 512², 32 steps) has not been rendered yet. The other two held-out clips, the jump and side-view shots, the contact sheets and the verdicts remain.
