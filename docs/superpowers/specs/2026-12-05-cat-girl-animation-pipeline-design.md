# Cat-ear girl animation pipeline — design

Date: 2026-12-05
Status: approved by user 2026-12-05

## 1. Intent

The user wants to keep making short frame-by-frame pencil animations of one character (the **cat-ear girl**) in the style of their reference videos, on any topic, without drawing frames themselves. Claude turns a topic into a finished video. Poses must be correct and explicit, not left for a model to guess. That's why every frame is driven by a skeleton taken from a 3D rig that Claude poses. Hand-drawn details (hair, ears, tail, motion marks) are added on top of that pose.

Success: given a one-paragraph topic, the pipeline produces a 1080×1080 video in which the girl is recognisably the same character, poses match what was asked, and the result reads as hand-drawn frame-by-frame pencil animation, not a warped puppet or a smooth tweened render.

## 2. Reference material (as found)

All in `reference/`. One artist, photographed pencil drawings on white paper, 1080×1080, ~30 fps, each drawing held ~2–4 frames (≈7.5–12 drawings/s). Most end with a "Thank you for watching" card and a black "关注我！0v0" card. Many frames have typed Chinese subtitles overlaid.

| File | Character | Length | Distinct drawings (approx.) | Role |
|---|---|---|---|---|
| 43969809945.mp4 | cat-ear girl (long hair, cat ears, tail) | 20.3 s | 152 (sequence plays twice) | **primary training** |
| 40931624627.mp4 | cat-ear girl, plus a fish prop | 20.3 s | 176 | **primary training** |
| 41849848936.mp4 | bob-hair girl (ear-like tufts, side braid, T-shirt) | 34.6 s | 211 | reserve |
| 42390718191.mp4 | bob-hair girl (hoodie, cross necklace) | 19.7 s | 138 | reserve |
| 40200309271.mp4 | bob-hair girl, self-intro, heavy subtitles | 63.6 s | 355 | reserve |
| 40473593689.mp4 | three girls with pink/blue/yellow accents | 21.3 s | 241 | reserve (style only) |

`reference/video.m4s` and the 360p files are the same clip as 43969809945.mp4 and are superseded by it. The `.m4a` files are audio and are not used.

**Decision (user):** train the character on the cat-ear girl only (~330 drawings before cleanup). Keep the other four videos catalogued in the same dataset format, marked `reserve`, so they can be pulled in later for extra motion samples or style reference if cat-ear data proves insufficient.

**Rights note:** the videos belong to Bilibili uploader -nasuyi-. Unless the user is that artist or has permission, outputs are for personal/research use.

## 3. Goals, non-goals, anti-goals

Goals
- A reusable model (base video model + trained adapter) that renders the cat-ear girl in this pencil style from a skeleton sequence.
- A reusable 3D rig of the girl that Claude poses by script. Its camera projection produces the per-frame 2D skeletons (the "3D → 2D back transformer").
- A motion-detail step that adds the style's secondary marks (speed lines, sweat drops, "!" / "?" / sparkle marks, impact lines) driven by the rig's motion.
- Fully automatic from the user's side: topic in, video out.
- An explicit check after the first training run that tells us whether cat-ear data alone is enough.

Non-goals (v1)
- Colour, audio, subtitles or other typed text overlays, end cards.
- Other characters or props beyond simple ones (a fish, a cup).
- Real-time or interactive generation; a GUI for the user.
- Running training or generation on the local 6 GB laptop GPU.

Anti-goals (failure even if it "works")
- Puppet look: one drawing stretched along a skeleton (this is why AnimatedDrawings was rejected).
- Smooth 30-fps tweened look with no held drawings and no line wobble.
- Character drift: missing ears or tail, changing hair length, a different face between shots.
- Needing the user to draw, annotate or hand-fix frames.

## 4. Constraints

- Training/inference GPU: NVIDIA L40S (48 GB) on a **Slurm cluster**. The user pushes/syncs this repo to the server; the cluster already knows the user's account, so job scripts never set `--account`. Local machine (Windows 11, RTX 3060 6 GB) handles data prep, rig work and post-processing only.
- **Slurm job rules (user):**
  - Each job requests at most **~3 h** wall time (`--time=03:00:00` or less) so it backfills easily. Long work (training, many takes) is split into chained or array jobs that resume from checkpoints.
  - Every job mails on end and failure: `--mail-type=END,FAIL --mail-user=$EMAIL`, with `EMAIL` read from `.env` (template in `.env.example`; `.env` is never committed).
  - Scripts live under `train/` and `pipeline/slurm/`. Each takes its inputs and outputs as paths inside the synced repo, so the user's only step is sync + `sbatch`. Results come back via the same sync.
- **Budget:** at most **~15 GPU-hours per finished video**, all generation, takes and re-generation included. Training runs are budgeted separately, still in ≤3 h jobs.
- **Review checkpoints (user):** the user approves (1) the §7 sample-sufficiency gate after the first training run and (2) each finished video, from a contact sheet + mp4, before it counts as delivered. Everything between checkpoints is automatic.
- **Typical video:** ~20 s, 4–8 shots, like the references (Claude's call; longer videos scale the budget proportionally only with user approval).
- **Blender:** 5.3.0 installed at `E:\Program Files\Blender Foundation\Blender 5.3\blender.exe`, run headless (`--background --python`). Path recorded in project `CLAUDE.md` and `.env` (`BLENDER=`).
- Output: 1080×1080, 30 fps mp4, black-pencil on paper.
- Base model must have open weights usable for fine-tuning.
- Project files live under the project root; scratch work goes in `.temp/`.

## 5. Approaches considered

1. **AnimatedDrawings (rejected).** Warps a single drawing along a skeleton. It can't redraw for new expressions, turns, lying↔sitting or close-ups, and has no line wobble, so the result is the puppet look in the anti-goals.
2. **Pure 3D render with line art (rejected as the main path).** Blender rig + Line Art + pencil post-filter. Perfect pose and identity control, but the lines read as CG outlines, and the faces and expressions in the references are hand-drawn symbols that 3D renders poorly. The rig is kept, but only as the source of skeletons and camera.
3. **Per-frame image generation (fallback).** Anime image model + pose ControlNet + character LoRA, one frame at a time. Tolerates jitter (the style already wobbles) but drifts more on details. Kept as fallback if the video route fails (§9).
4. **Skeleton-guided video generation (chosen).** Wan2.2-Animate-14B with a LoRA trained on cat-ear drawings, driven by skeletons from Claude's 3D rig. Coherent motion across frames; the skeleton fixes the pose; the LoRA supplies identity and pencil style.

## 6. Pipeline

```
topic ──► shot list ──► rig posing (Blender, scripted) ──► 2D skeleton + camera per frame
                                                     └──► motion events (velocities, impacts)
reference image + expression crops ─┐
skeleton sequence ──────────────────┼──► Wan2.2-Animate-14B + cat-ear LoRA ──► raw clip (several takes)
                                    │
raw takes ──► automatic QC / pick best ──► retime to held drawings ──► motion-detail overlay
          ──► line boil + paper texture ──► 1080×1080 30 fps mp4
```

### 6.1 Dataset preparation (local)

- Decode every video and split into **drawings**: consecutive near-identical frames collapse into one drawing with a hold length. Detect and drop black/title cards and camera-shake blur frames.
- Remove typed subtitles: detect typed-text regions and inpaint them (or drop the frame if text covers the character). Hand-drawn marks (sweat drops, "!", sparkles) must be **kept**, since they're part of the style.
- Tag each drawing: `video`, `index`, `hold_frames`, `character` (cat-ear / bob / other), `shot` (full / medium / close-up / extreme close-up), `status` (train / reserve / dropped), plus a short free-text caption.
- Group consecutive cat-ear drawings into **sequences** (continuous action within one shot) for video training.
- Output: `data/drawings/<video>/<index>.png` and a single `data/manifest.jsonl`. Reserve videos go through the same processing.

### 6.2 Pose tracing ("skeleton trace")

- For every cat-ear drawing, produce a 2D skeleton in the keypoint format Wan2.2-Animate's preprocessing produces (VitPose-based body keypoints). Use the model's own pose extractor as the first pass.
- Chibi proportions (~2–2.5 heads tall, big head, sleeves hiding hands) will confuse the extractor. Claude reviews every skeleton against its drawing and corrects it. Corrections are stored as JSON next to the drawing; a rendered overlay image is kept for checking.
- Also record **extended points** not in the body format: two ear tips, tail base / mid / tip, and one hair-tip point per side. These feed the motion-detail step and the rig fit, and may later be fed to the model (§9).
- These traced skeletons serve as both training conditions and ground truth for fitting the rig proportions.

### 6.3 Model and training (L40S)

- Base: **Wan2.2-Animate-14B** (open weights, Apache 2.0). Inputs: reference image, pose-video skeletons, face crops for expression.
- Train a **LoRA** on (reference image, skeleton sequence, target drawing sequence) triples from the cat-ear sequences. The reference image for each triple is a different cat-ear drawing from the same video, so the LoRA learns identity rather than copying.
- Choose one canonical **reference image** for generation: a clean full-body front cat-ear drawing from the dataset, subtitle-free.
- **Expression library:** crop the face from every cat-ear drawing, label the expression (neutral, ><, crying, shocked O, closed-eye smile, etc.), and use these crops as the face input at generation time. This is how expressions are chosen per shot.
- Hold out at least two sequences (one full-body, one close-up) as a test set.

### 6.4 3D rig and posing (Claude-operated)

- Blender model of the girl at chibi proportions fitted to the traced skeletons: body, oversized shirt/hoodie volume, long hair mass, cat ears and tail with their own bones. Geometry only needs to be good enough to judge silhouettes and occlusion; it's never shown in the output.
- Armature: humanoid body bones matching the 2D keypoint set, plus ear, tail (3+ bones) and hair bones.
- Claude writes poses and camera moves as Blender Python scripts per shot (keyframes plus interpolation), run headless.
- **3D → 2D back transformer:** for each output frame, project the body joints through the shot camera into 1080×1080 image space and render the skeleton image in the exact style the base model expects. Also export the extended points and per-joint screen velocities.
- A small **pose library** (lie flat, get up, sit, stand, wave, paws up, jump, startle, close-up face) is built first, so shots are composed from tested poses.

### 6.5 Motion-detail layer

- Cut out hand-drawn secondary marks from the references (speed lines, sweat drops, "!" "?", sparkles, impact bursts, steam puffs) into a stamp library, each with an anchor point.
- Rules driven by rig motion and the shot list place them: fast limb or body movement → speed lines along the motion; sudden stop or landing → impact lines; expression tags → sweat drop / "!" / sparkle near the head.
- Stamps get the same line wobble as the frame, so they don't look pasted on.
- The model may also produce such marks on its own; the overlay must not duplicate them (QC checks).

### 6.6 Post-processing and QC

- Generate several takes per shot. **Pick automatically** by:
  - pose agreement: run the pose extractor on the output and compare with the input skeleton;
  - identity: ears and tail present, compared against reference crops;
  - style: no colour, no blur, line density in range.
  Re-generate if no take passes.
- **Retime** to held drawings: sample the clip at the reference cadence (default each drawing held 4 frames at 30 fps, with 2-frame holds on fast action), giving the stepped look.
- **Line boil:** small per-drawing jitter of lines plus paper texture, soft vignette and slight exposure variation, matching photographed paper.
- Assemble shots into the final mp4.

### 6.7 Top-level flow for a new video

The user gives a topic. Claude writes a shot list (per shot: action, expression, camera, duration, props, marks), poses the rig and renders skeletons locally, then prepares the generation job bundle. The user syncs and runs `sbatch`; each shot (or group of shots) is its own ≤3 h job, and the email arrives on end/fail. After results sync back, Claude runs QC. Failed shots get a re-generation job, within the 15 GPU-hour budget. Claude then post-processes and presents the mp4 plus a contact sheet for the user's approval.

## 7. Sample-sufficiency gate (after first training run)

On the held-out sequences and on 3–5 new rig-driven shots covering poses absent from training (e.g. walking, waving with arm raised, side view), judge:
- identity: ears, tail, hair length and face consistent in ≥ 80 % of drawings;
- style: reads as pencil frame-by-frame (side-by-side contact sheet with references);
- pose: output matches input skeleton by eye on every drawing.

Claude prepares the gate report (contact sheets, side-by-side with references, per-criterion verdict); the **user makes the call**. If identity holds but new poses fail, add bob-hair videos as motion samples with the character caption kept distinct (step 1). If style fails, add all reserve videos for style (step 2). If identity fails, the problem is data volume; consider a separate image LoRA on single drawings plus generated augmentations, and revisit with the user.

## 8. Repository layout (proposed)

```
reference/            source videos (read-only)
data/                 drawings, manifest.jsonl, skeletons, expression crops, stamps
rig/                  .blend file, pose library, shot scripts
train/                training configs, scripts to run on the L40S
pipeline/             prep, pose, generate, QC, post-process code
outputs/<video>/      shot lists, takes, final mp4, contact sheets
docs/                 this spec and later plans
.temp/                scratch
```

## 9. Risks and open items for the builder

- **Trainer support for Wan2.2-Animate LoRA** is unconfirmed. First task: verify a trainer (e.g. DiffSynth-Studio, musubi-tuner) can train a LoRA on the Animate variant within 48 GB. Fallbacks, in order: (a) Wan2.x VACE with pose control + LoRA; (b) per-frame route from §5.3.
- **Pose-image format**: Wan-Animate's preprocessing renders and retargets skeletons itself. The back transformer must reproduce its pose-image format exactly, or call its renderer with our keypoints. Check against the repo before building §6.4.
- **Retargeting**: Animate's retarget step may rescale chibi proportions toward the reference body. Decide whether to skip it (our skeletons already match the girl) after a test.
- **Ears and tail are not in the skeleton**, so the model controls them. If they drift, try drawing extra coloured bones into the pose image during LoRA training.
- **Frame rate**: Wan models work at 16 fps with 4N+1-frame clips. Whether to train on unique drawings at 16 fps or on the held cadence is the builder's call after a small test.
- **Small data**: ~330 drawings, many near-duplicate due to the double-played sequence. §7 decides whether to expand.

## 10. Calls made by Claude (user may override)

- Train the style and character LoRA together on cat-ear data; reserve videos untouched until §7 says otherwise.
- Output black-and-white only, no typed text.
- Use an expression-crop library for faces instead of a 3D face rig.
- Use a stamp library + rules for motion marks rather than training them separately.
- Use Blender for the rig, posed by headless Python scripts.
