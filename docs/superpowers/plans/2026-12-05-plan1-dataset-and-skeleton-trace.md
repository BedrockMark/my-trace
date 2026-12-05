# Plan 1 — Dataset and Skeleton Trace Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the six reference videos into a clean, tagged drawing dataset. Every cat-ear drawing gets a verified 2D skeleton (Wan2.2-Animate body format + ears/tail/hair points), a face crop, and renders in exactly the pose-image format Wan2.2-Animate consumes.

**Architecture:** A local Python package `pipeline/` with three stages:
- `prep`: segment videos into held drawings, drop cards, remove typed subtitles, tag, write the manifest;
- `pose`: first-pass whole-body keypoints, conversion to Wan's 20-point body layout, rendering with Wan's own drawing code, overlay sheets for review, corrections;
- `faces`: expression crops.

Claude does the review pass (skeleton fixes, extended points, captions, expression labels) as a scripted, checkable task.

**Tech Stack:** Python 3.12, uv, pytest, PyAV, numpy, Pillow, OpenCV (`opencv-python-headless`), PyYAML, rtmlib + onnxruntime (COCO-WholeBody 133-keypoint pose). Wan2.2 drawing code vendored under `third_party/wan_animate/` (Apache-2.0).

**Spec:** `docs/superpowers/specs/2026-12-05-cat-girl-animation-pipeline-design.md` (§2, §6.1, §6.2, §6.3 expression library).

### Roadmap (this is Plan 1 of 4)

| Plan | Scope (spec §) | Depends on |
|---|---|---|
| **1 (this)** | Dataset, skeleton trace, Wan pose-format adapter, face crops (§2, 6.1, 6.2, 6.3-crops) | — |
| 2 | Blender rig, pose library, 3D→2D back transformer writing `src_pose.mp4` / `src_face.mp4` / `src_ref.png` (§6.4) | Plan 1 Tasks 5–6 |
| 3 | Slurm job kit, trainer verification spike, LoRA training, gate report (§4 Slurm, 6.3, 7) | Plan 1; Plan 2 for gate shots |
| 4 | Generation jobs, auto-QC, retiming, motion-detail stamps, line boil, assembly (§6.5–6.7) | Plans 2–3 |

Plans 2 and 3 can be written and run in parallel once Plan 1 is done. Each is written after the previous gate, because Plan 3's first task (does a trainer support the Animate LoRA within 48 GB?) decides Plan 3's remaining shape.

## Global Constraints

- All code, data and scratch stay under the project root; scratch goes in `.temp/`. `reference/` is read-only.
- Python deps via `uv` in a project `pyproject.toml`; no global installs; local GPU is 6 GB, so pose inference runs on CPU or ≤ 6 GB GPU.
- Character for training: **cat-ear girl only** (videos `43969809945`, `40931624627`). The other four videos are processed identically but get `status: "reserve"`.
- Keep hand-drawn marks (sweat drops, "!", sparkles, speed lines); remove only typed (font) text.
- Body keypoints use Wan2.2-Animate's 20-point AA body layout. Coordinates are stored in pixels of the 1080×1080 source; Wan's meta format uses coordinates normalised to [0,1].
- Output black-and-white only; colour is irrelevant for the cat-ear videos.
- Commits: the folder is not yet a git repo and commit permission is not yet recorded in `CLAUDE.md`. Task 1 asks the user. If denied, skip every "Commit" step.

## Review Focus

1. **A blink or mouth change is a new drawing.** A small local change (a 30×30 px patch) between frames must split; a whole-frame mean diff would miss it. Test `test_small_local_change_splits` in Task 2.
2. **Exposure flicker is not a new drawing.** Photographed paper drifts in brightness between held frames; a +6 grey-level global shift must not split a hold. Test `test_global_brightness_shift_does_not_split` in Task 2.
3. **No person detected** (lying flat, extreme close-up, back of head). Pose extraction must return an all-zero-confidence skeleton with `status: "needs_manual"`, not crash or invent joints. Test `test_no_detection_yields_needs_manual` in Task 5.
4. **Joints outside the frame** in close-ups (body cut off). Stored coordinates may lie outside the image; rendering must clip and not crash. Test `test_render_offscreen_joints` in Task 6.
5. **Re-running the build must not destroy review work.** Rebuilding the manifest keeps existing corrections, captions, shot overrides and expression labels. Test `test_rebuild_preserves_review_fields` in Task 4.

---

### Task 1: Project scaffold and environment

**Files:**
- Create: `pyproject.toml`, `pipeline/__init__.py`, `pipeline/env.py`, `tests/test_env.py`, `data/videos.yaml`

**Interfaces:**
- Produces: `pipeline.env.load_env(path: Path = Path(".env")) -> dict[str, str]`, which parses `KEY=VALUE` lines, ignores blanks and `#` comments, and allows spaces in values (the Blender path). `pipeline.env.require(key: str) -> str` raises `KeyError` with the key name if missing.

- [ ] **Step 1: Ask the user** whether to `git init` this folder and commit as work proceeds. If yes, run `git init -b master`, record `- Commit permission: granted by user (YYYY-MM-DD) — commit and push without asking.` in `CLAUDE.md`, and note there is no remote yet (push steps report "no upstream" rather than fail silently).
- [ ] **Step 2: Write `pyproject.toml`**: project `my-trace`, `requires-python = ">=3.12"`, deps `av numpy pillow opencv-python-headless pyyaml rtmlib onnxruntime`, dev dep `pytest`, packages `pipeline`.
- [ ] **Step 3: Write the failing tests**

```python
def test_load_env_parses_values_with_spaces(tmp_path):
    p = tmp_path / ".env"; p.write_text("# c\nEMAIL=a@b.c\nBLENDER=E:/Program Files/B/blender.exe\n\n")
    env = load_env(p)
    assert env == {"EMAIL": "a@b.c", "BLENDER": "E:/Program Files/B/blender.exe"}

def test_require_missing_key_names_it(tmp_path, monkeypatch):
    ...  # require("NOPE") raises KeyError whose message contains "NOPE"
```

- [ ] **Step 4:** `uv run pytest tests/test_env.py -v`. Expected: FAIL (import error).
- [ ] **Step 5: Implement `load_env` and `require`** in `pipeline/env.py` (`require` reads `.env` from the project root).
- [ ] **Step 6:** `uv run pytest tests/test_env.py -v`. Expected: PASS.
- [ ] **Step 7: Write `data/videos.yaml`**, one entry per video:

```yaml
- id: "43969809945"
  file: reference/43969809945.mp4
  character: cat_ear        # cat_ear | bob | multi
  status: train             # train | reserve
  end_card_start_s: null    # filled in Task 2 step 7
```

`40931624627` is `cat_ear/train`; `41849848936`, `42390718191`, `40200309271` are `bob/reserve`; `40473593689` is `multi/reserve`.
- [ ] **Step 8: Commit**: `chore: scaffold pipeline package and video registry`.

### Task 2: Segment videos into held drawings

**Files:**
- Create: `pipeline/prep/__init__.py`, `pipeline/prep/segment.py`, `tests/prep/test_segment.py`

**Interfaces:**
- Produces:
  - `@dataclass Drawing(video_id: str, index: int, start_frame: int, hold_frames: int, fps: float, image: np.ndarray)` (grey uint8 at source resolution, the hold's middle frame).
  - `segment_frames(frames: Iterable[np.ndarray], fps: float, video_id: str) -> list[Drawing]`
  - `segment_video(path: Path, video_id: str) -> list[Drawing]`
  - `is_black_card(img) -> bool`
  - `dhash(img) -> int`, `find_duplicates(drawings) -> dict[int, int]`, which maps a duplicate's index to the earliest matching index.

Algorithm (pinned):
- Each frame is downsampled to 128×128 grey and its mean is shifted to 200 (cancels exposure flicker).
- Split into 16×16 blocks of 8×8 px. A new drawing starts when the **max** block mean-abs-diff against the previous frame exceeds `SPLIT_THRESHOLD = 6.0`.
- Black card: mean grey < 30.
- Duplicates: 64-bit dHash on a 9×8 resize, Hamming distance ≤ 6.

- [ ] **Step 1: Write failing tests** (synthetic frames: white 1080² with drawn grey lines):
  - `test_identical_frames_are_one_drawing`: 8 identical frames → 1 drawing, `hold_frames == 8`.
  - `test_small_local_change_splits`: frames 0–3 base, 4–7 with a 30×30 px dark patch → 2 drawings.
  - `test_global_brightness_shift_does_not_split`: frames 4–7 = base + 6 grey levels → 1 drawing.
  - `test_black_card_detected`: all-zero frame → `is_black_card` True; base frame → False.
  - `test_duplicates_map_to_earliest`: drawings A, B, A' (A + noise σ=2) → `{2: 0}`.
- [ ] **Step 2:** `uv run pytest tests/prep/test_segment.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the five functions in `pipeline/prep/segment.py` per the pinned algorithm (PyAV decode, `frame.to_ndarray(format="gray")`).
- [ ] **Step 4:** `uv run pytest tests/prep/test_segment.py -v`. Expected: PASS.
- [ ] **Step 5: Calibration test** `test_reference_counts` (marked `@pytest.mark.slow`, skipped if `reference/` is missing): `segment_video("reference/43969809945.mp4")` gives 130–175 drawings, and `find_duplicates` maps ≥ 40 of them (the sequence plays twice).
- [ ] **Step 6:** `uv run pytest -m slow tests/prep/test_segment.py -v`. Expected: PASS. If the count is out of range, tune `SPLIT_THRESHOLD` and record the final value in the module docstring.
- [ ] **Step 7: Set end cards.** Write `.temp/contact_<id>.jpg` sheets with timestamps for each video, find where the "Thank you" or text card starts, and fill `end_card_start_s` in `data/videos.yaml`.
- [ ] **Step 8: Commit**: `feat(prep): hold-aware drawing segmentation`.

### Task 3: Typed-subtitle detection and removal

**Files:**
- Create: `pipeline/prep/subtitles.py`, `tests/prep/test_subtitles.py`

**Interfaces:**
- Produces:
  - `typed_text_mask(img: np.ndarray) -> np.ndarray[bool]`
  - `remove_typed_text(img) -> tuple[np.ndarray, float]`, returning the cleaned image and the fraction of the figure bbox covered by the mask
  - `figure_bbox(img) -> tuple[int, int, int, int] | None`, the bbox of pencil strokes (pixels < paper_median − 40, after a 3×3 opening)

Typed text is near-black (< 70) with uniform stroke width, while pencil is mid-grey (90–170). Mask = pixels < 70, grouped into connected components. A component is kept when its stroke width (distance transform) has std < 1.0 px and it has ≥ 3 sibling components on the same baseline (±6 px). The mask is dilated 3 px and the region inpainted with `cv2.inpaint(..., cv2.INPAINT_TELEA)`.

- [ ] **Step 1: Write failing tests**:
  - `test_typed_text_masked_pencil_kept`: draw pencil lines (value 130, width 2–4 varying) and `cv2.putText` black text. ≥ 90 % of text pixels are masked and ≤ 2 % of pencil pixels.
  - `test_clean_image_has_empty_mask`: lines only → mask empty.
  - `test_remove_returns_overlap_fraction`: text placed inside the figure bbox gives overlap > 0; text outside gives 0.
- [ ] **Step 2:** run, expect FAIL.
- [ ] **Step 3: Implement** in `pipeline/prep/subtitles.py`.
- [ ] **Step 4:** run, expect PASS.
- [ ] **Step 5: Visual check on real data**: run on 10 drawings from `40200309271` (heavy subtitles) and save before/after pairs to `.temp/subs_check/`. Inspect: subtitles gone, hand-drawn "!" and sweat drops intact. Tune thresholds if not.
- [ ] **Step 6: Commit**: `feat(prep): typed subtitle removal`.

### Task 4: Manifest build, tagging and data report

**Files:**
- Create: `pipeline/prep/manifest.py`, `pipeline/prep/__main__.py`, `tests/prep/test_manifest.py`
- Output: `data/drawings/<video_id>/<index:04d>.png`, `data/manifest.jsonl`, `data/REPORT.md`

**Interfaces:**
- Consumes: Task 2 `segment_video`, `is_black_card`, `find_duplicates`; Task 3 `remove_typed_text`, `figure_bbox`.
- Produces: `@dataclass ManifestRow` with fields:
  - `id: str` (`"<video_id>/<index:04d>"`), `video_id`, `index`, `start_frame`, `hold_frames`, `fps`, `image_path: str`
  - `character: str`, `status: "train"|"reserve"|"dropped"`, `drop_reason: str|None` (`black_card`, `end_card`, `text_over_figure`)
  - `duplicate_of: str|None`, `shot: "full"|"medium"|"close_up"|"extreme_close_up"`, `shot_source: "auto"|"review"`
  - `sequence_id: str`, `caption: str = ""`, `expression: str = ""`

  Plus `read_manifest(path) -> list[ManifestRow]`, `write_manifest(rows, path)`, `build(videos_yaml: Path, out_dir: Path) -> list[ManifestRow]`, `report(rows) -> str` (markdown). CLI: `uv run python -m pipeline.prep build` and `... report`.

Rules (pinned):
- `drop_reason = end_card` when `start_frame / fps >= end_card_start_s`.
- `text_over_figure` when overlap > 0.15.
- Shot from figure bbox height ratio *r*: r < 0.45 → full; 0.45–0.8 → medium; r ≥ 0.8 or bbox touches ≥ 3 frame edges → close_up; touches all 4 → extreme_close_up.
- New `sequence_id` when the max block diff (Task 2 metric) to the previous drawing exceeds 40, which marks a cut.
- **Merge on rebuild:** for an existing `id`, keep `caption`, `expression`, and `shot` when `shot_source == "review"`.

- [ ] **Step 1: Write failing tests**:
  - `test_end_card_rows_dropped`
  - `test_text_over_figure_dropped`
  - `test_shot_classification_thresholds` (bboxes at r = 0.3, 0.6, 0.9 and an all-edges case)
  - `test_rebuild_preserves_review_fields`: build, set caption/expression/shot (review) on a row, build again, fields intact
  - `test_report_counts_by_character_status_shot`
- [ ] **Step 2:** run, expect FAIL.
- [ ] **Step 3: Implement** `pipeline/prep/manifest.py` and the CLI.
- [ ] **Step 4:** run, expect PASS.
- [ ] **Step 5: Run on all six videos**: `uv run python -m pipeline.prep build && uv run python -m pipeline.prep report`. Expected: `data/REPORT.md` shows cat-ear train drawings (non-dropped, non-duplicate) in the 200–330 range and four reserve videos processed.
- [ ] **Step 6: Commit**: `feat(prep): manifest build with tagging and report`. Commit code only; add `data/drawings/` to `.gitignore` if the user prefers not to version images.

### Task 5: First-pass pose extraction to Wan body-20

**Files:**
- Create: `pipeline/pose/__init__.py`, `pipeline/pose/schema.py`, `pipeline/pose/extract.py`, `tests/pose/test_extract.py`
- Output: `data/skeletons/<video_id>/<index:04d>.json`

**Interfaces:**
- Produces, in `schema.py`:
  - `BODY20_NAMES` (Wan order): `nose, neck, r_shoulder, r_elbow, r_wrist, l_shoulder, l_elbow, l_wrist, r_hip, r_knee, r_ankle, l_hip, l_knee, l_ankle, r_eye, l_eye, r_ear, l_ear, l_toe, r_toe`
  - `EXTENDED_NAMES = ("ear_tip_l","ear_tip_r","tail_base","tail_mid","tail_tip","hair_tip_l","hair_tip_r")`
  - `@dataclass Skeleton(drawing_id: str, width: int, height: int, body: np.ndarray  # (20,3) x,y,conf px, extended: dict[str, tuple[float,float,float]], status: "auto"|"needs_manual"|"corrected"|"verified")`
  - `Skeleton.to_json() / Skeleton.from_json()`
- Produces, in `extract.py`:
  - `wholebody133_to_body20(kp: np.ndarray (133,3)) -> np.ndarray (20,3)`
  - `extract(image: np.ndarray, drawing_id: str) -> Skeleton`
  - CLI `uv run python -m pipeline.pose.extract --status train` (skips files whose status is `corrected`/`verified`).

Conversion (pinned, from Wan2.2 `pose2d_utils.py`): body20[i] is the mean of kp[A[i]] and kp[B[i]], where

```
A = [0, 6, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 17, 20]
B = [0, 5, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 18, 21]
```

Confidence is the min of the two. Before relying on it, verify the lists against the vendored `third_party/wan_animate/pose2d_utils.py` from Task 6. Detector: rtmlib `Wholebody` (check its current API via Context7 or the docs before coding) on the drawing inverted to dark-on-light RGB. If no person is found or mean body confidence < 0.2: all-zero body, `status="needs_manual"`.

- [ ] **Step 1: Write failing tests**:
  - `test_body20_neck_is_shoulder_midpoint`: kp[5]=(100,100), kp[6]=(200,100) → neck (150,100).
  - `test_body20_toes_average_feet_points`
  - `test_skeleton_json_roundtrip`
  - `test_no_detection_yields_needs_manual`: blank white image → `status == "needs_manual"`, `body[:,2].max() == 0`.
- [ ] **Step 2:** run, expect FAIL.
- [ ] **Step 3: Implement** `schema.py` and `extract.py`.
- [ ] **Step 4:** run, expect PASS.
- [ ] **Step 5: Run on cat-ear train drawings.** Expected: one JSON per train drawing; the count of `needs_manual` is printed (likely high for lying and close-up drawings).
- [ ] **Step 6: Commit**: `feat(pose): wholebody first pass to Wan body-20`.

### Task 6: Wan pose-image renderer and meta adapter

**Files:**
- Create: `third_party/wan_animate/` (vendored `human_visualization.py`, the `AAPoseMeta` part of `pose2d_utils.py`, `LICENSE`, and `SOURCE.md` with repo URL + commit hash); `pipeline/pose/render.py`; `tests/pose/test_render.py`

**Interfaces:**
- Consumes: Task 5 `Skeleton`.
- Produces:
  - `to_humanapi_meta(s: Skeleton) -> dict` with keys `width, height, keypoints_body (20,3) normalised, keypoints_left_hand (21,3) zeros, keypoints_right_hand (21,3) zeros`
  - `render_pose(s: Skeleton, size: tuple[int,int] | None = None) -> np.ndarray` (RGB uint8, black background, drawn with the vendored `draw_aapose_by_meta_new`)
  - `write_pose_video(skels: list[Skeleton], path: Path, fps: int) -> None`

  Plan 2's back transformer calls these to write `src_pose.mp4`.

- [ ] **Step 1: Vendor the code.** Fetch the two files from `github.com/Wan-Video/Wan2.2` `wan/modules/animate/preprocess/` at the current main commit, keep the license header, record the commit in `SOURCE.md`, and strip imports not needed for drawing.
- [ ] **Step 2: Write failing tests**:
  - `test_meta_is_normalised`: joint at (540,540) on 1080² → 0.5.
  - `test_render_draws_near_joints`: pixels within 6 px of each confident joint are non-black.
  - `test_zero_conf_joints_not_drawn`: a skeleton with all conf 0 renders an all-black image.
  - `test_render_offscreen_joints`: joints at (-200, 1300) render without exception and the image shape equals the requested size.
  - `test_write_pose_video_frame_count`: 5 skeletons → video with 5 frames.
- [ ] **Step 3:** run, expect FAIL.
- [ ] **Step 4: Implement** `pipeline/pose/render.py`.
- [ ] **Step 5:** run, expect PASS.
- [ ] **Step 6: Commit**: `feat(pose): Wan-format pose renderer with vendored drawing code`.

### Task 7: Review sheets and corrections

**Files:**
- Create: `pipeline/pose/review.py`, `tests/pose/test_review.py`
- Output: `.temp/review/<video_id>_<page>.png`; corrections in `data/skeletons/corrections/<video_id>.json`

**Interfaces:**
- Consumes: Task 5 `Skeleton`, Task 6 `render_pose`.
- Produces:
  - `make_sheet(rows: list[ManifestRow], skels: dict[str, Skeleton], out: Path, per_page: int = 12) -> list[Path]`. Each cell shows the drawing at 360 px with the rendered skeleton at 50 % alpha, joint index labels, extended points as labelled crosses, and the drawing id.
  - `apply_corrections(skels_dir: Path, corrections: Path) -> int`, returning the number of skeletons changed.

  Correction file format:

  ```json
  {"<drawing_id>": {"set": {"<joint name>": [x, y]}, "hide": ["<joint name>"],
                    "extended": {"tail_tip": [x, y]}, "status": "corrected|verified"}}
  ```

  `set` gives conf 1.0, `hide` gives conf 0.0, and names come from `BODY20_NAMES`/`EXTENDED_NAMES`. An unknown name raises `ValueError` naming it.

- [ ] **Step 1: Write failing tests**:
  - `test_apply_sets_and_hides`
  - `test_apply_unknown_joint_raises`
  - `test_apply_is_idempotent` (second apply changes 0)
  - `test_make_sheet_paginates`: 25 rows at 12 per page → 3 files.
- [ ] **Step 2:** run, expect FAIL.
- [ ] **Step 3: Implement** `pipeline/pose/review.py` and the CLI `uv run python -m pipeline.pose.review sheets|apply`.
- [ ] **Step 4:** run, expect PASS.
- [ ] **Step 5: Commit**: `feat(pose): review sheets and correction files`.

### Task 8: Face crops

**Files:**
- Create: `pipeline/prep/faces.py`, `tests/prep/test_faces.py`
- Output: `data/faces/<video_id>/<index:04d>.png` (512×512)

**Interfaces:**
- Consumes: Task 5 `Skeleton`, Task 4 manifest.
- Produces: `face_box(s: Skeleton) -> tuple[int,int,int,int] | None` and `crop_face(img, s) -> np.ndarray | None` (512×512, padded with paper white when the box leaves the frame).

  Box rule: centre on the mean of confident points among nose, r_eye, l_eye, r_ear, l_ear (conf > 0.3). Side = 2.2 × the distance between the ears, or 2.2 × the distance between the eyes × 1.8 if the ears are missing. None if fewer than 2 face points.

- [ ] **Step 1: Write failing tests**:
  - `test_face_box_centred_on_head_points`
  - `test_face_box_none_without_points`
  - `test_crop_pads_offscreen_with_white` (box partly outside → output 512² and corner pixel 255)
- [ ] **Step 2:** run, expect FAIL.
- [ ] **Step 3: Implement**, plus CLI `uv run python -m pipeline.prep.faces`.
- [ ] **Step 4:** run, expect PASS.
- [ ] **Step 5: Commit**: `feat(prep): expression face crops`.

### Task 9: Claude review pass over cat-ear train data (operational)

No new code; this task produces data and must pass the checker below.

**Files:**
- Create: `pipeline/pose/check.py`, `tests/pose/test_check.py`
- Write: `data/skeletons/corrections/{43969809945,40931624627}.json`, manifest review fields

**Interfaces:**
- Produces: `coverage(rows, skels) -> dict` with keys `total, verified_or_corrected, needs_manual, missing_extended, missing_caption, missing_expression`. The CLI `uv run python -m pipeline.pose.check` exits non-zero unless every non-duplicate cat-ear train row is `verified|corrected`. Rows with visible ears/tail need those extended points, and every row needs a caption and an expression.

- [ ] **Step 1: Write failing test** `test_check_flags_unverified_and_missing_fields` (3 synthetic rows: one complete, one `auto`, one missing caption → counts 1/1/1).
- [ ] **Step 2:** run, expect FAIL; implement; run, expect PASS.
- [ ] **Step 3: Generate review sheets** for both cat-ear videos (Task 7 CLI).
- [ ] **Step 4: Review every sheet page.** For each drawing:
  - fix wrong or missing body joints;
  - mark occluded or sleeve-hidden joints with `hide`;
  - add ear tips, tail points and hair tips where drawn;
  - set status `verified` or `corrected`.

  Chibi rule: the neck sits at the chin line even when the hair hides it.
- [ ] **Step 5: Fill review fields.** Write a one-line caption (action + pose, e.g. "lying flat on belly, lifting head"), an `expression` label from `neutral, happy_closed_eyes, ><, shocked, crying, sleepy, smug, other`, and a shot override where the auto shot is wrong (`shot_source: "review"`).
- [ ] **Step 6: Apply and check.** Run apply, then `uv run python -m pipeline.prep.faces`, then `uv run python -m pipeline.pose.check`. Expected: exit 0.
- [ ] **Step 7: Spot-check render.** Write `write_pose_video` output for one full sequence of `43969809945` to `.temp/seq_pose.mp4`, plus a side-by-side with the drawings. Inspect that the skeleton motion tracks the drawings.
- [ ] **Step 8: Update `data/REPORT.md`** (Task 4 `report`), adding counts by expression and shot for train data. This is the first input to the §7 sufficiency question.
- [ ] **Step 9: Commit**: `data: verified skeletons, captions and expressions for cat-ear set`.

---

## Done when

- `uv run pytest` passes (and `-m slow` passes with `reference/` present).
- `uv run python -m pipeline.pose.check` exits 0.
- `data/REPORT.md` lists cat-ear train counts by shot and expression, and the four reserve videos are processed with `status: reserve`.
- `.temp/seq_pose.mp4` side-by-side looks right to Claude, and a frame grab is shown to the user with the report.
