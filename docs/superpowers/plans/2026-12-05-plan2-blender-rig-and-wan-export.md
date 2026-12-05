# Plan 2 — Blender rig and Wan conditioning export

**Goal.** Pose the cat-ear character headlessly and produce a Wan2.2-Animate input bundle for a shot.

**Spec.** [Cat-ear girl animation pipeline design](../specs/2026-12-05-cat-girl-animation-pipeline-design.md), §6.4, and [Plan 1](2026-12-05-plan1-dataset-and-skeleton-trace.md), Tasks 5–6.

## Constraints

- Use Blender 5.3 headlessly for rig and camera animation. Use the project Python environment for dataset and video I/O.
- Keep the original pencil identity and expression inputs in the Plan 1 dataset. Use the vendored Wan renderer for pose images and preserve the traced chibi proportions.
- Export camera projections in 1080×1080 pixel coordinates. Default to 960×960 pose conditioning (16-pixel alignment), 512×512 face conditioning and 16 fps. Use clips with at least five frames and a length of 4N+1.
- Use the L40S cluster for model runs in a later plan. Plan 2 ends with verified local inputs.

## Task 1 — Fit and build the rig

- [x] Test that the fit is symmetric and scales with the traced body height. Exercise missing or hidden required fit points.
- [x] Implement `rig.fit.fit_profile(samples)` and derive `rig/proportions.json` from reviewed front-facing skeletons 40931624627/0010–0012 and 0016–0018. Use a median in normalized space and document the depth assumptions.
- [x] Implement `rig/build.py` to produce `rig/cat_ear_girl.blend` with an FK armature, camera, named landmark attachments and proxy geometry for the hoodie, body, hair, cat ears and tail. The rig faces −Y in world space and anatomical left is +X.
- [x] Open the generated file headlessly and verify the rig, landmark and camera contract.

## Task 2 — Animate and project

- [x] Exercise still and moving cameras, an offscreen close-up, a front-to-side turn and a pose with measurable joint motion.
- [x] Implement `rig/pose_library.py` with lie flat, get up, sit, stand, wave, paws up, jump, startle and close-up face. Support an agent-authored Blender Python shot script with `animate(rig, scene, frames)`.
- [x] Implement `rig/project.py` to key a shot and sample evaluated camera and joints every frame. Emit `motion.json` with FPS, dimensions, camera data, body-20 and extended point triples, and velocities in screen pixels per second. Keep confidence zero for points outside the camera or facial landmarks on the far side.
- [x] Run the projection checks in headless Blender across the pose library.

## Task 3 — Export and review a shot

- [x] Test the actual command against the rig and a fixture dataset. Decode both videos and verify matched lengths and rates, black-background Wan pose frames, 512×512 face crops and a PNG reference. Reject missing expression assets, invalid clip geometry and an occupied output path.
- [x] Implement `python -m pipeline.pose.shot` with a built-in pose or custom script, a dataset expression, an optional exact face drawing, and the canonical full-body reference 40931624627/0017. Use `render_pose` from Plan 1 and publish the completed bundle together.
- [x] Export example shots with local reviewed data, inspect frame contact sheets, run the full suite, and record the run commands and output schema in `rig/README.md`.
