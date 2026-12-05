# Source

- Repo: https://github.com/Wan-Video/Wan2.2
- Commit: 1ea34ff48f87168174e12956e200b1d908b1c5ff (main, fetched 2026-12-05)
- Path: `wan/modules/animate/preprocess/`
- License: Apache-2.0 (`LICENSE`)

Kept:
- `pose2d_utils.py`: class `AAPoseMeta` only.
- `human_visualization.py`: `draw_aapose_by_meta_new`, `draw_aapose_new`, `draw_handpose_new` (the pose-image renderer used by Wan2.2-Animate preprocessing).

Changes: everything else removed; `matplotlib.colors.hsv_to_rgb` replaced by `colorsys.hsv_to_rgb` (same values) so matplotlib is not a dependency. Drawing logic is unchanged.

Body-20 conversion (`AAPoseMeta.load_from_kp2ds`) uses
A = [0, 6, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 17, 20],
B = [0, 5, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 18, 21],
averaging all three columns (so confidence is the mean). `pipeline.pose.extract` uses the min confidence instead (plan 1, Task 5).
