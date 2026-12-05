"""First-pass pose: rtmlib COCO-WholeBody (133 kp) -> Wan2.2-Animate body-20.

Conversion matches Wan2.2 `AAPoseMeta.load_from_kp2ds` (verified against the vendored
third_party/wan_animate/pose2d_utils.py): body20[i] = mean(kp[A[i]], kp[B[i]]), except
the confidence is the min of the two (plan 1, Task 5).
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from pipeline.pose.schema import Skeleton

A = [0, 6, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 17, 20]
B = [0, 5, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 18, 21]
MIN_MEAN_CONF = 0.2


def wholebody133_to_body20(kp: np.ndarray) -> np.ndarray:
    kp = np.asarray(kp, dtype=float)
    body = (kp[A, :2] + kp[B, :2]) / 2
    conf = np.minimum(kp[A, 2], kp[B, 2])
    return np.concatenate([body, conf[:, None]], axis=1)


@lru_cache(maxsize=1)
def _model():
    from rtmlib import Wholebody
    return Wholebody(mode="performance", backend="onnxruntime", device="cpu")


def extract(image: np.ndarray, drawing_id: str) -> Skeleton:
    """Detect the most confident person; all-zero body + needs_manual when none is usable."""
    h, w = image.shape[:2]
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    model = _model()
    # rtmlib falls back to whole-image pose when the detector finds nobody; treat that as no person.
    boxes = model.det_model(bgr)
    best = None
    if len(boxes):
        keypoints, scores = model.pose_model(bgr, bboxes=boxes)
        # RTMW SimCC scores are unnormalised (~0-10); clip so Wan's 0.5 draw threshold applies.
        conf = np.clip(np.asarray(scores), 0.0, 1.0)
        kp = np.concatenate([np.asarray(keypoints), conf[..., None]], axis=2)
        bodies = [wholebody133_to_body20(p) for p in kp]
        best = max(bodies, key=lambda b: b[:, 2].mean())
    if best is None or best[:, 2].mean() < MIN_MEAN_CONF:
        return Skeleton(drawing_id, w, h, np.zeros((20, 3)), {}, "needs_manual")
    return Skeleton(drawing_id, w, h, best, {}, "auto")


def skeleton_path(skels_dir: Path, drawing_id: str) -> Path:
    vid, idx = drawing_id.split("/")
    return Path(skels_dir) / vid / f"{idx}.json"


def main() -> None:
    from pipeline.prep.manifest import read_manifest

    ap = argparse.ArgumentParser(prog="python -m pipeline.pose.extract")
    ap.add_argument("--status", default="train")
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/skeletons"))
    args = ap.parse_args()
    rows = [r for r in read_manifest(args.manifest) if r.status == args.status and r.duplicate_of is None]
    counts = {"auto": 0, "needs_manual": 0, "kept": 0}
    for r in rows:
        path = skeleton_path(args.out, r.id)
        if path.exists() and Skeleton.from_json(path.read_text()).status in ("corrected", "verified"):
            counts["kept"] += 1
            continue
        s = extract(cv2.imread(r.image_path, cv2.IMREAD_GRAYSCALE), r.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(s.to_json())
        counts[s.status] += 1
    print(f"{len(rows)} drawings: {counts}")


if __name__ == "__main__":
    main()
