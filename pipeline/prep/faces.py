"""Expression face crops (512x512) from the skeleton's head points.

Box: centre = mean of confident (conf > 0.3) nose/eyes/ears; side = 2.2 x ear distance,
or 2.2 x eye distance x 1.8 when an ear is missing. None with < 2 face points or with
neither pair (Ruling, plan 1 Task 8). Out-of-frame parts are padded with paper white.
CLI: uv run python -m pipeline.prep.faces
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from pipeline.pose.schema import BODY20_NAMES, Skeleton

FACE_POINTS = ("nose", "r_eye", "l_eye", "r_ear", "l_ear")
MIN_CONF = 0.3
OUT = 512


def face_box(s: Skeleton) -> tuple[int, int, int, int] | None:
    pts = {n: s.body[BODY20_NAMES.index(n)] for n in FACE_POINTS}
    ok = {n: p[:2] for n, p in pts.items() if p[2] > MIN_CONF}
    if len(ok) < 2:
        return None
    if "r_ear" in ok and "l_ear" in ok:
        side = 2.2 * np.linalg.norm(ok["r_ear"] - ok["l_ear"])
    elif "r_eye" in ok and "l_eye" in ok:
        side = 2.2 * np.linalg.norm(ok["r_eye"] - ok["l_eye"]) * 1.8
    else:
        return None
    side = int(round(side))
    if side < 2:
        return None
    cx, cy = np.mean(list(ok.values()), axis=0)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    return x0, y0, x0 + side, y0 + side


def crop_face(img: np.ndarray, s: Skeleton) -> np.ndarray | None:
    box = face_box(s)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    canvas = np.full((y1 - y0, x1 - x0) + img.shape[2:], 255, img.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    interp = cv2.INTER_AREA if canvas.shape[0] > OUT else cv2.INTER_CUBIC
    return cv2.resize(canvas, (OUT, OUT), interpolation=interp)


def main() -> None:
    from pipeline.pose.extract import skeleton_path
    from pipeline.prep.manifest import read_manifest

    ap = argparse.ArgumentParser(prog="python -m pipeline.prep.faces")
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    ap.add_argument("--skeletons", type=Path, default=Path("data/skeletons"))
    ap.add_argument("--out", type=Path, default=Path("data/faces"))
    args = ap.parse_args()
    rows = [r for r in read_manifest(args.manifest) if r.status == "train" and r.duplicate_of is None]
    written, missing = 0, []
    for r in rows:
        sp = skeleton_path(args.skeletons, r.id)
        if not sp.exists():
            missing.append(r.id)
            continue
        face = crop_face(cv2.imread(r.image_path, cv2.IMREAD_GRAYSCALE), Skeleton.from_json(sp.read_text()))
        if face is None:
            missing.append(r.id)
            continue
        out = args.out / r.video_id / f"{r.index:04d}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), face)
        written += 1
    print(f"{written}/{len(rows)} face crops written; no face box: {len(missing)}")


if __name__ == "__main__":
    main()
