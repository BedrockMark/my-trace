"""Showcase sheet: N frames sampled evenly across one video, each drawn like a review preview
(zoomed on the figure, source-pixel grid, Wan pose overlay, joint names, extended points),
tiled into a cols x rows grid.

CLI: uv run python -m pipeline.pose.showcase 43969809945 [--n 16] [--cols 4] [--cell 600] [--out P]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from pipeline.pose.annotate import render_annotated
from pipeline.pose.extract import skeleton_path
from pipeline.pose.schema import Skeleton
from pipeline.prep.manifest import ManifestRow, read_manifest
from pipeline.prep.subtitles import figure_bbox

LABEL_H = 26
PAD = 0.12
MIN_SIDE = 320


def pick_frames(rows: list[ManifestRow], n: int) -> list[ManifestRow]:
    """Rows showing on screen at n evenly spaced video frames, over the non-dropped span."""
    usable = sorted((r for r in rows if r.status != "dropped"), key=lambda r: r.start_frame)
    first, last = usable[0].start_frame, usable[-1].start_frame + usable[-1].hold_frames - 1
    picked = []
    for f in np.linspace(first, last, n):
        on = [r for r in usable if r.start_frame <= f]
        picked.append(on[-1])
    return picked


def auto_region(img: np.ndarray, s: Skeleton) -> tuple[int, int, int, int]:
    """Square source-pixel region around the figure and every placed point, padded."""
    h, w = img.shape[:2]
    pts = [(x, y) for x, y, c in s.body if c >= 0.5] + [(x, y) for x, y, c in s.extended.values() if c > 0]
    box = figure_bbox(img)
    if box is not None:
        pts += [(box[0], box[1]), (box[2], box[3])]
    if not pts:
        return 0, 0, w, h
    xs, ys = zip(*pts)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side = max(max(xs) - min(xs), max(ys) - min(ys), MIN_SIDE) * (1 + 2 * PAD)
    side = min(side, max(w, h) * 1.1)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    return x0, y0, x0 + int(side), y0 + int(side)


def label_text(r: ManifestRow, src: ManifestRow) -> str:
    """Time and index of the shown frame; caption/expression from the drawing it replays (src)."""
    dup = f" (={src.index:04d})" if src.id != r.id else ""
    return f"t={r.start_frame / r.fps:.2f}s #{r.index:04d}{dup} {src.expression} | {src.caption}"


def _label(r: ManifestRow, src: ManifestRow, cell: int) -> np.ndarray:
    bar = np.full((LABEL_H, cell, 3), 255, np.uint8)
    text = label_text(r, src)
    scale = 0.42 * cell / 600
    while cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > cell - 8 and len(text) > 10:
        text = text[:-2]
    cv2.putText(bar, text, (4, LABEL_H - 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return bar


def make_showcase(video_id: str, manifest: Path, skels_dir: Path, out: Path,
                  n: int = 16, cols: int = 4, cell: int = 600) -> Path:
    rows = [r for r in read_manifest(manifest) if r.video_id == video_id]
    by_id = {r.id: r for r in rows}
    cells = []
    for r in pick_frames(rows, n):
        shown = r.duplicate_of or r.id  # replays reuse the original drawing's skeleton
        img = cv2.imread(r.image_path, cv2.IMREAD_GRAYSCALE)
        path = skeleton_path(skels_dir, shown)
        s = (Skeleton.from_json(path.read_text()) if path.exists()
             else Skeleton(shown, img.shape[1], img.shape[0], np.zeros((20, 3)), {}, "missing"))
        x0, y0, x1, y1 = region = auto_region(img, s)
        pic = render_annotated(img, s, region, cell, title=f"{shown} [{s.status}] {x0},{y0}-{x1},{y1}")
        pic = cv2.resize(pic, (cell, cell)) if pic.shape[:2] != (cell, cell) else pic
        tile = np.vstack([_label(r, by_id[shown], cell), pic])
        cv2.rectangle(tile, (0, 0), (cell - 1, cell + LABEL_H - 1), (90, 90, 90), 1)
        cells.append(tile)
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 255))
    sheet = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m pipeline.pose.showcase")
    ap.add_argument("video_id")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--cell", type=int, default=600)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    ap.add_argument("--skeletons", type=Path, default=Path("data/skeletons"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or Path("outputs/showcase") / f"{args.video_id}_skeletons.png"
    print(make_showcase(args.video_id, args.manifest, args.skeletons, out, args.n, args.cols, args.cell))


if __name__ == "__main__":
    main()
