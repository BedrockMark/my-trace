"""Annotation helpers for the Task 9 review pass.

preview: render one drawing (optionally a zoomed source-pixel region) with a labelled
coordinate grid and the skeleton after applying a corrections file in memory, so a
reviewer can check placements before `review apply` writes them.

fields: merge review-field files ({id: {caption, expression, shot}}) into the manifest.

CLI:
  uv run python -m pipeline.pose.annotate preview <drawing_id> [--corrections F] [--region x0 y0 x1 y1] [--out P]
  uv run python -m pipeline.pose.annotate fields <file> [<file> ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.pose.check import EXPRESSIONS
from pipeline.pose.extract import skeleton_path
from pipeline.pose.render import render_pose
from pipeline.pose.review import _apply_one
from pipeline.pose.schema import BODY20_NAMES, Skeleton
from pipeline.prep.manifest import read_manifest, write_manifest

SHOTS = ("full", "medium", "close_up", "extreme_close_up")


def apply_review_fields(manifest: Path, files: list[Path]) -> int:
    rows = read_manifest(manifest)
    by_id = {r.id: r for r in rows}
    changed = 0
    for f in files:
        for drawing_id, fields in json.loads(Path(f).read_text(encoding="utf-8")).items():
            if drawing_id not in by_id:
                raise ValueError(f"{f}: unknown drawing id {drawing_id}")
            r = by_id[drawing_id]
            before = (r.caption, r.expression, r.shot, r.shot_source)
            for key, value in fields.items():
                if key == "caption":
                    r.caption = str(value).strip()
                elif key == "expression":
                    if value not in EXPRESSIONS:
                        raise ValueError(f"{drawing_id}: unknown expression {value!r}")
                    r.expression = value
                elif key == "shot":
                    if value not in SHOTS:
                        raise ValueError(f"{drawing_id}: unknown shot {value!r}")
                    r.shot, r.shot_source = value, "review"
                else:
                    raise ValueError(f"{drawing_id}: unknown field {key!r}")
            changed += before != (r.caption, r.expression, r.shot, r.shot_source)
    write_manifest(rows, manifest)
    return changed


def _grid_step(span: int) -> int:
    for step in (10, 20, 25, 50, 100, 200):
        if span / step <= 12:
            return step
    return 250


def render_annotated(img: np.ndarray, s: Skeleton, region: tuple[int, int, int, int] | None = None,
                     size: int = 800, title: str | None = None) -> np.ndarray:
    """Drawing (grey) cropped to a source-pixel region, with coordinate grid, Wan pose overlay,
    body joint names and extended-point crosses; BGR uint8."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = region or (0, 0, w, h)

    def crop(a: np.ndarray, fill: int) -> np.ndarray:
        canvas = np.full((y1 - y0, x1 - x0) + a.shape[2:], fill, a.dtype)
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if sx1 > sx0 and sy1 > sy0:
            canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
        return canvas

    scale = size / max(x1 - x0, y1 - y0)
    dsize = (round((x1 - x0) * scale), round((y1 - y0) * scale))
    base = cv2.cvtColor(cv2.resize(crop(img, 255), dsize, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    pose = cv2.resize(crop(cv2.cvtColor(render_pose(s), cv2.COLOR_RGB2BGR), 0), dsize, interpolation=cv2.INTER_NEAREST)
    drawn = pose.any(axis=2)
    base[drawn] = (0.35 * base[drawn] + 0.65 * pose[drawn]).astype(np.uint8)

    def to_px(x: float, y: float) -> tuple[int, int]:
        return int((x - x0) * scale), int((y - y0) * scale)

    step = _grid_step(x1 - x0)
    for g in range((x0 // step + 1) * step, x1, step):
        u = to_px(g, y0)[0]
        cv2.line(base, (u, 0), (u, dsize[1]), (230, 200, 170), 1)
        cv2.putText(base, str(g), (u + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 90, 0), 1)
    for g in range((y0 // step + 1) * step, y1, step):
        v = to_px(x0, g)[1]
        cv2.line(base, (0, v), (dsize[0], v), (230, 200, 170), 1)
        cv2.putText(base, str(g), (2, v - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 90, 0), 1)
    for name, (x, y, c) in zip(BODY20_NAMES, s.body):
        if c >= 0.5:
            cv2.putText(base, name, (to_px(x, y)[0] + 4, to_px(x, y)[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 170), 1, cv2.LINE_AA)
    for name, (x, y, c) in s.extended.items():
        if c > 0:
            p = to_px(x, y)
            cv2.drawMarker(base, p, (200, 0, 200), cv2.MARKER_CROSS, 14, 2)
            cv2.putText(base, name, (p[0] + 5, p[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 0, 200), 1)
    cv2.putText(base, title or f"{s.drawing_id} [{s.status}] region {x0},{y0}-{x1},{y1}", (4, dsize[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return base


def preview(drawing_id: str, manifest: Path, skels_dir: Path, corrections: Path | None,
            out: Path, region: tuple[int, int, int, int] | None = None, size: int = 800) -> Path:
    row = {r.id: r for r in read_manifest(manifest)}[drawing_id]
    img = cv2.imread(row.image_path, cv2.IMREAD_GRAYSCALE)
    s = Skeleton.from_json(skeleton_path(skels_dir, drawing_id).read_text())
    if corrections is not None and Path(corrections).exists():
        c = json.loads(Path(corrections).read_text(encoding="utf-8")).get(drawing_id)
        if c:
            s = _apply_one(s, c)
    base = render_annotated(img, s, region, size)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), base)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m pipeline.pose.annotate")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preview")
    p.add_argument("drawing_id")
    p.add_argument("--corrections", type=Path)
    p.add_argument("--region", type=int, nargs=4)
    p.add_argument("--size", type=int, default=800)
    p.add_argument("--out", type=Path)
    f = sub.add_parser("fields")
    f.add_argument("files", type=Path, nargs="+")
    for q in (p, f):
        q.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
        q.add_argument("--skeletons", type=Path, default=Path("data/skeletons"))
    args = ap.parse_args()
    if args.command == "fields":
        print(f"updated {apply_review_fields(args.manifest, args.files)} rows")
        return
    out = args.out or Path(".temp/review/preview") / (args.drawing_id.replace("/", "_") + ".png")
    print(preview(args.drawing_id, args.manifest, args.skeletons, args.corrections, out,
                  tuple(args.region) if args.region else None, args.size))


if __name__ == "__main__":
    main()
