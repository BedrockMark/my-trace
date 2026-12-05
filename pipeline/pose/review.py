"""Review sheets (drawing + skeleton overlay) and correction files.

Correction file (data/skeletons/corrections/<video_id>.json):
  {"<drawing_id>": {"set": {"<name>": [x, y]}, "hide": ["<name>"],
                    "extended": {"tail_tip": [x, y]}, "status": "corrected|verified"}}
Names come from BODY20_NAMES / EXTENDED_NAMES; `set` gives conf 1.0, `hide` conf 0.0
(a hidden extended point is kept as (0, 0, 0): reviewed, not visible).
CLI: uv run python -m pipeline.pose.review sheets|apply
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from pipeline.pose.extract import skeleton_path
from pipeline.pose.render import render_pose
from pipeline.pose.schema import BODY20_NAMES, EXTENDED_NAMES, STATUSES, Skeleton
from pipeline.prep.manifest import ManifestRow, read_manifest

CELL = 360
COLS = 4
LABEL_H = 22
GRID_STEPS = 10  # faint grid every 1/10 of the frame, to read source coordinates


def _apply_one(s: Skeleton, c: dict) -> Skeleton:
    for key in c:
        if key not in ("set", "hide", "extended", "status"):
            raise ValueError(f"{s.drawing_id}: unknown correction key {key!r}")
    body = s.body.copy()
    ext = dict(s.extended)
    sets = dict(c.get("set", {}))
    sets.update(c.get("extended", {}))
    for name, (x, y) in sets.items():
        if name in BODY20_NAMES:
            body[BODY20_NAMES.index(name)] = (x, y, 1.0)
        elif name in EXTENDED_NAMES:
            ext[name] = (float(x), float(y), 1.0)
        else:
            raise ValueError(f"{s.drawing_id}: unknown joint name {name!r}")
    for name in c.get("hide", []):
        if name in BODY20_NAMES:
            body[BODY20_NAMES.index(name), 2] = 0.0
        elif name in EXTENDED_NAMES:
            ext[name] = (0.0, 0.0, 0.0)  # reviewed: not visible
        else:
            raise ValueError(f"{s.drawing_id}: unknown joint name {name!r}")
    status = c.get("status", s.status)
    if status not in STATUSES:
        raise ValueError(f"{s.drawing_id}: unknown status {status!r}")
    return Skeleton(s.drawing_id, s.width, s.height, body, ext, status)


def apply_corrections(skels_dir: Path, corrections: Path) -> int:
    """Apply one correction file (or every *.json in a directory); return skeletons changed."""
    corrections = Path(corrections)
    files = sorted(corrections.glob("*.json")) if corrections.is_dir() else [corrections]
    changed = 0
    for f in files:
        for drawing_id, c in json.loads(f.read_text(encoding="utf-8")).items():
            path = skeleton_path(skels_dir, drawing_id)
            old = path.read_text()
            new = _apply_one(Skeleton.from_json(old), c).to_json()
            if new != old:
                path.write_text(new)
                changed += 1
    return changed


def _cell(row: ManifestRow, s: Skeleton | None) -> np.ndarray:
    img = cv2.imread(row.image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.cvtColor(cv2.resize(img, (CELL, CELL), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    for k in range(1, GRID_STEPS):
        v = k * CELL // GRID_STEPS
        cv2.line(img, (v, 0), (v, CELL), (225, 215, 200), 1)
        cv2.line(img, (0, v), (CELL, v), (225, 215, 200), 1)
    status = "missing"
    if s is not None:
        status = s.status
        pose = cv2.cvtColor(render_pose(s, (CELL, CELL)), cv2.COLOR_RGB2BGR)
        drawn = pose.any(axis=2)
        img[drawn] = (0.5 * img[drawn] + 0.5 * pose[drawn]).astype(np.uint8)
        sx, sy = CELL / s.width, CELL / s.height
        for i, (x, y, c) in enumerate(s.body):
            if c >= 0.5:
                cv2.putText(img, str(i), (int(x * sx) + 3, int(y * sy) - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 160), 1, cv2.LINE_AA)
        for name, (x, y, c) in s.extended.items():
            if c <= 0:
                continue
            p = (int(x * sx), int(y * sy))
            cv2.drawMarker(img, p, (200, 0, 200), cv2.MARKER_CROSS, 10, 1)
            cv2.putText(img, name, (p[0] + 4, p[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 0, 200), 1)
    label = np.full((LABEL_H, CELL, 3), 255, np.uint8)
    cv2.putText(label, f"{row.id} {row.shot} [{status}]", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)
    out = np.vstack([label, img])
    cv2.rectangle(out, (0, 0), (CELL - 1, CELL + LABEL_H - 1), (120, 120, 120), 1)
    return out


def make_sheet(rows: list[ManifestRow], skels: dict[str, Skeleton], out: Path,
               per_page: int = 12) -> list[Path]:
    """One PNG per page per video: <video_id>_<page:02d>.png in `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_video: dict[str, list[ManifestRow]] = defaultdict(list)
    for r in rows:
        by_video[r.video_id].append(r)
    pages = []
    for vid, vrows in by_video.items():
        for p in range(math.ceil(len(vrows) / per_page)):
            cells = [_cell(r, skels.get(r.id)) for r in vrows[p * per_page:(p + 1) * per_page]]
            while len(cells) % COLS:
                cells.append(np.full_like(cells[0], 255))
            sheet = np.vstack([np.hstack(cells[i:i + COLS]) for i in range(0, len(cells), COLS)])
            path = out / f"{vid}_{p:02d}.png"
            cv2.imwrite(str(path), sheet)
            pages.append(path)
    return pages


def load_skeletons(skels_dir: Path, rows: list[ManifestRow]) -> dict[str, Skeleton]:
    skels = {}
    for r in rows:
        p = skeleton_path(skels_dir, r.id)
        if p.exists():
            skels[r.id] = Skeleton.from_json(p.read_text())
    return skels


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m pipeline.pose.review")
    ap.add_argument("command", choices=["sheets", "apply"])
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    ap.add_argument("--skeletons", type=Path, default=Path("data/skeletons"))
    ap.add_argument("--corrections", type=Path, default=Path("data/skeletons/corrections"))
    ap.add_argument("--out", type=Path, default=Path(".temp/review"))
    ap.add_argument("--video", action="append", help="limit sheets to these video ids")
    ap.add_argument("--per-page", type=int, default=12)
    args = ap.parse_args()
    if args.command == "apply":
        print(f"changed {apply_corrections(args.skeletons, args.corrections)} skeletons")
        return
    rows = [r for r in read_manifest(args.manifest)
            if r.status == "train" and r.duplicate_of is None
            and (not args.video or r.video_id in args.video)]
    pages = make_sheet(rows, load_skeletons(args.skeletons, rows), args.out, args.per_page)
    print(f"wrote {len(pages)} pages to {args.out}")


if __name__ == "__main__":
    main()
