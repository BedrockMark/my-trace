"""Automatic consistency checks over reviewed skeletons; output feeds a targeted re-review.

Checks (each returns (drawing_id, kind, message)):
- lr_order: with both eyes visible, shoulders / hips / ears / ear tips must have the same
  left-right order as the eyes (character's own left/right).
- neck_head: the neck must lie within NECK_HEAD x head size of the head-point centroid
  (eyes, nose, ears, ear tips); catches a misread head that drags the whole body.
- jump: between consecutive drawings of one sequence, a joint that moves more than
  JUMP x body scale beyond the drawing pair's median motion (global moves are allowed).

CLI: uv run python -m pipeline.pose.consistency [--out .temp/review/issues.json]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pipeline.pose.schema import BODY20_NAMES, Skeleton
from pipeline.prep.manifest import ManifestRow

J = {n: i for i, n in enumerate(BODY20_NAMES)}
HEAD_POINTS = ("nose", "r_eye", "l_eye", "r_ear", "l_ear", "ear_tip_l", "ear_tip_r")
LR_PAIRS = (("r_shoulder", "l_shoulder"), ("r_hip", "l_hip"), ("r_ear", "l_ear"), ("ear_tip_r", "ear_tip_l"))
NECK_HEAD = 1.2
JUMP = 0.25
LR_MIN = 0.03


def _points(s: Skeleton) -> dict[str, np.ndarray]:
    pts = {n: s.body[i, :2] for n, i in J.items() if s.body[i, 2] >= 0.5}
    pts.update({n: np.array(v[:2]) for n, v in s.extended.items() if v[2] > 0})
    return pts


def _scale(pts: dict[str, np.ndarray]) -> float:
    if len(pts) < 2:
        return 0.0
    a = np.array(list(pts.values()))
    return float(np.linalg.norm(a.max(0) - a.min(0)))


def _single(s: Skeleton) -> list[tuple[str, str, str]]:
    pts, out = _points(s), []
    scale = _scale(pts)
    if "r_eye" in pts and "l_eye" in pts and scale > 0:
        ref = np.sign(pts["l_eye"][0] - pts["r_eye"][0])
        for r, l in LR_PAIRS:
            if r in pts and l in pts:
                dx = pts[l][0] - pts[r][0]
                if abs(dx) > LR_MIN * scale and np.sign(dx) == -ref:
                    out.append((s.drawing_id, "lr_order", f"{r}/{l} order opposite to the eyes"))
    head = [pts[n] for n in HEAD_POINTS if n in pts]
    if "neck" in pts and len(head) >= 2:
        h = np.array(head)
        size = max(np.linalg.norm(a - b) for a in h for b in h)
        dist = np.linalg.norm(pts["neck"] - h.mean(0))
        if size > 0 and dist > NECK_HEAD * size:
            out.append((s.drawing_id, "neck_head",
                        f"neck {dist:.0f}px from head centre (head size {size:.0f}px)"))
    return out


def _jumps(prev: Skeleton, cur: Skeleton) -> list[tuple[str, str, str]]:
    a, b = _points(prev), _points(cur)
    shared = sorted(set(a) & set(b))
    if len(shared) < 3:
        return []
    d = {n: b[n] - a[n] for n in shared}
    med = np.median(np.array(list(d.values())), axis=0)
    scale = (_scale(a) + _scale(b)) / 2
    out = []
    for n in shared:
        extra = np.linalg.norm(d[n] - med)
        if extra > JUMP * scale:
            out.append((cur.drawing_id, "jump",
                        f"{n} moves {extra:.0f}px beyond the common motion vs {prev.drawing_id}"))
    return out


def find_issues(rows: list[ManifestRow], skels: dict[str, Skeleton]) -> list[tuple[str, str, str]]:
    issues = []
    by_seq: dict[str, list[ManifestRow]] = defaultdict(list)
    for r in rows:
        if r.id in skels:
            issues += _single(skels[r.id])
            by_seq[r.sequence_id].append(r)
    for seq_rows in by_seq.values():
        seq_rows.sort(key=lambda r: r.index)
        for p, c in zip(seq_rows, seq_rows[1:]):
            issues += _jumps(skels[p.id], skels[c.id])
    return issues


def main() -> None:
    from pipeline.pose.review import load_skeletons
    from pipeline.prep.manifest import read_manifest

    ap = argparse.ArgumentParser(prog="python -m pipeline.pose.consistency")
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    ap.add_argument("--skeletons", type=Path, default=Path("data/skeletons"))
    ap.add_argument("--out", type=Path, default=Path(".temp/review/issues.json"))
    args = ap.parse_args()
    rows = [r for r in read_manifest(args.manifest)
            if r.character == "cat_ear" and r.status == "train" and r.duplicate_of is None]
    issues = find_issues(rows, load_skeletons(args.skeletons, rows))
    grouped: dict[str, list[str]] = defaultdict(list)
    for d, k, m in issues:
        grouped[d].append(f"{k}: {m}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(grouped, indent=1), encoding="utf-8")
    print(f"{len(grouped)} drawings flagged; by kind: {dict(Counter(k for _, k, _ in issues))} -> {args.out}")


if __name__ == "__main__":
    main()
