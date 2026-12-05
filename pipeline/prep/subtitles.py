"""Detect and inpaint typed (font) text; keep hand-drawn marks.

Typed text is near-black (< TEXT_MAX, 10th percentile < TEXT_CORE_MAX) with uniform stroke
width; pencil is mid-grey and even its darkest strokes stay above ~45 (Ruling, final review).
A dark connected component counts as typed text when its stroke half-width (distance
transform on its ridge) has std < STROKE_STD_MAX and it has >= MIN_SIBLINGS other
uniform-stroke components on the same text line. The mask is dilated DILATE px and
inpainted with Telea.

"Same text line" (Ruling, plan 1 Task 3): bottoms within BASELINE_TOL px, or vertical
spans overlapping >= 50 % of the shorter one (descenders, CJK sub-components), and a
horizontal gap <= 4x the taller height.
"""
from __future__ import annotations

import cv2
import numpy as np

TEXT_MAX = 70
TEXT_CORE_MAX = 25  # typed text cores are near 0; dark pencil bottoms out ~45+
STROKE_STD_MAX = 1.0
MIN_SIBLINGS = 3
BASELINE_TOL = 6
DILATE = 3
MIN_AREA = 4
FIGURE_DELTA = 40
BG_KERNEL = 25
MIN_STROKE_AREA = 40
EDGE_BAND = 12


def _stroke_width_std(comp: np.ndarray) -> float:
    dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ridge = (dt > 0) & (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8)))
    vals = dt[ridge]
    if vals.size == 0:
        return float("inf")
    vals = vals[vals >= 0.5 * np.median(vals)]  # drop stroke-end tapering
    return float(np.std(vals))


def _same_line(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap = min(ay + ah, by + bh) - max(ay, by)
    vertical = abs((ay + ah) - (by + bh)) <= BASELINE_TOL or overlap >= 0.5 * min(ah, bh)
    gap = max(bx - (ax + aw), ax - (bx + bw), 0)
    return vertical and gap <= 4 * max(ah, bh)


def typed_text_mask(img: np.ndarray) -> np.ndarray:
    dark = (img < TEXT_MAX).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    boxes: list[tuple[int, tuple[int, int, int, int]]] = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA:
            continue
        comp = labels[y:y + h, x:x + w] == i
        if np.percentile(img[y:y + h, x:x + w][comp], 10) >= TEXT_CORE_MAX:
            continue
        if _stroke_width_std(np.pad(comp, 1)) < STROKE_STD_MAX:
            boxes.append((i, (int(x), int(y), int(w), int(h))))
    lines = {
        i: box for i, box in boxes
        if sum(1 for j, other in boxes if j != i and _same_line(box, other)) >= MIN_SIBLINGS
    }
    # Attach dots, accents and punctuation that sit right next to a text line.
    marks = [i for i, box in boxes if i not in lines and any(_attached(box, k) for k in lines.values())]
    keep = list(lines) + marks
    return np.isin(labels, keep) if keep else np.zeros(img.shape, bool)


def _attached(mark: tuple[int, int, int, int], letter: tuple[int, int, int, int]) -> bool:
    mx, my, mw, mh = mark
    lx, ly, lw, lh = letter
    hgap = max(mx - (lx + lw), lx - (mx + mw), 0)
    vgap = max(my - (ly + lh), ly - (my + mh), 0)
    return mh <= lh and hgap <= lh and vgap <= 0.5 * lh


def figure_bbox(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of pencil strokes: pixels darker than the local paper by > 40, after a 3x3 opening.

    Local paper = grey closing with a BG_KERNEL ellipse, which removes strokes but keeps the
    photo's vignette and shading (Ruling, plan 1 Task 9: a global paper median let the vignette
    count as strokes and pushed small figures to close_up).
    """
    paper = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BG_KERNEL, BG_KERNEL)))
    strokes = (img.astype(np.int16) < paper.astype(np.int16) - FIGURE_DELTA).astype(np.uint8)
    strokes = cv2.morphologyEx(strokes, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Drop dust specks and the photographed paper edge (a component hugging one border).
    h, w = img.shape[:2]
    n, _, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    boxes = []
    for x, y, bw, bh, area in stats[1:]:
        hugs_border = y + bh <= EDGE_BAND or y >= h - EDGE_BAND or x + bw <= EDGE_BAND or x >= w - EDGE_BAND
        if area >= MIN_STROKE_AREA and not hugs_border:
            boxes.append((x, y, x + bw, y + bh))
    if not boxes:
        return None
    b = np.array(boxes)
    return int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max())


def remove_typed_text(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Inpaint typed text; return (cleaned, fraction of the figure bbox covered by the mask)."""
    mask = typed_text_mask(img)
    if not mask.any():
        return img.copy(), 0.0
    k = 2 * DILATE + 1
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8))
    cleaned = cv2.inpaint(img, mask * 255, 5, cv2.INPAINT_TELEA)
    bbox = figure_bbox(cleaned)
    if bbox is None:
        return cleaned, 0.0
    x0, y0, x1, y1 = bbox
    return cleaned, float(mask[y0:y1, x0:x1].mean())
