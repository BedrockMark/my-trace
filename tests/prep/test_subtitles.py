import cv2
import numpy as np

from pipeline.prep.subtitles import figure_bbox, remove_typed_text, typed_text_mask

PAPER = 235


def pencil_figure() -> np.ndarray:
    """Paper with mid-grey pencil strokes of varying width forming a figure at the centre."""
    img = np.full((1080, 1080), PAPER, np.uint8)
    rng = np.random.default_rng(0)
    cv2.circle(img, (540, 420), 160, 130, 3)
    cv2.ellipse(img, (540, 720), (180, 200), 0, 180, 360, 130, 4)
    for _ in range(25):
        p1 = (int(rng.integers(380, 700)), int(rng.integers(300, 900)))
        p2 = (p1[0] + int(rng.integers(-60, 60)), p1[1] + int(rng.integers(-60, 60)))
        cv2.line(img, p1, p2, int(rng.integers(110, 150)), int(rng.integers(2, 5)))
    return img


def put_text(img: np.ndarray, org: tuple[int, int], scale: float = 1.2) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, "Thank you for watching", org, cv2.FONT_HERSHEY_SIMPLEX, scale, 0, 2, cv2.LINE_AA)
    return out


def text_pixels(org, scale=1.2) -> np.ndarray:
    blank = np.full((1080, 1080), 255, np.uint8)
    return put_text(blank, org, scale) < 70


def test_typed_text_masked_pencil_kept():
    base = pencil_figure()
    img = put_text(base, (200, 1000))
    mask = typed_text_mask(img)
    text = text_pixels((200, 1000))
    pencil = base < PAPER - 40
    assert mask[text].mean() >= 0.90
    assert mask[pencil & ~text].mean() <= 0.02


def test_clean_image_has_empty_mask():
    assert not typed_text_mask(pencil_figure()).any()


def test_remove_returns_overlap_fraction():
    base = pencil_figure()
    bbox = figure_bbox(base)
    assert bbox is not None
    x0, y0, x1, y1 = bbox
    assert x0 < 540 < x1 and y0 < 600 < y1

    cleaned, overlap = remove_typed_text(put_text(base, (380, 600), 0.9))
    assert overlap > 0
    assert (cleaned[580:610, 380:700] < 70).mean() < 0.01  # text inpainted away

    _, overlap_out = remove_typed_text(put_text(base, (20, 60), 0.9))
    assert overlap_out == 0


def test_figure_bbox_none_on_blank_paper():
    assert figure_bbox(np.full((200, 200), PAPER, np.uint8)) is None


def test_figure_bbox_ignores_paper_vignette():
    """Photographed paper darkens toward the edges; only pencil strokes count."""
    yy, xx = np.mgrid[0:1080, 0:1080]
    r = np.hypot(xx - 540, yy - 540) / 540
    img = np.clip(235 - 90 * np.clip(r - 0.6, 0, None) - 0.06 * yy, 0, 255).astype(np.uint8)
    cv2.circle(img, (540, 700), 80, 120, 3)
    x0, y0, x1, y1 = figure_bbox(img)
    assert abs(x0 - 460) <= 6 and abs(x1 - 620) <= 6
    assert abs(y0 - 620) <= 6 and abs(y1 - 780) <= 6


def test_figure_bbox_ignores_paper_edge_and_specks():
    img = np.full((1080, 1080), 235, np.uint8)
    cv2.circle(img, (540, 700), 80, 120, 3)
    cv2.line(img, (0, 3), (1079, 5), 90, 3)          # photographed paper edge
    for x, y in [(30, 300), (1050, 200), (900, 1000)]:
        cv2.circle(img, (x, y), 2, 100, -1)           # dust specks
    x0, y0, x1, y1 = figure_bbox(img)
    assert abs(x0 - 460) <= 6 and abs(x1 - 620) <= 6
    assert abs(y0 - 620) <= 6 and abs(y1 - 780) <= 6


def test_figure_bbox_keeps_figure_cut_by_frame():
    img = np.full((1080, 1080), 235, np.uint8)
    cv2.circle(img, (540, 1000), 300, 120, 4)  # big head running off the bottom
    x0, y0, x1, y1 = figure_bbox(img)
    assert y1 == 1080 and abs(y0 - 700) <= 6


def test_dark_pencil_on_a_line_not_masked():
    """Dark (but not black) pencil fragments along a floor line are not typed text."""
    img = pencil_figure()
    rng = np.random.default_rng(1)
    x = 100
    while x < 1000:  # broken stroke: short dark pieces with small gaps
        n = int(rng.integers(8, 25))
        cv2.line(img, (x, 950), (x + n, 951), 60, 4)
        x += n + int(rng.integers(3, 8))
    assert not typed_text_mask(img).any()
