import numpy as np

from pipeline.pose.schema import BODY20_NAMES, Skeleton
from pipeline.prep.faces import crop_face, face_box


def skel(points: dict[str, tuple[float, float]]) -> Skeleton:
    body = np.zeros((20, 3))
    for name, (x, y) in points.items():
        body[BODY20_NAMES.index(name)] = (x, y, 0.9)
    return Skeleton("v/0000", 1080, 1080, body)


def test_face_box_centred_on_head_points():
    s = skel({"nose": (540, 400), "r_eye": (510, 380), "l_eye": (570, 380),
              "r_ear": (480, 390), "l_ear": (600, 390)})
    x0, y0, x1, y1 = face_box(s)
    cx, cy = (540 + 510 + 570 + 480 + 600) / 5, (400 + 380 + 380 + 390 + 390) / 5
    assert abs((x0 + x1) / 2 - cx) <= 1 and abs((y0 + y1) / 2 - cy) <= 1
    assert abs((x1 - x0) - 2.2 * 120) <= 1 and (x1 - x0) == (y1 - y0)


def test_face_box_uses_eyes_without_ears():
    s = skel({"nose": (540, 400), "r_eye": (510, 380), "l_eye": (570, 380)})
    x0, _, x1, _ = face_box(s)
    assert abs((x1 - x0) - 2.2 * 60 * 1.8) <= 1


def test_face_box_none_without_points():
    assert face_box(skel({})) is None
    assert face_box(skel({"nose": (540, 400)})) is None


def test_crop_pads_offscreen_with_white():
    s = skel({"r_eye": (10, 10), "l_eye": (70, 10), "r_ear": (0, 20), "l_ear": (80, 20)})
    img = np.full((1080, 1080), 100, np.uint8)
    out = crop_face(img, s)
    assert out.shape == (512, 512)
    assert out[0, 0] == 255
    assert out[-1, -1] == 100
