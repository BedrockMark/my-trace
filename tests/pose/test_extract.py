import numpy as np

from pipeline.pose.extract import extract, wholebody133_to_body20
from pipeline.pose.schema import BODY20_NAMES, EXTENDED_NAMES, Skeleton


def kp133() -> np.ndarray:
    kp = np.zeros((133, 3))
    kp[:, 2] = 0.9
    return kp


def test_body20_neck_is_shoulder_midpoint():
    kp = kp133()
    kp[5, :2] = (100, 100)
    kp[6, :2] = (200, 100)
    kp[5, 2], kp[6, 2] = 0.8, 0.6
    body = wholebody133_to_body20(kp)
    assert body.shape == (20, 3)
    assert BODY20_NAMES[1] == "neck"
    assert tuple(body[1, :2]) == (150, 100)
    assert body[1, 2] == 0.6  # min of the two confidences
    assert tuple(body[2, :2]) == tuple(kp[6, :2])  # r_shoulder = COCO 6


def test_body20_toes_average_feet_points():
    kp = kp133()
    kp[17, :2], kp[18, :2] = (10, 500), (30, 520)  # left big / small toe
    kp[20, :2], kp[21, :2] = (100, 500), (120, 540)  # right big / small toe
    body = wholebody133_to_body20(kp)
    assert BODY20_NAMES[18:] == ("l_toe", "r_toe")
    assert tuple(body[18, :2]) == (20, 510)
    assert tuple(body[19, :2]) == (110, 520)


def test_skeleton_json_roundtrip():
    body = np.arange(60, dtype=float).reshape(20, 3)
    s = Skeleton("v/0001", 1080, 1080, body, {"tail_tip": (1.0, 2.0, 1.0)}, "corrected")
    back = Skeleton.from_json(s.to_json())
    assert back.drawing_id == "v/0001" and back.status == "corrected"
    assert (back.width, back.height) == (1080, 1080)
    np.testing.assert_array_equal(back.body, body)
    assert back.extended == {"tail_tip": (1.0, 2.0, 1.0)}
    assert set(EXTENDED_NAMES) >= set(back.extended)


def test_no_detection_yields_needs_manual():
    s = extract(np.full((540, 540), 240, np.uint8), "v/0000")
    assert s.status == "needs_manual"
    assert s.body.shape == (20, 3)
    assert s.body[:, 2].max() == 0
    assert (s.width, s.height) == (540, 540)
