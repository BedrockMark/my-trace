import av
import numpy as np
import pytest

from pipeline.pose.render import render_pose, synthetic_hand, to_humanapi_meta, write_pose_video
from pipeline.pose.schema import Skeleton


def skel(conf: float = 1.0) -> Skeleton:
    rng = np.random.default_rng(0)
    body = np.zeros((20, 3))
    body[:, 0] = rng.uniform(300, 780, 20)
    body[:, 1] = rng.uniform(200, 900, 20)
    body[:, 2] = conf
    return Skeleton("v/0000", 1080, 1080, body)


def test_meta_is_normalised():
    s = skel()
    s.body[1] = (540, 540, 1.0)
    m = to_humanapi_meta(s)
    assert (m["width"], m["height"]) == (1080, 1080)
    assert m["keypoints_body"].shape == (20, 3)
    np.testing.assert_allclose(m["keypoints_body"][1], (0.5, 0.5, 1.0))
    assert m["keypoints_left_hand"].shape == (21, 3) and not m["keypoints_left_hand"].any()
    assert m["keypoints_right_hand"].shape == (21, 3) and not m["keypoints_right_hand"].any()


def arm(elbow=(500, 500), wrist=(500, 600), conf=1.0) -> Skeleton:
    body = np.zeros((20, 3))
    body[3] = body[6] = (*elbow, conf)
    body[4] = body[7] = (*wrist, conf)
    return Skeleton("v/0000", 1080, 1080, body)


def test_synthetic_hand_extends_past_the_wrist_along_the_forearm():
    s = arm()
    right, left = synthetic_hand(s.body, "r"), synthetic_hand(s.body, "l")
    assert right.shape == (21, 3)
    np.testing.assert_allclose(right[0], (500, 600, 1))
    assert (right[1:, 1] > 600).all()
    assert np.hypot(*(right[12, :2] - right[0, :2])) == pytest.approx(0.6 * 100)
    # Mirrored thumbs, shared middle finger.
    assert right[4, 0] < 500 < left[4, 0]
    np.testing.assert_allclose(right[9:13, 1], left[9:13, 1])


def test_synthetic_hand_inherits_arm_confidence_and_skips_degenerate_arms():
    assert (synthetic_hand(arm(conf=0.3).body, "r")[:, 2] == 0.3).all()
    assert not synthetic_hand(arm(wrist=(500, 500)).body, "r").any()


def test_hands_are_drawn_only_when_requested():
    s = arm()
    s.body[[3, 4, 6, 7], 2] = 0.0  # hide the arms; only hands may draw
    assert not render_pose(s).any()
    hand_only = arm()
    without, with_hands = render_pose(hand_only), render_pose(hand_only, hands=True)
    assert not without[640:680].any() and with_hands[640:680].any()
    meta = to_humanapi_meta(hand_only, hands=True)
    assert meta["keypoints_right_hand"][:, :2].max() <= 1


def test_render_draws_near_joints():
    s = skel()
    img = render_pose(s)
    assert img.shape == (1080, 1080, 3) and img.dtype == np.uint8
    for x, y, _ in s.body:
        x, y = int(x), int(y)
        assert img[y - 6:y + 7, x - 6:x + 7].any(), (x, y)


def test_render_scales_to_requested_size():
    s = skel()
    s.body[0] = (540, 540, 1.0)
    img = render_pose(s, size=(512, 512))
    assert img.shape == (512, 512, 3)
    assert img[250:262, 250:262].any()


def test_zero_conf_joints_not_drawn():
    assert not render_pose(skel(conf=0.0)).any()


def test_render_offscreen_joints():
    s = skel()
    s.body[:10, :2] = (-200, 1300)
    img = render_pose(s, size=(720, 720))
    assert img.shape == (720, 720, 3)


def test_write_pose_video_frame_count(tmp_path):
    path = tmp_path / "pose.mp4"
    write_pose_video([skel() for _ in range(5)], path, fps=16)
    with av.open(str(path)) as c:
        assert sum(1 for _ in c.decode(video=0)) == 5
