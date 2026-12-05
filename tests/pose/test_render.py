import av
import numpy as np

from pipeline.pose.render import render_pose, to_humanapi_meta, write_pose_video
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
