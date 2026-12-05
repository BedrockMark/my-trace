import numpy as np

from pipeline.pose.consistency import find_issues
from pipeline.pose.schema import BODY20_NAMES, Skeleton
from pipeline.prep.manifest import ManifestRow

J = {n: i for i, n in enumerate(BODY20_NAMES)}


def row(i: int, seq="v/s000") -> ManifestRow:
    return ManifestRow(f"v/{i:04d}", "v", i, i * 3, 3, 30.0, "x.png", "cat_ear", "train", None, None,
                       "full", "auto", seq)


def front(i: int, dx=0.0, **override) -> Skeleton:
    """A frontal chibi: head around (500,400), body below; facing viewer (r_* on image left)."""
    pts = {
        "nose": (500, 420), "neck": (500, 480), "r_eye": (470, 400), "l_eye": (530, 400),
        "r_ear": (440, 410), "l_ear": (560, 410), "r_shoulder": (460, 500), "l_shoulder": (540, 500),
        "r_elbow": (440, 560), "l_elbow": (560, 560), "r_wrist": (440, 610), "l_wrist": (560, 610),
        "r_hip": (470, 620), "l_hip": (530, 620), "r_knee": (470, 680), "l_knee": (530, 680),
        "r_ankle": (470, 730), "l_ankle": (530, 730), "r_toe": (460, 745), "l_toe": (540, 745),
    }
    pts.update(override)
    body = np.zeros((20, 3))
    for n, (x, y) in pts.items():
        body[J[n]] = (x + dx, y, 1.0)
    ext = {"ear_tip_r": (430 + dx, 320, 1.0), "ear_tip_l": (570 + dx, 320, 1.0)}
    return Skeleton(f"v/{i:04d}", 1080, 1080, body, ext, "corrected")


def kinds(issues, drawing_id):
    return sorted({k for d, k, _ in issues if d == drawing_id})


def test_clean_sequence_has_no_issues():
    rows = [row(0), row(1)]
    assert find_issues(rows, {"v/0000": front(0), "v/0001": front(1, dx=40)}) == []


def test_lr_reversed_shoulders_flagged():
    s = front(0, r_shoulder=(540, 500), l_shoulder=(460, 500))
    assert kinds(find_issues([row(0)], {"v/0000": s}), "v/0000") == ["lr_order"]


def test_neck_far_from_head_flagged():
    s = front(0, neck=(800, 600))
    assert "neck_head" in kinds(find_issues([row(0)], {"v/0000": s}), "v/0000")


def test_temporal_jump_flagged_but_global_motion_not():
    rows = [row(0), row(1), row(2)]
    skels = {"v/0000": front(0), "v/0001": front(1, dx=60), "v/0002": front(2, dx=60, r_wrist=(200, 900))}
    issues = find_issues(rows, skels)
    assert kinds(issues, "v/0001") == []
    assert kinds(issues, "v/0002") == ["jump"]
    assert any("r_wrist" in msg for d, k, msg in issues if k == "jump")


def test_no_jump_check_across_sequences():
    rows = [row(0), row(1, seq="v/s001")]
    skels = {"v/0000": front(0), "v/0001": front(1, r_wrist=(200, 900))}
    assert kinds(find_issues(rows, skels), "v/0001") == []
