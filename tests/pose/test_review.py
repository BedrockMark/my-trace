import json

import cv2
import numpy as np
import pytest

from pipeline.pose.extract import skeleton_path
from pipeline.pose.review import apply_corrections, make_sheet
from pipeline.pose.schema import Skeleton
from pipeline.prep.manifest import ManifestRow


def save_skel(skels_dir, drawing_id="v/0000") -> Skeleton:
    body = np.full((20, 3), 0.9)
    body[:, :2] = 100.0
    s = Skeleton(drawing_id, 1080, 1080, body, {}, "auto")
    p = skeleton_path(skels_dir, drawing_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s.to_json())
    return s


def load(skels_dir, drawing_id="v/0000") -> Skeleton:
    return Skeleton.from_json(skeleton_path(skels_dir, drawing_id).read_text())


def write_corr(tmp_path, data) -> object:
    p = tmp_path / "corr.json"
    p.write_text(json.dumps(data))
    return p


def test_apply_sets_and_hides(tmp_path):
    skels = tmp_path / "sk"
    save_skel(skels)
    corr = write_corr(tmp_path, {"v/0000": {
        "set": {"neck": [500, 400], "ear_tip_l": [450, 100]},
        "hide": ["l_wrist"],
        "extended": {"tail_tip": [700, 900]},
        "status": "corrected",
    }})
    assert apply_corrections(skels, corr) == 1
    s = load(skels)
    assert tuple(s.body[1]) == (500, 400, 1.0)
    assert s.body[7, 2] == 0.0
    assert s.extended["tail_tip"] == (700.0, 900.0, 1.0)
    assert s.extended["ear_tip_l"] == (450.0, 100.0, 1.0)
    assert s.status == "corrected"


def test_apply_unknown_joint_raises(tmp_path):
    skels = tmp_path / "sk"
    save_skel(skels)
    corr = write_corr(tmp_path, {"v/0000": {"set": {"left_paw": [1, 2]}}})
    with pytest.raises(ValueError, match="left_paw"):
        apply_corrections(skels, corr)


def test_apply_is_idempotent(tmp_path):
    skels = tmp_path / "sk"
    save_skel(skels)
    corr = write_corr(tmp_path, {"v/0000": {"set": {"nose": [10, 20]}, "status": "verified"}})
    assert apply_corrections(skels, corr) == 1
    assert apply_corrections(skels, corr) == 0


def row(i: int, image_path: str) -> ManifestRow:
    return ManifestRow(f"v/{i:04d}", "v", i, i * 3, 3, 30.0, image_path, "cat_ear", "train",
                       None, None, "full", "auto", "v/s000")


def test_make_sheet_paginates(tmp_path):
    img = tmp_path / "d.png"
    cv2.imwrite(str(img), np.full((1080, 1080), 235, np.uint8))
    skels = {}
    for i in range(25):
        s = save_skel(tmp_path / "sk", f"v/{i:04d}")
        skels[s.drawing_id] = s
    skels["v/0003"].extended["tail_tip"] = (500.0, 500.0, 1.0)
    pages = make_sheet([row(i, str(img)) for i in range(25)], skels, tmp_path / "review", per_page=12)
    assert [p.name for p in pages] == ["v_00.png", "v_01.png", "v_02.png"]
    assert all(p.exists() for p in pages)


def test_hide_extended_marks_reviewed_not_visible(tmp_path):
    skels = tmp_path / "sk"
    save_skel(skels)
    corr = write_corr(tmp_path, {"v/0000": {"hide": ["tail_tip"], "status": "verified"}})
    apply_corrections(skels, corr)
    assert load(skels).extended["tail_tip"] == (0.0, 0.0, 0.0)
