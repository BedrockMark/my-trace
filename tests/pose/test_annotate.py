import json

import cv2
import numpy as np
import pytest

from pipeline.pose.annotate import apply_review_fields, preview
from pipeline.pose.extract import skeleton_path
from pipeline.pose.schema import Skeleton
from pipeline.prep.manifest import ManifestRow, read_manifest, write_manifest


def row(i, image_path="x.png") -> ManifestRow:
    return ManifestRow(f"v/{i:04d}", "v", i, 0, 3, 30.0, image_path, "cat_ear", "train", None, None,
                       "full", "auto", "v/s000")


def test_apply_review_fields_sets_and_validates(tmp_path):
    m = tmp_path / "manifest.jsonl"
    write_manifest([row(0), row(1)], m)
    f = tmp_path / "fields.json"
    f.write_text(json.dumps({"v/0001": {"caption": "sitting, waving", "expression": "happy_closed_eyes",
                                        "shot": "medium"}}))
    assert apply_review_fields(m, [f]) == 1
    r = {x.id: x for x in read_manifest(m)}["v/0001"]
    assert (r.caption, r.expression, r.shot, r.shot_source) == ("sitting, waving", "happy_closed_eyes", "medium", "review")

    f.write_text(json.dumps({"v/0000": {"expression": "grinning"}}))
    with pytest.raises(ValueError, match="grinning"):
        apply_review_fields(m, [f])
    f.write_text(json.dumps({"v/0009": {"caption": "x"}}))
    with pytest.raises(ValueError, match="v/0009"):
        apply_review_fields(m, [f])


def test_preview_applies_corrections_in_memory(tmp_path):
    img = tmp_path / "d.png"
    cv2.imwrite(str(img), np.full((1080, 1080), 235, np.uint8))
    m = tmp_path / "manifest.jsonl"
    write_manifest([row(0, str(img))], m)
    skels = tmp_path / "sk"
    s = Skeleton("v/0000", 1080, 1080, np.zeros((20, 3)), {}, "needs_manual")
    p = skeleton_path(skels, "v/0000")
    p.parent.mkdir(parents=True)
    p.write_text(s.to_json())
    corr = tmp_path / "c.json"
    corr.write_text(json.dumps({"v/0000": {"set": {"neck": [540, 540], "nose": [540, 400]}}}))

    out = preview("v/0000", m, skels, corr, tmp_path / "prev.png", region=(400, 300, 700, 600), size=600)
    pic = cv2.imread(str(out))
    assert pic.shape[:2] == (600, 600)
    assert Skeleton.from_json(p.read_text()).status == "needs_manual"  # file untouched
    # neck at (540,540) -> region-relative (140,240) * 2 = (280,480): something drawn there
    patch = pic[470:491, 270:291].astype(int)
    assert (np.abs(patch - patch.mean(axis=2, keepdims=True)).max()) > 30  # coloured pixels
