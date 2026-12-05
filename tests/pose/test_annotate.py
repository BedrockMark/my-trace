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


def test_propagate_warps_neighbour_points(tmp_path):
    from pipeline.pose.annotate import propagate
    rng = np.random.default_rng(0)
    a = np.full((1080, 1080), 235, np.uint8)
    for _ in range(30):
        p1 = tuple(int(v) for v in rng.integers(250, 850, 2))
        p2 = tuple(int(v) for v in rng.integers(250, 850, 2))
        cv2.line(a, p1, p2, 120, 4)
    b = cv2.warpAffine(a, np.float32([[1, 0, 30], [0, 1, 10]]), (1080, 1080), borderValue=235)
    pa, pb = tmp_path / "a.png", tmp_path / "b.png"
    cv2.imwrite(str(pa), a)
    cv2.imwrite(str(pb), b)
    m = tmp_path / "manifest.jsonl"
    write_manifest([row(0, str(pa)), row(1, str(pb))], m)
    body = np.zeros((20, 3))
    body[1] = (500, 500, 1.0)
    src = Skeleton("v/0000", 1080, 1080, body, {"tail_tip": (600.0, 700.0, 1.0), "tail_mid": (0.0, 0.0, 0.0)}, "corrected")
    p = skeleton_path(tmp_path / "sk", "v/0000")
    p.parent.mkdir(parents=True)
    p.write_text(src.to_json())
    corr = tmp_path / "c.json"
    corr.write_text("{}")

    propagate("v/0000", "v/0001", m, tmp_path / "sk", corr)
    entry = json.loads(corr.read_text())["v/0001"]
    assert np.allclose(entry["set"]["neck"], (530, 510), atol=3)
    assert np.allclose(entry["set"]["tail_tip"], (630, 710), atol=3)
    assert "nose" in entry["hide"] and "tail_mid" in entry["hide"]
