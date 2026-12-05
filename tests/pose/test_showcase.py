import cv2
import numpy as np

from pipeline.pose.extract import skeleton_path
from pipeline.pose.schema import Skeleton
from pipeline.pose.showcase import LABEL_H, make_showcase, pick_frames
from pipeline.prep.manifest import ManifestRow, write_manifest


def rows_and_data(tmp_path, n=20):
    img = tmp_path / "d.png"
    pic = np.full((1080, 1080), 235, np.uint8)
    cv2.circle(pic, (540, 600), 150, 120, 4)
    cv2.imwrite(str(img), pic)
    rows = []
    for i in range(n):
        dup = "v/0000" if i == 5 else None
        status, reason = ("dropped", "end_card") if i >= n - 2 else ("train", None)
        rows.append(ManifestRow(f"v/{i:04d}", "v", i, i * 3, 3, 30.0, str(img), "cat_ear", status, reason,
                                dup, "full", "auto", "v/s000", f"pose {i}", "neutral"))
        if dup is None:
            body = np.zeros((20, 3))
            body[1] = (540, 500, 1.0)
            body[0] = (540, 420, 1.0)
            s = Skeleton(rows[-1].id, 1080, 1080, body, {"tail_tip": (700.0, 700.0, 1.0)}, "verified")
            p = skeleton_path(tmp_path / "sk", s.drawing_id)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(s.to_json())
    m = tmp_path / "manifest.jsonl"
    write_manifest(rows, m)
    return rows, m


def test_pick_frames_spans_video_skips_dropped(tmp_path):
    rows, _ = rows_and_data(tmp_path)
    picked = pick_frames(rows, 4)
    assert len(picked) == 4
    assert picked[0].id == "v/0000" and picked[-1].id == "v/0017"
    assert all(r.status != "dropped" for r in picked)


def test_make_showcase_is_4x4_grid(tmp_path):
    _, m = rows_and_data(tmp_path)
    out = make_showcase("v", m, tmp_path / "sk", tmp_path / "show.png", n=16, cols=4, cell=200)
    img = cv2.imread(str(out))
    assert img.shape[:2] == (4 * (200 + LABEL_H), 4 * 200)


def test_label_text_uses_original_fields_for_replays(tmp_path):
    from pipeline.pose.showcase import label_text
    rows, _ = rows_and_data(tmp_path)
    by_id = {r.id: r for r in rows}
    assert "pose 0" in label_text(by_id["v/0005"], by_id["v/0000"])
    assert "(=0000)" in label_text(by_id["v/0005"], by_id["v/0000"])
