from pathlib import Path

import av
import cv2
import numpy as np
import yaml

from pipeline.prep.manifest import (
    build,
    drop_reason,
    read_manifest,
    report,
    shot_from_bbox,
    write_manifest,
)

SIZE = 256


def frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((SIZE, SIZE), 235, np.uint8)
    for _ in range(6):
        p1 = tuple(int(v) for v in rng.integers(100, 180, 2))
        p2 = tuple(int(v) for v in rng.integers(100, 180, 2))
        cv2.line(img, p1, p2, 120, 3)
    return img


def write_video(frames: list[np.ndarray], path: Path, fps: int) -> None:
    with av.open(str(path), "w") as c:
        s = c.add_stream("ffv1", rate=fps)
        s.width, s.height, s.pix_fmt = SIZE, SIZE, "gray"
        for f in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(f, format="gray")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def make_project(tmp_path: Path, end_card_start_s=None) -> tuple[Path, Path]:
    """Video of 3 drawings (A, B, A again), each held 4 frames at 4 fps -> starts at 0, 1, 2 s."""
    a, b = frame(1), frame(2)
    vid = tmp_path / "v1.mkv"
    write_video([a] * 4 + [b] * 4 + [a] * 4, vid, 4)
    vy = tmp_path / "videos.yaml"
    vy.write_text(yaml.safe_dump([{
        "id": "v1", "file": str(vid), "character": "cat_ear", "status": "train",
        "end_card_start_s": end_card_start_s,
    }]))
    return vy, tmp_path / "data"


def test_build_writes_rows_images_and_duplicates(tmp_path):
    vy, out = make_project(tmp_path)
    rows = build(vy, out)
    assert [r.id for r in rows] == ["v1/0000", "v1/0001", "v1/0002"]
    assert [r.start_frame for r in rows] == [0, 4, 8]
    assert rows[2].duplicate_of == "v1/0000"
    assert all(Path(r.image_path).exists() for r in rows)
    assert all(r.status == "train" and r.character == "cat_ear" for r in rows)
    assert read_manifest(out / "manifest.jsonl") == rows


def test_end_card_rows_dropped(tmp_path):
    vy, out = make_project(tmp_path, end_card_start_s=2.0)
    rows = build(vy, out)
    assert [(r.status, r.drop_reason) for r in rows] == [
        ("train", None), ("train", None), ("dropped", "end_card")]


def test_text_over_figure_dropped():
    assert drop_reason(black=False, t=1.0, end_card_start_s=None, overlap=0.2) == "text_over_figure"
    assert drop_reason(black=False, t=1.0, end_card_start_s=None, overlap=0.1) is None
    assert drop_reason(black=True, t=1.0, end_card_start_s=None, overlap=0.0) == "black_card"
    assert drop_reason(black=False, t=5.0, end_card_start_s=5.0, overlap=0.0) == "end_card"


def test_shot_classification_thresholds():
    W = H = 1000
    assert shot_from_bbox((400, 300, 600, 600), W, H) == "full"             # r = 0.3
    assert shot_from_bbox((300, 200, 700, 800), W, H) == "medium"           # r = 0.6
    assert shot_from_bbox((200, 50, 800, 950), W, H) == "close_up"          # r = 0.9
    assert shot_from_bbox((0, 500, 1000, 1000), W, H) == "close_up"         # 3 edges, r = 0.5
    assert shot_from_bbox((0, 0, 1000, 1000), W, H) == "extreme_close_up"   # all 4 edges
    assert shot_from_bbox(None, W, H) == "full"


def test_rebuild_preserves_review_fields(tmp_path):
    vy, out = make_project(tmp_path)
    rows = build(vy, out)
    rows[1].caption = "standing, waving"
    rows[1].expression = "happy_closed_eyes"
    rows[1].shot, rows[1].shot_source = "close_up", "review"
    rows[0].caption = "sitting"
    write_manifest(rows, out / "manifest.jsonl")

    again = {r.id: r for r in build(vy, out)}
    assert again["v1/0001"].caption == "standing, waving"
    assert again["v1/0001"].expression == "happy_closed_eyes"
    assert (again["v1/0001"].shot, again["v1/0001"].shot_source) == ("close_up", "review")
    assert again["v1/0000"].caption == "sitting"
    assert again["v1/0000"].shot_source == "auto"


def test_report_counts_by_character_status_shot(tmp_path):
    vy, out = make_project(tmp_path, end_card_start_s=2.0)
    md = report(build(vy, out))
    assert "| cat_ear | train | full | 2 |" in md
    assert "| cat_ear | dropped | full | 1 |" in md
    assert "train drawings (non-duplicate): 2" in md
