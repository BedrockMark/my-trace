import csv
import json

import av
import numpy as np
import pytest
from PIL import Image

from pipeline.pose.schema import BODY20_NAMES, Skeleton
from pipeline.prep import wan_dataset
from pipeline.prep.manifest import ManifestRow, write_manifest


def sample(data, index, sequence, *, duplicate_of=None, crop=True, status="train"):
    drawing = f"video/{index:04}"
    for folder, size in (("drawings", 64), ("faces", 512)):
        if folder == "faces" and not crop:
            continue
        path = data / folder / f"{drawing}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (size, size), (index * 12,) * 3).save(path)
    path = data / "skeletons" / f"{drawing}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(Skeleton(drawing, 64, 64, np.zeros((20, 3)), status="verified").to_json())
    return ManifestRow(drawing, "video", index, index * 3, 3, 24,
                       f"data/drawings/{drawing}.png", "cat_ear", status, None,
                       duplicate_of, "full", "review", sequence, "girl moves")


def decode(path):
    with av.open(str(path)) as video:
        assert video.streams.video[0].average_rate == 16
        return [frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)]


def test_wan_dataset_keeps_holdouts_out_of_training_and_synchronizes_clips(tmp_path):
    data = tmp_path / "data"
    rows = [sample(data, i, "train-a") for i in range(5)]
    rows += [sample(data, i, "held") for i in range(5, 10)]
    rows += [sample(data, 10, "reference")]
    rows += [sample(data, 11, "reference")]
    trace = data / "skeletons" / "video/0011.json"
    skeleton = Skeleton.from_json(trace.read_text())
    skeleton.body[BODY20_NAMES.index("nose")] = (32, 24, 1)
    trace.write_text(skeleton.to_json())
    rows += [sample(data, 12, "reference", duplicate_of=rows[5].id)]
    rows += [sample(data, 13, "reserve", status="reserve")]
    write_manifest(rows, data / "manifest.jsonl")
    out = tmp_path / "bundle"
    wan_dataset.export(data, out, holdouts={"held"}, frames=9, size=64)

    bundle = json.loads((out / "bundle.json").read_text())
    assert bundle["holdouts"] == ["held"]
    assert {item["split"] for item in bundle["clips"]} == {"train", "holdout"}
    for item in bundle["clips"]:
        assert item["reference_id"] not in [row.id for row in rows[5:10]]
        assert item["reference_id"] not in item["frame_ids"]
        assert len(item["frame_ids"]) == 9
        assert item["frame_ids"][0] == item["frame_ids"][1]

    with (out / "train.csv").open(newline="") as stream:
        train, = csv.DictReader(stream)
    assert set(train) == {"video", "animate_pose_video", "animate_face_video", "src_ref", "prompt"}
    assert Image.open(out / train["src_ref"]).size == (64, 64)
    target = decode(out / train["video"])
    face = decode(out / train["animate_face_video"])
    pose = decode(out / train["animate_pose_video"])
    assert len(target) == len(face) == len(pose) == 9
    assert pose[0].shape == (64, 64, 3)
    assert face[0].shape == (512, 512, 3)
    assert np.allclose([frame.mean() for frame in target], [frame.mean() for frame in face], atol=2)
    assert next(item for item in bundle["clips"] if item["split"] == "train")["reference_id"] == rows[11].id


def test_wan_dataset_does_not_bridge_a_missing_face(tmp_path):
    data = tmp_path / "data"
    rows = [sample(data, i, "train-a", crop=i != 2) for i in range(5)]
    rows += [sample(data, 5, "reference")]
    write_manifest(rows, data / "manifest.jsonl")
    out = tmp_path / "bundle"
    with pytest.raises(ValueError, match="No training clips"):
        wan_dataset.export(data, out, holdouts=set(), frames=9, size=64)
    assert not out.exists()
