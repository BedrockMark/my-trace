import json
from pathlib import Path
import subprocess
import sys

import av
import numpy as np
from PIL import Image
import pytest

from pipeline.env import PROJECT_ROOT, require
from pipeline.pose.schema import BODY20_NAMES, EXTENDED_NAMES


@pytest.fixture(scope="module")
def blender():
    try:
        path = Path(require("BLENDER"))
    except (FileNotFoundError, KeyError):
        pytest.skip("Set BLENDER in .env to run the headless Blender checks")
    if not path.is_file():
        pytest.skip(f"Blender unavailable at {path}")
    return path


@pytest.fixture
def dataset(tmp_path):
    data = tmp_path / "data"
    rows = []
    for video, index, expression, color, shot in [
        ("40931624627", 17, "neutral", 220, "full"),
        ("40931624627", 23, "shocked", 90, "close_up"),
    ]:
        image = data / "drawings" / video / f"{index:04}.png"
        face = data / "faces" / video / f"{index:04}.png"
        for path, size in ((image, 32), (face, 512)):
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (size, size), color).save(path)
        rows.append(dict(
            id=f"{video}/{index:04}", video_id=video, index=index, start_frame=index,
            hold_frames=4, fps=30, image_path=str(image), character="cat_ear", status="train",
            drop_reason=None, duplicate_of=None, shot=shot, shot_source="review",
            sequence_id="seq", expression=expression,
        ))
    (data / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return data


def shot_command(blender, data, output):
    return [
        sys.executable, "-m", "pipeline.pose.shot", "--blender", str(blender),
        "--data", str(data), "--out", str(output), "--frames", "9", "--size", "256",
    ]


def read_video(path):
    with av.open(str(path)) as container:
        fps = container.streams.video[0].average_rate
        return fps, [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def test_headless_projection_across_pose_library(blender, tmp_path):
    blend = tmp_path / "test-rig.blend"
    options = ["--background", "-t", "2", "--python-exit-code", "1"]
    for command in [
        [str(blender), "--factory-startup", *options, "--python", "rig/build.py",
         "--", "--out", str(blend)],
        [str(blender), str(blend), *options, "--python", "tests/rig/check_projection.py"],
    ]:
        result = subprocess.run(
            command, cwd=PROJECT_ROOT, encoding="utf-8", errors="replace",
            capture_output=True, timeout=60,
        )
        assert result.returncode == 0, result.stderr + result.stdout
    assert "Blender pose library and projection checks passed" in result.stdout


def test_wave_exports_synchronized_wan_inputs(blender, dataset, tmp_path):
    output = tmp_path / "wave"
    result = subprocess.run(
        shot_command(blender, dataset, output) + ["--pose", "wave", "--expression", "shocked"],
        cwd=PROJECT_ROOT, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    with Image.open(output / "src_ref.png") as reference:
        assert reference.format == "PNG"
        assert reference.getpixel((0, 0))[0] == 220
    pose_fps, poses = read_video(output / "src_pose.mp4")
    face_fps, faces = read_video(output / "src_face.mp4")
    assert pose_fps == face_fps == 16
    assert len(poses) == len(faces) == 9
    assert poses[0].shape == (256, 256, 3)
    assert faces[0].shape == (512, 512, 3)
    assert np.max(poses[0][:15, :15]) < 10 < np.max(poses[0])
    assert np.mean(faces[0]) == pytest.approx(90, abs=3)
    motion = json.loads((output / "motion.json").read_text())
    assert (motion["width"], motion["height"]) == (1080, 1080)
    first, second, *_ = motion["frames"]
    assert set(first["body"]) == set(BODY20_NAMES)
    assert set(first["extended"]) == set(EXTENDED_NAMES)
    assert first["body"]["r_shoulder"][0] < first["body"]["l_shoulder"][0]
    assert second["velocity"]["r_wrist"] == pytest.approx(
        [(b - a) * 16 for a, b in zip(first["body"]["r_wrist"][:2],
                                    second["body"]["r_wrist"][:2])], abs=0.02,
    )
    assert any(abs(v) > 10 for v in second["velocity"]["r_wrist"])


@pytest.mark.parametrize(("extra", "error"), [
    (["--expression", "unavailable"], "unavailable"),
    (["--frames", "8"], "4N+1"),
    (["--size", "250"], "multiple of 16"),
    (["--pose", "unknown-pose"], "Blender projection failed"),
])
def test_invalid_shot_leaves_no_partial_bundle(blender, dataset, tmp_path, extra, error):
    output = tmp_path / "output"
    result = subprocess.run(
        shot_command(blender, dataset, output) + ["--pose", "stand", *extra],
        cwd=PROJECT_ROOT, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode != 0
    assert error in result.stderr
    assert not output.exists()
    assert not list(tmp_path.glob(".output-*.tmp"))


def test_existing_bundle_is_preserved(blender, dataset, tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    previous = output / "motion.json"
    previous.write_text("existing")
    result = subprocess.run(
        shot_command(blender, dataset, output) + ["--pose", "stand"],
        cwd=PROJECT_ROOT, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert previous.read_text() == "existing"
