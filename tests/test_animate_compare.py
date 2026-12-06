from PIL import Image
import pytest

from train import animate_compare
from train.animate_compare import close_up_motion, comparison_frames


def test_close_up_motion_keeps_turnarounds_and_finishes_on_first_pose():
    motion = close_up_motion(list(range(9)))
    assert len(motion) == 33
    assert motion[::8] == [0, 8, 0, 8, 0]
    assert all(abs(a - b) == 1 for a, b in zip(motion, motion[1:]))


def test_comparison_keeps_pose_reference_base_and_adapter_in_order():
    panels = [[Image.new("RGB", (384, 384), color)] for color in ("red", "green", "blue", "white")]
    frame, = comparison_frames(*panels, reference_label="Target")
    assert [frame.getpixel((x, 200)) for x in (192, 576, 960, 1344)] == [
        (255, 0, 0), (0, 128, 0), (0, 0, 255), (255, 255, 255)]


def test_comparison_rejects_missing_generated_frame():
    frames = [Image.new("RGB", (384, 384))]
    with pytest.raises(ValueError, match="frame count"):
        list(comparison_frames(frames, frames, frames, [], reference_label="Target"))


def test_generate_drops_a_held_lead_in():
    calls = {}

    def pipe(**kwargs):
        calls.update(kwargs)
        return list(range(kwargs["num_frames"] - 4))

    pose, face = [f"p{i}" for i in range(5)], [f"f{i}" for i in range(5)]
    inputs = {"animate_pose_video": pose, "animate_face_video": face, "prompt": "x"}
    frames = animate_compare.generate(pipe, inputs, 5, seed=0)
    lead = animate_compare.LEAD_IN
    assert frames == list(range(lead, lead + 5))
    assert calls["animate_pose_video"] == ["p0"] * lead + pose
    assert calls["animate_face_video"] == ["f0"] * lead + face
    assert (calls["num_frames"] - 1) % 4 == 0
    assert inputs["animate_pose_video"] == pose
