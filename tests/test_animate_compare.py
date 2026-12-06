from PIL import Image
import pytest

from train.animate_compare import comparison_frames


def test_comparison_keeps_pose_reference_base_and_adapter_in_order():
    panels = [[Image.new("RGB", (384, 384), color)] for color in ("red", "green", "blue", "white")]
    frame, = comparison_frames(*panels, reference_label="Target")
    assert [frame.getpixel((x, 200)) for x in (192, 576, 960, 1344)] == [
        (255, 0, 0), (0, 128, 0), (0, 0, 255), (255, 255, 255)]


def test_comparison_rejects_missing_generated_frame():
    frames = [Image.new("RGB", (384, 384))]
    with pytest.raises(ValueError, match="frame count"):
        list(comparison_frames(frames, frames, frames, [], reference_label="Target"))
