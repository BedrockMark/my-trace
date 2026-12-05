from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.prep.segment import (
    dhash,
    find_duplicates,
    is_black_card,
    segment_frames,
    segment_video,
)

PAPER = 240
REF = Path(__file__).resolve().parents[2] / "reference"


def drawing(seed: int) -> np.ndarray:
    """White 1080² paper with thick grey pencil-like lines."""
    rng = np.random.default_rng(seed)
    img = np.full((1080, 1080), PAPER, np.uint8)
    for _ in range(12):
        p1 = tuple(int(v) for v in rng.integers(0, 1080, 2))
        p2 = tuple(int(v) for v in rng.integers(0, 1080, 2))
        cv2.line(img, p1, p2, 120, int(rng.integers(8, 30)))
    return img


def test_identical_frames_are_one_drawing():
    base = drawing(0)
    out = segment_frames([base.copy() for _ in range(8)], 30.0, "v")
    assert len(out) == 1
    assert out[0].hold_frames == 8
    assert out[0].start_frame == 0
    assert out[0].image.shape == (1080, 1080)


def test_small_local_change_splits():
    base = drawing(0)
    changed = base.copy()
    changed[500:530, 500:530] = 30
    out = segment_frames([base] * 4 + [changed] * 4, 30.0, "v")
    assert [(d.start_frame, d.hold_frames) for d in out] == [(0, 4), (4, 4)]
    assert [d.index for d in out] == [0, 1]


def test_global_brightness_shift_does_not_split():
    base = drawing(0)
    brighter = np.clip(base.astype(int) + 6, 0, 255).astype(np.uint8)
    out = segment_frames([base] * 4 + [brighter] * 4, 30.0, "v")
    assert len(out) == 1
    assert out[0].hold_frames == 8


def test_black_card_detected():
    assert is_black_card(np.zeros((1080, 1080), np.uint8))
    assert not is_black_card(drawing(0))


def test_duplicates_map_to_earliest():
    a, b = drawing(1), drawing(2)
    rng = np.random.default_rng(3)
    a2 = np.clip(a + rng.normal(0, 2, a.shape), 0, 255).astype(np.uint8)
    out = segment_frames([a] * 3 + [b] * 3 + [a2] * 3, 30.0, "v")
    assert len(out) == 3
    assert dhash(a) != 0
    assert find_duplicates(out) == {2: 0}


def test_small_change_is_not_a_duplicate():
    """A blink-sized change keeps the dHash close but is a different drawing."""
    a = drawing(1)
    blink = a.copy()
    blink[500:540, 500:540] = 150
    assert (dhash(a) ^ dhash(blink)).bit_count() <= 6  # precondition: hash alone can't tell
    out = segment_frames([a] * 3 + [blink] * 3, 30.0, "v")
    assert len(out) == 2
    assert find_duplicates(out) == {}


@pytest.mark.slow
@pytest.mark.skipif(not (REF / "43969809945.mp4").exists(), reason="reference/ missing")
def test_reference_counts():
    out = segment_video(REF / "43969809945.mp4", "43969809945")
    dups = find_duplicates(out)
    print(f"drawings={len(out)} duplicates={len(dups)}")
    assert 130 <= len(out) <= 175
    assert len(dups) >= 40
