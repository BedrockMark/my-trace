from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from train import replay


def test_render_length_is_4n_plus_1_and_at_least_5():
    assert [replay.render_length(n) for n in (1, 2, 5, 6, 9, 24, 49)] == [5, 5, 5, 9, 9, 25, 49]


def test_pad_inputs_holds_the_last_frame():
    inputs = {"prompt": "p", "animate_pose_video": [1, 2], "animate_face_video": [3, 4]}
    padded = replay.pad_inputs(inputs, 2)
    assert padded["animate_pose_video"] == [1, 2, 2, 2, 2] and padded["animate_face_video"] == [3, 4, 4, 4, 4]
    assert inputs["animate_pose_video"] == [1, 2]


def drawing(name, sequence, face):
    return SimpleNamespace(name=name, row=SimpleNamespace(sequence_id=sequence),
                           face=SimpleNamespace(is_file=lambda: face, name=name))


def test_split_by_shot_keeps_source_order():
    a, b = drawing("a", "v/s1", True), drawing("b", "v/s2", True)
    assert replay.split_by_shot([a, a, b, b, b]) == [("v/s1", [a, a]), ("v/s2", [b, b, b])]


def test_nearest_face_prefers_the_closest_earlier_drawing_on_ties():
    shot = [drawing("a", "s", True), drawing("b", "s", False), drawing("c", "s", True)]
    assert replay.nearest_face(shot, 1) == 0
    assert replay.nearest_face([drawing("x", "s", False)], 0) is None


def sketch(offset=0):
    image = Image.new("RGB", (512, 512), (235, 235, 230))
    ImageDraw.Draw(image).ellipse((150 + offset, 150, 350 + offset, 350), outline=(60, 60, 60), width=4)
    return image


def test_line_f_score_matches_identical_drawings_and_drops_for_moved_ones():
    assert replay.line_f_score(sketch(), sketch()) > 0.99
    assert replay.line_f_score(sketch(60), sketch()) < 0.5
    assert replay.line_f_score(Image.new("RGB", (512, 512), "white"), sketch()) == 0.0
    assert not replay.line_mask(Image.new("RGB", (512, 512), "white")).any()
    assert isinstance(replay.line_mask(sketch()), np.ndarray)
