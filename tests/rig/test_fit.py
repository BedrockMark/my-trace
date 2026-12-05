from copy import deepcopy

import numpy as np
import pytest

from pipeline.pose.schema import BODY20_NAMES, Skeleton


def standing_sample():
    pair_heights = {
        "shoulder": 60, "elbow": 70, "wrist": 80, "hip": 85, "knee": 90,
        "ankle": 96, "toe": 100, "eye": 30, "ear": 35,
    }
    body = {"nose": (51, 38, 1), "neck": (51, 55, 1)}
    for joint, y in pair_heights.items():
        body[f"l_{joint}"] = (61, y + 2, 1)
        body[f"r_{joint}"] = (41, y - 2, 1)
    extended = {
        "ear_tip_l": (65, 0, 1), "ear_tip_r": (37, 0, 1),
        "hair_tip_l": (66, 82, 1), "hair_tip_r": (36, 82, 1),
        "tail_base": (65, 80, 1), "tail_mid": (70, 75, 1), "tail_tip": (75, 70, 1),
    }
    return Skeleton("fit", 110, 110, np.array([body[name] for name in BODY20_NAMES], float),
                    extended, status="corrected")


def test_fit_normalizes_scale_and_symmetrizes_stance():
    from rig.fit import fit_profile

    sample = standing_sample()
    scaled = deepcopy(sample)
    scaled.body[:, :2] = scaled.body[:, :2] * 2 + 5
    scaled.extended = {name: (x * 2 + 5, y * 2 + 5, c)
                       for name, (x, y, c) in sample.extended.items()}
    profile = fit_profile([sample, scaled])
    assert profile["height"] == 2.4
    assert profile["body"]["l_shoulder"] == pytest.approx([0.24, 1.0])
    assert profile["body"]["r_shoulder"] == pytest.approx([-0.24, 1.0])
    assert profile["extended"]["ear_tip_l"] == pytest.approx([0.336, 2.44])


def test_fit_rejects_occluded_measurements():
    from rig.fit import fit_profile

    sample = standing_sample()
    sample.extended["ear_tip_l"] = (0, 0, 0)
    with pytest.raises(ValueError, match="ear_tip_l"):
        fit_profile([sample])
