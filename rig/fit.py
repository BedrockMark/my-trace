"""Fit the rig's frontal proportions to reviewed standing tracings."""

import argparse
import json
from pathlib import Path
from statistics import median

from pipeline.env import PROJECT_ROOT
from pipeline.pose.schema import BODY20_NAMES, EXTENDED_NAMES, Skeleton

FIT_IDS = tuple(f"40931624627/{index:04d}" for index in (10, 11, 12, 16, 17, 18))
FIT_HEIGHT = 2.4
TOE_HEIGHT = 0.04
BODY_PAIRS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "eye", "ear", "toe")


def normalized_points(sample):
    if sample.status not in ("verified", "corrected"):
        raise ValueError(f"{sample.drawing_id}: fit needs a reviewed skeleton")
    points = dict(zip(BODY20_NAMES, sample.body, strict=True)) | sample.extended
    for name in (*BODY20_NAMES, *EXTENDED_NAMES):
        if name not in points or points[name][2] <= 0.5:
            raise ValueError(f"{sample.drawing_id}: missing visible fit point {name}")
    ground = (points["l_toe"][1] + points["r_toe"][1]) / 2
    top = (points["ear_tip_l"][1] + points["ear_tip_r"][1]) / 2
    if ground <= top:
        raise ValueError(f"{sample.drawing_id}: expected an upright pose")
    center = (points["l_hip"][0] + points["r_hip"][0]) / 2
    scale = FIT_HEIGHT / (ground - top)
    return {name: ((x - center) * scale, (ground - y) * scale + TOE_HEIGHT)
            for name, (x, y, _) in points.items()}


def fit_profile(samples: list[Skeleton]) -> dict:
    if not samples:
        raise ValueError("At least one reviewed standing skeleton is required")
    normalized = [normalized_points(sample) for sample in samples]
    points = {name: [median(frame[name][axis] for frame in normalized) for axis in range(2)]
              for name in normalized[0]}

    for left, right in [(f"l_{joint}", f"r_{joint}") for joint in BODY_PAIRS] + [
        ("ear_tip_l", "ear_tip_r"), ("hair_tip_l", "hair_tip_r"),
    ]:
        half_width = abs(points[left][0] - points[right][0]) / 2
        height = (points[left][1] + points[right][1]) / 2
        points[left], points[right] = [half_width, height], [-half_width, height]
    for name in ("nose", "neck"):
        points[name][0] = 0.0
    return {
        "height": FIT_HEIGHT,
        "sources": [sample.drawing_id for sample in samples],
        "body": {name: [round(v, 5) for v in points[name]] for name in BODY20_NAMES},
        "extended": {name: [round(v, 5) for v in points[name]] for name in EXTENDED_NAMES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skeletons", type=Path, default=PROJECT_ROOT / "data/skeletons")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "rig/proportions.json")
    args = parser.parse_args()
    samples = [Skeleton.from_json((args.skeletons / f"{drawing_id}.json").read_text(encoding="utf-8"))
               for drawing_id in FIT_IDS]
    args.out.write_text(json.dumps(fit_profile(samples), indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
