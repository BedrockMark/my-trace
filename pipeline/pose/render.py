"""Render skeletons as Wan2.2-Animate pose images with Wan's own drawing code."""
from __future__ import annotations

from collections.abc import Iterable
from itertools import chain
from pathlib import Path

import av
import numpy as np

from pipeline.pose.schema import Skeleton
from third_party.wan_animate.human_visualization import draw_aapose_by_meta_new
from third_party.wan_animate.pose2d_utils import AAPoseMeta

DRAW_THRESHOLD = 0.5  # Wan default in draw_aapose_by_meta_new
ARM = {"r": (3, 4), "l": (6, 7)}  # body-20 elbow and wrist indices
HAND_LENGTH = 0.6  # synthetic hand length as a fraction of the forearm
# OpenPose hand order: wrist, then thumb, index, middle, ring and pinky with four points each.
# Each finger is (angle in degrees from the forearm direction, distances of its four points
# from the wrist as fractions of the hand length). Angles are for the right hand.
FINGERS = ((48, (0.25, 0.45, 0.6, 0.72)), (18, (0.5, 0.68, 0.82, 0.94)), (5, (0.52, 0.72, 0.87, 1.0)),
           (-8, (0.5, 0.68, 0.82, 0.94)), (-21, (0.45, 0.6, 0.71, 0.8)))


def synthetic_hand(body: np.ndarray, side: str) -> np.ndarray:
    """(21, 3) open-hand keypoints along the elbow-to-wrist direction, in body pixels.

    Drawings and rig shots only carry elbows and wrists, so both get the same template
    hand; Wan's pose encoder was trained on pose images that always include hands.
    """
    elbow, wrist = (body[i] for i in ARM[side])
    forearm = wrist[:2] - elbow[:2]
    length = float(np.hypot(*forearm))
    hand = np.zeros((21, 3))
    if length < 1e-6:
        return hand
    confidence = min(elbow[2], wrist[2])
    mirror = 1 if side == "r" else -1
    hand[0] = (*wrist[:2], confidence)
    for finger, (angle, distances) in enumerate(FINGERS):
        theta = np.radians(angle * mirror)
        direction = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) @ forearm / length
        for joint, distance in enumerate(distances):
            hand[1 + 4 * finger + joint] = (*(wrist[:2] + direction * distance * HAND_LENGTH * length), confidence)
    return hand


def to_humanapi_meta(s: Skeleton, hands: bool = False) -> dict:
    body = np.array(s.body, dtype=float).copy()
    left, right = (synthetic_hand(body, side) if hands else np.zeros((21, 3)) for side in "lr")
    for keypoints in (body, left, right):
        keypoints[:, 0] /= s.width
        keypoints[:, 1] /= s.height
    return {
        "width": s.width,
        "height": s.height,
        "keypoints_body": body,
        "keypoints_left_hand": left,
        "keypoints_right_hand": right,
    }


def render_pose(s: Skeleton, size: tuple[int, int] | None = None, hands: bool = False) -> np.ndarray:
    """RGB uint8 pose image on black; size is (width, height), default the drawing's size."""
    meta = AAPoseMeta.from_humanapi_meta(to_humanapi_meta(s, hands))
    w, h = size or (s.width, s.height)
    if (w, h) != (s.width, s.height):
        meta.resize(w, h)
    canvas = np.zeros((h, w, 3), np.uint8)
    return draw_aapose_by_meta_new(canvas, meta, threshold=DRAW_THRESHOLD, stickwidth_type="v2")


def write_rgb_video(frames: Iterable[np.ndarray], path: Path, fps: int) -> None:
    """Encode an RGB frame iterator as H.264 without buffering the entire clip."""
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError("Cannot encode a video with no frames")
    h, w = first.shape[:2]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        stream = c.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"crf": "12"}
        for f in chain((first,), frames):
            for p in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in stream.encode():
            c.mux(p)


def write_pose_video(
    skels: Iterable[Skeleton], path: Path, fps: int, size: tuple[int, int] | None = None,
    hands: bool = False,
) -> None:
    write_rgb_video((render_pose(s, size, hands) for s in skels), path, fps)
