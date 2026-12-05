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


def to_humanapi_meta(s: Skeleton) -> dict:
    body = np.array(s.body, dtype=float).copy()
    body[:, 0] /= s.width
    body[:, 1] /= s.height
    return {
        "width": s.width,
        "height": s.height,
        "keypoints_body": body,
        "keypoints_left_hand": np.zeros((21, 3)),
        "keypoints_right_hand": np.zeros((21, 3)),
    }


def render_pose(s: Skeleton, size: tuple[int, int] | None = None) -> np.ndarray:
    """RGB uint8 pose image on black; size is (width, height), default the drawing's size."""
    meta = AAPoseMeta.from_humanapi_meta(to_humanapi_meta(s))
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
) -> None:
    write_rgb_video((render_pose(s, size) for s in skels), path, fps)
