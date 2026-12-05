"""Split a video of photographed pencil drawings into held drawings.

Algorithm (pinned in plan 1, Task 2):
- each frame -> 128x128 grey, mean shifted to 200 (cancels exposure flicker);
- 16x16 blocks of 8x8 px; a new drawing starts when the max block mean-abs-diff
  against the previous frame exceeds SPLIT_THRESHOLD;
- black card: mean grey < BLACK_MEAN;
- duplicates: 64-bit dHash on a 9x8 resize, Hamming distance <= DUP_HAMMING.

SPLIT_THRESHOLD calibrated on reference/43969809945.mp4 (see test_reference_counts).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import av
import cv2
import numpy as np

SIG_SIZE = 128
BLOCK = 8
SPLIT_THRESHOLD = 6.0
BLACK_MEAN = 30.0
DUP_HAMMING = 6


@dataclass
class Drawing:
    video_id: str
    index: int
    start_frame: int
    hold_frames: int
    fps: float
    image: np.ndarray  # grey uint8, source resolution, middle frame of the hold


def signature(img: np.ndarray) -> np.ndarray:
    """128x128 float grey thumbnail with its mean shifted to 200."""
    small = cv2.resize(img, (SIG_SIZE, SIG_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    return small - small.mean() + 200.0


def block_diff(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Max over 8x8 blocks of the mean absolute difference between two signatures."""
    d = np.abs(sig_a - sig_b)
    n = SIG_SIZE // BLOCK
    return float(d.reshape(n, BLOCK, n, BLOCK).mean(axis=(1, 3)).max())


def is_black_card(img: np.ndarray) -> bool:
    return float(img.mean()) < BLACK_MEAN


def dhash(img: np.ndarray) -> int:
    """64-bit difference hash: 9x8 uint8 resize, bit = left pixel > right pixel."""
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, :-1] > small[:, 1:]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def find_duplicates(drawings: list[Drawing]) -> dict[int, int]:
    """Map each duplicate drawing's index to the earliest drawing it matches.

    dHash (Hamming <= DUP_HAMMING) only nominates candidates: on mostly-white paper
    the 9x8 hash cannot see a blink or mouth change. A candidate is a duplicate only
    if its block diff is <= SPLIT_THRESHOLD, i.e. it would have merged into one hold.
    """
    originals: list[tuple[int, int, np.ndarray]] = []  # (index, hash, signature)
    dups: dict[int, int] = {}
    for d in drawings:
        h, sig = dhash(d.image), signature(d.image)
        match = next(
            (i for i, oh, osig in originals
             if (h ^ oh).bit_count() <= DUP_HAMMING and block_diff(sig, osig) <= SPLIT_THRESHOLD),
            None,
        )
        if match is None:
            originals.append((d.index, h, sig))
        else:
            dups[d.index] = match
    return dups


def segment_frames(frames: Iterable[np.ndarray], fps: float, video_id: str) -> list[Drawing]:
    out: list[Drawing] = []
    hold: list[np.ndarray] = []
    start = 0
    prev_sig = None

    def close() -> None:
        out.append(Drawing(video_id, len(out), start, len(hold), fps, hold[len(hold) // 2]))

    for i, frame in enumerate(frames):
        sig = signature(frame)
        if prev_sig is not None and block_diff(prev_sig, sig) > SPLIT_THRESHOLD:
            close()
            hold, start = [], i
        hold.append(frame)
        prev_sig = sig
    if hold:
        close()
    return out


def iter_gray_frames(path: Path) -> tuple[float, Iterator[np.ndarray]]:
    container = av.open(str(path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate)

    def gen() -> Iterator[np.ndarray]:
        with container:
            for frame in container.decode(stream):
                yield frame.to_ndarray(format="gray")

    return fps, gen()


def segment_video(path: Path, video_id: str) -> list[Drawing]:
    fps, frames = iter_gray_frames(Path(path))
    return segment_frames(frames, fps, video_id)
