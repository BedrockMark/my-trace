"""2D skeleton record: Wan2.2-Animate body-20 (pixels) plus extended cat-ear points."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

BODY20_NAMES = (
    "nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
    "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle",
    "r_eye", "l_eye", "r_ear", "l_ear", "l_toe", "r_toe",
)
EXTENDED_NAMES = ("ear_tip_l", "ear_tip_r", "tail_base", "tail_mid", "tail_tip", "hair_tip_l", "hair_tip_r")
STATUSES = ("auto", "needs_manual", "corrected", "verified")


@dataclass
class Skeleton:
    drawing_id: str
    width: int
    height: int
    body: np.ndarray  # (20, 3): x, y, conf in source pixels
    extended: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    status: str = "auto"

    def to_json(self) -> str:
        return json.dumps({
            "drawing_id": self.drawing_id,
            "width": self.width,
            "height": self.height,
            "status": self.status,
            "body": {n: [round(float(v), 2) for v in row] for n, row in zip(BODY20_NAMES, self.body)},
            "extended": {k: [float(v) for v in xyc] for k, xyc in self.extended.items()},
        }, indent=1)

    @classmethod
    def from_json(cls, text: str) -> "Skeleton":
        d = json.loads(text)
        body = np.array([d["body"][n] for n in BODY20_NAMES], dtype=float)
        ext = {k: tuple(float(x) for x in v) for k, v in d.get("extended", {}).items()}
        return cls(d["drawing_id"], int(d["width"]), int(d["height"]), body, ext, d["status"])
