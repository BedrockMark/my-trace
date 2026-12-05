"""Checks run by Blender against a freshly built .blend."""

import math
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rig.pose_library import POSES, key_camera, key_pose
from rig.project import capture


def run_preset(name):
    return capture(bpy.context.scene, bpy.data.objects["CatEarGirl"], 17, 16, POSES[name])


for name in POSES:
    motion = run_preset(name)
    frames = motion["frames"]
    assert len(frames) == 17, name
    assert all(any(p[2] for p in frame["body"].values()) for frame in frames), name
    assert all(math.isfinite(value) for frame in frames
               for point in frame["body"].values() for value in point), name

stand = run_preset("stand")["frames"][0]
close = run_preset("close_up")["frames"]
assert stand["body"]["l_ankle"][2] == 1
tail_base = stand["extended"]["tail_base"]
assert tail_base[2] == 1 and 150 < tail_base[0] - stand["body"]["neck"][0] < 180
assert tail_base[0] < stand["extended"]["tail_mid"][0] < stand["extended"]["tail_tip"][0]
assert close[0]["body"]["l_ankle"][2] == 0
assert close[0]["body"]["nose"][2] == 1
assert all(400 < frame["body"]["nose"][1] < 730 for frame in close)
assert all(frame["extended"][tip][2] == 1 for frame in close for tip in ("ear_tip_r", "ear_tip_l"))
assert close[0]["camera"]["ortho_scale"] != close[-1]["camera"]["ortho_scale"]
assert close[1]["velocity"]["l_ankle"] is None
jump = run_preset("jump")["frames"]
assert min(f["body"]["nose"][1] for f in jump) < jump[0]["body"]["nose"][1] - 50


def orbit(rig, scene, frames):
    key_pose(rig, scene, 1)
    for frame, position in ((1, (0, -6, 1.25)), (9, (6, 0, 1.25)), (17, (0, 6, 1.25))):
        key_camera(scene, frame, position=position)


orbit_frames = capture(bpy.context.scene, bpy.data.objects["CatEarGirl"], 17, 16, orbit)["frames"]
front, side, back = [orbit_frames[index]["body"] for index in (0, 8, 16)]
assert front["r_eye"][2] == front["l_eye"][2] == 1
assert side["r_eye"][2] == 0 < side["l_eye"][2]
assert back["nose"][2] == back["r_eye"][2] == back["l_eye"][2] == 0
assert abs(orbit_frames[8]["velocity"]["l_wrist"][0]) > 10
print("Blender pose library and projection checks passed")
