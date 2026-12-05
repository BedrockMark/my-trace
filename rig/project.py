"""Sample Blender's evaluated camera and rig into Wan body-20 pixel coordinates."""

import argparse
import json
from pathlib import Path
import runpy
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.pose.schema import BODY20_NAMES, EXTENDED_NAMES
from rig.build import RIG_NAME
from rig.pose_library import POSES, key_camera

SIZE = 1080
FACE_NORMALS = {
    "nose": (0, -1, 0),
    "l_eye": (0.45, -1, 0), "r_eye": (-0.45, -1, 0),
    "l_ear": (1, -0.28, 0), "r_ear": (-1, -0.28, 0),
}


def pixels(scene, camera, rig, bindings):
    head_orientation = (rig.matrix_world @ rig.pose.bones["head"].matrix
                        @ rig.data.bones["head"].matrix_local.inverted()).to_quaternion()
    points = {}
    for name, binding in bindings.items():
        world = rig.matrix_world @ rig.pose.bones[binding["bone"]].matrix @ binding["local"]
        ndc = world_to_camera_view(scene, camera, world)
        visible = (0 <= ndc.x < 1 and 0 < ndc.y <= 1 and
                   camera.data.clip_start <= ndc.z <= camera.data.clip_end)
        if visible and name in FACE_NORMALS:
            direction = (camera.matrix_world.to_quaternion() @ Vector((0, 0, 1))
                         if camera.data.type == "ORTHO" else camera.matrix_world.translation - world)
            visible = (head_orientation @ Vector(FACE_NORMALS[name])).dot(direction) > 1e-6
        points[name] = (ndc.x * SIZE, (1 - ndc.y) * SIZE, int(visible))
    return points


def frame_velocity(current, previous, fps):
    velocities = {}
    for name, (x, y, visible) in current.items():
        old_x, old_y, old_visible = previous[name]
        velocities[name] = ([round((x - old_x) * fps, 4), round((y - old_y) * fps, 4)]
                            if visible and old_visible else None)
    return velocities


def capture(scene, rig, frames, fps, animate):
    """Apply a shot's keyframes, then sample camera and joint positions at each frame."""
    rig.animation_data_clear()
    scene.camera.animation_data_clear()
    scene.camera.data.animation_data_clear()
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.fps, scene.render.fps_base = fps, 1.0
    camera_data = scene.camera.data
    camera_data.shift_x = camera_data.shift_y = 0
    key_camera(scene, 1)
    animate(rig, scene, frames)
    bindings = json.loads(rig["landmarks"])
    for binding in bindings.values():
        binding["local"] = Vector(binding["local"])

    result = []
    previous = None
    for frame in range(1, frames + 1):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        camera = scene.camera.evaluated_get(graph)
        points = pixels(scene, camera, rig.evaluated_get(graph), bindings)
        rounded = {name: [round(x, 4), round(y, 4), visible]
                   for name, (x, y, visible) in points.items()}
        result.append({
            "frame": frame,
            "time_seconds": (frame - 1) / fps,
            "camera": {
                "type": camera.data.type,
                "matrix_world": [list(row) for row in camera.matrix_world],
                "projection_matrix": [list(row) for row in camera.calc_matrix_camera(
                    graph, x=SIZE, y=SIZE,
                )],
                "ortho_scale": camera.data.ortho_scale if camera.data.type == "ORTHO" else None,
            },
            "body": {name: rounded[name] for name in BODY20_NAMES},
            "extended": {name: rounded[name] for name in EXTENDED_NAMES},
            "velocity": frame_velocity(points, previous if previous is not None else points, fps),
        })
        previous = points
    return {"fps": fps, "width": SIZE, "height": SIZE, "frames": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pose", choices=POSES)
    source.add_argument("--shot-script", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.frames < 1 or args.fps < 1:
        parser.error("--frames and --fps must be positive")
    if args.shot_script:
        animate = runpy.run_path(str(args.shot_script)).get("animate")
        if not callable(animate):
            parser.error("--shot-script must define animate(rig, scene, frames)")
    else:
        animate = POSES[args.pose]
    motion = capture(bpy.context.scene, bpy.data.objects[RIG_NAME], args.frames, args.fps, animate)
    args.out.write_text(json.dumps(motion, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
