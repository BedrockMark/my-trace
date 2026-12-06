"""Reusable keyframed poses and camera controls for Blender shot scripts."""

from math import radians

import bpy
from mathutils import Euler, Vector

FRONT = (0, -6, 1.25)
TARGET = (0, 0, 1.25)


def key_camera(scene, frame, *, position=FRONT, target=TARGET, scale=3.35):
    """Key an orthographic camera using world-space coordinates."""
    camera = scene.camera
    direction = Vector(target) - Vector(position)
    if direction.length == 0 or scale <= 0:
        raise ValueError("Camera needs a distinct target and positive scale")
    camera.location = position
    camera.rotation_mode = "XYZ"
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler("XYZ", camera.rotation_euler)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = scale
    camera.keyframe_insert(data_path="location", frame=frame)
    camera.keyframe_insert(data_path="rotation_euler", frame=frame)
    camera.data.keyframe_insert(data_path="ortho_scale", frame=frame)


def key_pose(rig, scene, frame, angles=None, *, offset=(0, 0, 0)):
    """Key FK Euler angles in rest-world axes, in degrees, and ground the proxies."""
    angles = angles or {}
    unknown = angles.keys() - rig.pose.bones.keys()
    if unknown:
        raise ValueError(f"Unknown pose bones: {', '.join(sorted(unknown))}")
    scene.frame_set(frame)
    for bone in rig.pose.bones:
        basis = bone.bone.matrix_local.to_quaternion()
        rotation = Euler(tuple(map(radians, angles.get(bone.name, (0, 0, 0)))), "XYZ").to_quaternion()
        bone.rotation_mode = "QUATERNION"
        local = basis.inverted() @ rotation @ basis
        local.make_compatible(bone.rotation_quaternion)
        bone.rotation_quaternion = local
        bone.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    root = rig.pose.bones["root"]
    basis = root.bone.matrix_local.to_quaternion()
    root.location = (0, 0, 0)
    bpy.context.view_layer.update()
    floor = min((child.matrix_world @ vertex.co).z
                for child in rig.children if child.type == "MESH" for vertex in child.data.vertices)
    root.location = basis.inverted() @ (Vector(offset) - Vector((0, 0, floor)))
    root.keyframe_insert(data_path="location", frame=frame)


def at(fraction, frames):
    return 1 + round(fraction * (frames - 1))


def key_motion(rig, scene, frames, keys):
    for fraction, angles, height in keys:
        key_pose(rig, scene, at(fraction, frames), angles, offset=(0, 0, height))


PAWS = {
    "r_upper_arm": (-26, 12, 0), "l_upper_arm": (-26, -12, 0),
    "r_forearm": (-112, -12, 0), "l_forearm": (-112, 12, 0),
}
SEATED = PAWS | {
    "r_thigh": (-89, 7, 0), "l_thigh": (-89, -7, 0),
    "r_shin": (100, 0, 0), "l_shin": (100, 0, 0),
    "r_foot": (-11, 0, 0), "l_foot": (-11, 0, 0),
    "spine": (5, 0, 0), "head": (-5, 0, 0), "tail_1": (13, 0, -17),
}
CROUCH = PAWS | {
    "r_thigh": (-43, 13, 0), "l_thigh": (-43, -13, 0),
    "r_shin": (83, 0, 0), "l_shin": (83, 0, 0),
    "r_foot": (-40, 0, 0), "l_foot": (-40, 0, 0),
    "spine": (14, 0, 0), "head": (-13, 0, 0),
}
PRONE = {
    "root": (83, 0, -27), "head": (-33, 0, -7),
    "r_upper_arm": (-44, 19, 0), "l_upper_arm": (-44, -19, 0),
    "r_forearm": (-69, -16, 0), "l_forearm": (-69, 16, 0),
    "r_shin": (5, 0, 0), "l_shin": (9, 0, 0),
    "tail_1": (0, 0, 13), "tail_2": (-36, 0, 0),
}


def stand(rig, scene, frames):
    key_pose(rig, scene, 1)


def sit(rig, scene, frames):
    key_pose(rig, scene, 1, SEATED)


def lie_flat(rig, scene, frames):
    key_camera(scene, 1, position=(4.1, -4.7, 2.65), target=(0.18, -0.45, 0.55))
    key_pose(rig, scene, 1, PRONE)


def get_up(rig, scene, frames):
    pushing = CROUCH | {
        "root": (32, 0, -17), "spine": (11, 0, 0), "head": (-35, 0, 0),
        "r_upper_arm": (22, 10, 0), "l_upper_arm": (22, -10, 0),
        "r_forearm": (-32, 0, 0), "l_forearm": (-32, 0, 0),
    }
    key_camera(scene, 1, position=(3.1, -5.7, 2.45), target=(0, -0.35, 1.12), scale=3.55)
    key_camera(scene, frames, position=(1.6, -6, 2), target=TARGET, scale=3.55)
    key_motion(rig, scene, frames, [(0, PRONE, 0), (0.35, pushing, 0),
                                   (0.6, CROUCH, 0), (0.9, {}, 0), (1, {}, 0)])


WAVE_OUT, WAVE_IN = (10, 100), (80, 118)  # (forearm, upper-arm) swing angles in degrees


def wave(rig, scene, frames):
    """Three wide swings of the raised right arm, with the head and spine leaning along."""
    for step in range(7):
        elbow, shoulder = WAVE_IN if step % 2 else WAVE_OUT
        sway = (elbow - 45) / 12
        key_pose(rig, scene, at(step / 6, frames), {
            "r_upper_arm": (-12, shoulder, 0), "r_forearm": (-10, elbow, 0),
            "r_hand": (-7, 12, 0), "spine": (0, sway / 2, 0), "head": (0, -7 + sway, 0),
            "tail_2": (0, 0, elbow / 6),
        })


def paws_up(rig, scene, frames):
    key_motion(rig, scene, frames, [(0, {}, 0), (0.55, PAWS, 0), (1, PAWS, 0)])


def jump(rig, scene, frames):
    airborne = {
        "r_upper_arm": (-17, 130, 0), "l_upper_arm": (-17, -130, 0),
        "r_forearm": (-25, 15, 0), "l_forearm": (-25, -15, 0),
        "r_thigh": (-25, 8, 0), "l_thigh": (18, -7, 0),
        "r_shin": (47, 0, 0), "l_shin": (37, 0, 0),
        "head": (-7, 0, 0), "tail_1": (-18, 0, 7),
    }
    key_camera(scene, 1, target=(0, 0, 1.66), scale=3.8)
    key_motion(rig, scene, frames, [(0, {}, 0), (0.22, CROUCH, 0), (0.5, airborne, 0.73),
                                   (0.75, CROUCH, 0), (1, {}, 0)])


def startle(rig, scene, frames):
    startled = PAWS | {
        "head": (-12, -9, 0), "spine": (-6, 0, 0), "tail_1": (0, -30, 15),
        "r_cat_ear": (-16, 14, 0), "l_cat_ear": (-16, -14, 0),
        "r_hair": (0, 21, 0), "l_hair": (0, -21, 0),
    }
    key_motion(rig, scene, frames, [(0, {}, 0), (0.25, startled, 0.19),
                                   (0.5, CROUCH, 0), (1, PAWS, 0)])


def close_up(rig, scene, frames):
    key_camera(scene, 1, position=(0, -6, 1.78), target=(0, 0, 1.78), scale=1.53)
    key_camera(scene, frames, position=(0.31, -6, 1.8), target=(0.03, 0, 1.8), scale=1.4)
    key_motion(rig, scene, frames, [(0, {}, 0), (1, {"head": (0, 7, -10)}, 0)])


POSES = {function.__name__: function for function in
         (lie_flat, get_up, sit, stand, wave, paws_up, jump, startle, close_up)}
