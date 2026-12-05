"""Gate shot that turns from a three-quarter view to a full side view."""

from rig.pose_library import PAWS, at, key_camera, key_pose


def animate(rig, scene, frames):
    key_camera(scene, 1, position=(3.5, -4.8, 1.4))
    key_camera(scene, frames, position=(6, 0, 1.35))
    key_pose(rig, scene, 1)
    key_pose(rig, scene, at(0.5, frames), PAWS)
    key_pose(rig, scene, frames, PAWS)
