"""Build the reusable FK character scene with Blender's bundled Python."""

import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent
RIG_NAME = "CatEarGirl"
CAMERA_NAME = "ShotCamera"


def make_rig(profile):
    points = profile["body"] | profile["extended"]
    depth = {
        "nose": -0.33, "eye": -0.29, "ear": 0.0, "shoulder": 0.0,
        "elbow": -0.03, "wrist": -0.09, "knee": -0.035, "toe": -0.15,
        "ear_tip": 0.015, "hair_tip": 0.10, "tail_base": 0.28, "tail_mid": 0.26, "tail_tip": 0.23,
    }
    rest = {}
    for name, (x, z) in points.items():
        key = name[2:] if name.startswith(("l_", "r_")) else name.removesuffix("_l").removesuffix("_r")
        rest[name] = Vector((x, depth.get(key, 0.0), z))
    pelvis = (rest["l_hip"] + rest["r_hip"]) / 2
    tail_root = pelvis + Vector((0.0, 0.19, 0.03))

    armature = bpy.data.armatures.new("Cat-ear FK")
    rig = bpy.data.objects.new(RIG_NAME, armature)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    rig.show_in_front = True
    armature.display_type = "STICK"
    bpy.ops.object.mode_set(mode="EDIT")

    def bone(name, start, end, parent=None):
        item = armature.edit_bones.new(name)
        item.head, item.tail = start, end
        if parent:
            item.parent = armature.edit_bones[parent]
            item.use_connect = (item.parent.tail - item.head).length < 1e-5

    def span(name, start, end, parent):
        bone(name, rest[start], rest[end], parent)

    bone("root", pelvis, pelvis + Vector((0, 0, 0.2)))
    bone("spine", pelvis, rest["neck"], "root")
    bone("head", rest["neck"], rest["neck"] + Vector((0, 0, 0.54)), "spine")
    bone("tail_1", tail_root, rest["tail_base"], "root")
    span("tail_2", "tail_base", "tail_mid", "tail_1")
    span("tail_3", "tail_mid", "tail_tip", "tail_2")

    bindings = {"neck": "spine", "nose": "head",
                "tail_base": "tail_2", "tail_mid": "tail_3", "tail_tip": "tail_3"}
    ear_roots = {}
    hair_roots = {}
    for side, sign in (("r", -1), ("l", 1)):
        def joint(part):
            return f"{side}_{part}"

        span(joint("upper_arm"), joint("shoulder"), joint("elbow"), "spine")
        span(joint("forearm"), joint("elbow"), joint("wrist"), joint("upper_arm"))
        wrist = rest[joint("wrist")]
        palm = wrist + (wrist - rest[joint("elbow")]).normalized() * 0.09
        bone(joint("hand"), wrist, palm, joint("forearm"))
        span(joint("thigh"), joint("hip"), joint("knee"), "root")
        span(joint("shin"), joint("knee"), joint("ankle"), joint("thigh"))
        span(joint("foot"), joint("ankle"), joint("toe"), joint("shin"))
        ear_roots[side] = Vector((sign * 0.34, 0.02, rest[f"ear_tip_{side}"].z - 0.36))
        hair_roots[side] = Vector((sign * 0.37, 0.11, rest["neck"].z + 0.51))
        bone(joint("cat_ear"), ear_roots[side], rest[f"ear_tip_{side}"], "head")
        bone(joint("hair"), hair_roots[side], rest[f"hair_tip_{side}"], "head")
        bindings.update({
            joint("shoulder"): joint("upper_arm"), joint("elbow"): joint("forearm"),
            joint("wrist"): joint("hand"), joint("hip"): joint("thigh"),
            joint("knee"): joint("shin"), joint("ankle"): joint("foot"),
            joint("toe"): joint("foot"), joint("eye"): "head", joint("ear"): "head",
            f"ear_tip_{side}": joint("cat_ear"), f"hair_tip_{side}": joint("hair"),
        })

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    rig["fit_sources"] = ", ".join(profile["sources"])
    rig["landmarks"] = json.dumps({
        name: {"bone": attached, "local": list(armature.bones[attached].matrix_local.inverted() @ rest[name])}
        for name, attached in bindings.items()
    })
    make_proxies(rig, rest, pelvis, ear_roots, hair_roots)
    return rig


def attach(rig, obj, bone, color):
    obj.color = (*color, 1)
    obj.parent = rig
    obj.parent_type = "BONE"
    obj.parent_bone = bone
    parent = rig.pose.bones[bone]
    bone_end = parent.matrix.copy()
    bone_end.translation = parent.tail
    obj.matrix_parent_inverse = (rig.matrix_world @ bone_end).inverted()


def make_proxies(rig, rest, pelvis, ears, hair):
    skin = (0.86, 0.69, 0.57)
    fabric = (0.42, 0.56, 0.67)
    dark = (0.17, 0.14, 0.19)
    sole = (0.27, 0.28, 0.34)

    def ellipsoid(name, center, radii, bone, color, axis=None):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, location=center)
        obj = bpy.context.object
        obj.name = name
        obj.scale = radii
        if axis is not None:
            obj.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
        for face in obj.data.polygons:
            face.use_smooth = True
        attach(rig, obj, bone, color)

    def segment(bone, width, depth, color, padding=0.05):
        section = rig.data.bones[bone]
        start, end = section.head_local, section.tail_local
        axis = end - start
        ellipsoid(f"{bone} volume", (start + end) / 2,
                  (width, depth, axis.length / 2 + padding), bone, color, axis)

    neck = rest["neck"].z
    head_width = rest["l_ear"].x + 0.07
    ellipsoid("Hoodie body", (0, 0.015, (neck + pelvis.z) / 2),
              (0.39, 0.245, (neck - pelvis.z) / 2 + 0.09), "spine", fabric)
    ellipsoid("Hood", (0, 0.13, neck + 0.03), (0.31, 0.24, 0.18), "spine", fabric)
    ellipsoid("Head", (0, -0.015, neck + 0.36), (head_width, 0.315, 0.39), "head", skin)
    ellipsoid("Hair cap", (0, 0.105, neck + 0.43), (head_width + 0.045, 0.29, 0.41), "head", dark)
    ellipsoid("Back hair", (0, 0.215, neck - 0.01), (head_width + 0.04, 0.19, 0.68), "head", dark)

    for side in ("r", "l"):
        segment(f"{side}_upper_arm", 0.133, 0.145, fabric)
        segment(f"{side}_forearm", 0.15, 0.153, fabric, 0.075)
        segment(f"{side}_hand", 0.093, 0.08, skin, 0.025)
        segment(f"{side}_thigh", 0.098, 0.105, skin)
        segment(f"{side}_shin", 0.093, 0.096, skin, 0.035)
        segment(f"{side}_foot", 0.102, 0.075, sole, 0.033)
        segment(f"{side}_hair", 0.14, 0.14, dark, 0.025)

        tip, base = rest[f"ear_tip_{side}"], ears[side]
        half = Vector((0.19, 0, 0))
        front, back = Vector((0, -0.08, 0)), Vector((0, 0.11, 0))
        mesh = bpy.data.meshes.new(f"Cat ear {side}")
        mesh.from_pydata([base - half + front, base + half + front, tip,
                          base - half + back, base + half + back],
                         [], [(0, 1, 2), (1, 4, 2), (4, 3, 2), (3, 0, 2), (0, 3, 4, 1)])
        mesh.update()
        obj = bpy.data.objects.new(mesh.name, mesh)
        bpy.context.collection.objects.link(obj)
        attach(rig, obj, f"{side}_cat_ear", dark)
    for index, radius in enumerate((0.082, 0.069, 0.052), start=1):
        segment(f"tail_{index}", radius, radius, dark, radius * 0.65)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=ROOT / "proportions.json")
    parser.add_argument("--out", type=Path, default=ROOT / "cat_ear_girl.blend")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    rig = make_rig(json.loads(args.profile.read_text(encoding="utf-8")))
    camera = bpy.data.objects.new(CAMERA_NAME, bpy.data.cameras.new(CAMERA_NAME))
    bpy.context.collection.objects.link(camera)
    camera.location = (0, -6, 1.25)
    camera.rotation_euler = (Vector((0, 0, 1.25)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 3.35
    scene.camera = camera
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 16
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.color_type = "OBJECT"
    scene.display.shading.show_cavity = True
    for selected in bpy.context.selected_objects:
        selected.select_set(False)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.shading.color_type = "OBJECT"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out.resolve()), compress=True)


if __name__ == "__main__":
    main()
