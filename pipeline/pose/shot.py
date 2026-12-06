"""Turn a Blender rig shot and a dataset expression into a Wan input bundle."""

import argparse
from itertools import repeat
import json
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

import numpy as np
from PIL import Image

from pipeline.env import PROJECT_ROOT, require
from pipeline.pose.render import write_pose_video, write_rgb_video
from pipeline.pose.schema import BODY20_NAMES, Skeleton
from pipeline.prep.faces import OUT as FACE_SIZE
from pipeline.prep.manifest import read_manifest

CANONICAL_REFERENCE = "40931624627/0017"
RIG_DIR = PROJECT_ROOT / "rig"


def select_assets(data, reference_id, expression, face_id=None):
    rows = {row.id: row for row in read_manifest(data / "manifest.jsonl")
            if row.character == "cat_ear" and row.status == "train" and row.duplicate_of is None}
    reference = rows.get(reference_id)
    if reference is None:
        raise ValueError(f"Reference drawing {reference_id} is unavailable")
    reference_path = data / "drawings" / reference.video_id / f"{reference.index:04d}.png"
    if not reference_path.is_file():
        raise ValueError(f"Reference drawing is missing at {reference_path}")

    if face_id is not None:
        face = rows.get(face_id)
        if face is None or face.expression != expression:
            raise ValueError(f"Face drawing {face_id} is unavailable for expression {expression!r}")
        candidates = [face]
    else:
        candidates = sorted(
            (row for row in rows.values() if row.expression == expression),
            key=lambda row: (row.id != reference_id, row.shot != "close_up", row.id),
        )
    for face in candidates:
        face_path = data / "faces" / face.video_id / f"{face.index:04d}.png"
        if face_path.is_file():
            return reference_path, face_path, face.id
    raise ValueError(f"Face crop is unavailable for {face_id or expression!r}. "
                     "Generate the expression library with python -m pipeline.prep.faces.")


def project(args, motion_path):
    source = ["--shot-script", str(args.shot_script.resolve())] if args.shot_script else ["--pose", args.pose]
    process = subprocess.run([
        str(args.blender.resolve()), "--background", "--disable-autoexec", "-t", "2",
        str(args.rig.resolve()), "--python-exit-code", "1", "--python", str(RIG_DIR / "project.py"),
        "--", *source, "--frames", str(args.frames), "--fps", str(args.fps), "--out", str(motion_path),
    ], capture_output=True, encoding="utf-8", errors="replace")
    if process.returncode or not motion_path.is_file():
        details = "\n".join(part.strip() for part in (process.stderr, process.stdout) if part.strip())
        raise ValueError(f"Blender projection failed.\n{details}")
    return json.loads(motion_path.read_text(encoding="utf-8"))


def skeletons(motion):
    for frame in motion["frames"]:
        yield Skeleton(
            f"shot/{frame['frame']:04d}", motion["width"], motion["height"],
            np.array([frame["body"][name] for name in BODY20_NAMES]), frame["extended"],
        )


def export(args):
    output = args.out.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists at {output}")
    ref_path, face_path, face_id = select_assets(args.data, args.reference_id, args.expression, args.face_id)
    with Image.open(face_path) as face:
        if face.size != (FACE_SIZE, FACE_SIZE):
            raise ValueError(f"Expected a {FACE_SIZE}×{FACE_SIZE} face crop at {face_path}")
        face_pixels = np.asarray(face.convert("RGB"))

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}-{uuid4().hex}.tmp")
    staging.mkdir()
    try:
        motion_path = staging / "motion.json"
        motion = project(args, motion_path)
        if len(motion["frames"]) != args.frames or motion["fps"] != args.fps:
            raise ValueError("Blender projection returned an unexpected frame count or rate")
        write_pose_video(skeletons(motion), staging / "src_pose.mp4", args.fps, (args.size, args.size),
                         hands=args.hands)
        write_rgb_video(repeat(face_pixels, args.frames), staging / "src_face.mp4", args.fps)
        with Image.open(ref_path) as reference:
            reference.convert("RGB").save(staging / "src_ref.png")
        motion["conditioning"] = {
            "reference_id": args.reference_id, "face_id": face_id,
            "expression": args.expression, "pose_video_size": args.size, "hands": args.hands,
        }
        motion_path.write_text(json.dumps(motion, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise ValueError(f"Output already exists at {output}")
        staging.rename(output)
    finally:
        if staging.is_dir():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pose", help="Named pose from the rig's pose library")
    source.add_argument("--shot-script", type=Path, help="Blender Python file defining animate(rig, scene, frames)")
    parser.add_argument("--out", type=Path, required=True, help="New folder for the conditioning bundle")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--rig", type=Path, default=RIG_DIR / "cat_ear_girl.blend")
    parser.add_argument("--blender", type=Path, help="Blender executable. Defaults to BLENDER in .env.")
    parser.add_argument("--reference-id", default=CANONICAL_REFERENCE)
    parser.add_argument("--expression", default="neutral")
    parser.add_argument("--face-id", help="Use this exact face crop for the requested expression")
    parser.add_argument("--hands", action="store_true", help="Draw synthetic hands at the wrists")
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--size", type=int, default=960, help="Wan pose video side length, aligned to 16")
    args = parser.parse_args()
    if args.frames < 5 or args.frames % 4 != 1:
        parser.error("--frames must be at least 5 and of the form 4N+1")
    if not 1 <= args.fps <= 32767:
        parser.error("--fps must be between 1 and 32767")
    if args.size <= 0 or args.size % 16:
        parser.error("--size must be a positive multiple of 16")
    try:
        if args.blender is None:
            args.blender = Path(require("BLENDER"))
        for file in (args.blender, args.rig, args.shot_script):
            if file is not None and not file.is_file():
                raise ValueError(f"No such file: {file}")
        export(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.frames} frames at {args.fps} fps to {args.out}")


if __name__ == "__main__":
    main()
