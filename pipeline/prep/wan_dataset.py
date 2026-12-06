"""Export synchronized target, pose, face and reference inputs for Wan LoRA training."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np
from PIL import Image

from pipeline.env import PROJECT_ROOT
from pipeline.pose.render import DRAW_THRESHOLD, write_pose_video, write_rgb_video
from pipeline.pose.schema import BODY20_NAMES, Skeleton
from pipeline.prep.faces import OUT as FACE_SIZE
from pipeline.prep.manifest import ManifestRow, read_manifest

FPS = 16
HOLDOUTS = {"43969809945/s001", "40931624627/s057"}
FIELDS = ("video", "animate_pose_video", "animate_face_video", "src_ref", "prompt")
STYLE = "Black-and-white hand-drawn pencil animation of a long-haired cat-eared girl in an oversized hoodie."
FACE_JOINTS = [BODY20_NAMES.index(name) for name in ("nose", "r_eye", "l_eye")]


@dataclass
class Drawing:
    row: ManifestRow
    image: Path
    face: Path
    skeleton: Skeleton

    @property
    def id(self):
        """ID of the drawn image; a replayed duplicate shares its original's ID."""
        return self.skeleton.drawing_id

    @property
    def replay(self):
        return self.row.duplicate_of is not None


def drawings_by_sequence(data, holdouts):
    """Group usable drawings by sequence; duplicate rows replay their original's assets."""
    rows = [row for row in read_manifest(data / "manifest.jsonl")
            if row.status == "train" and row.character == "cat_ear"]
    held_ids = set()
    assets = {}
    for row in rows:
        if row.sequence_id in holdouts:
            held_ids.update((row.id, row.duplicate_of))
        if row.duplicate_of is not None:
            continue
        image = data / "drawings" / f"{row.id}.png"
        face = data / "faces" / f"{row.id}.png"
        trace = data / "skeletons" / f"{row.id}.json"
        if not image.is_file():
            raise ValueError(f"Prepared drawing missing at {image}")
        if not trace.is_file():
            continue
        skeleton = Skeleton.from_json(trace.read_text(encoding="utf-8"))
        if skeleton.drawing_id != row.id:
            raise ValueError(f"Drawing ID mismatch in {trace}")
        if skeleton.status in {"corrected", "verified"}:
            assets[row.id] = (image, face, skeleton)
    held_ids.discard(None)
    groups = defaultdict(list)
    for row in rows:
        source = assets.get(row.duplicate_of or row.id)
        if source is not None:
            groups[row.sequence_id].append(Drawing(row, *source))
    return groups, held_ids


def contiguous_runs(drawings):
    run = []
    for drawing in sorted(drawings, key=lambda drawing: drawing.row.start_frame):
        row = drawing.row
        if run:
            previous = run[-1].row
            if (row.start_frame != previous.start_frame + previous.hold_frames
                    or row.fps != previous.fps or not drawing.face.is_file()):
                yield run
                run = []
        if drawing.face.is_file():
            run.append(drawing)
    if run:
        yield run


def sample_holds(run):
    origin = run[0].row.start_frame
    source_fps = Fraction(str(run[0].row.fps))
    sample = 0
    for drawing in run:
        end = drawing.row.start_frame + drawing.row.hold_frames - origin
        while sample * source_fps < end * FPS:
            yield drawing
            sample += 1


def ping_pong(sampled, frames):
    """Extend a short run to ``frames`` samples by playing it back and forth."""
    if len(sampled) >= frames:
        return sampled
    cycle = sampled + sampled[-2:0:-1] if len(sampled) > 1 else sampled
    return [cycle[i % len(cycle)] for i in range(frames)]


def clip_windows(sampled, frames, *, salvage=True, key=lambda item: item):
    """Windows sharing one boundary sample.

    ``salvage`` ping-pongs a run shorter than ``frames`` and adds an end-aligned window when
    the tail after the regular windows holds a drawing (by ``key``) they never show.
    """
    if len(sampled) < frames:
        return [(0, ping_pong(sampled, frames))] if salvage else []
    starts = list(range(0, len(sampled) - frames + 1, frames - 1))
    end = starts[-1] + frames
    shown = {key(item) for item in sampled[:end]}
    if salvage and any(key(item) not in shown for item in sampled[end:]):
        starts.append(len(sampled) - frames)
    return [(start, sampled[start:start + frames]) for start in starts]


def choose_reference(candidates, clip):
    first = clip[0].row

    def score(drawing):
        skeleton = drawing.skeleton
        x, y, confidence = skeleton.body.T
        # Auto-tagged full views can contain a character entering or leaving the frame.
        visible = ((confidence >= DRAW_THRESHOLD) & (x > 0) & (x < skeleton.width - 1)
                   & (y > 0) & (y < skeleton.height - 1))
        return (not visible[FACE_JOINTS].any(), drawing.row.shot != "full",
                -visible[FACE_JOINTS].sum(), -visible.sum(),
                abs(drawing.row.index - first.index), drawing.row.id)

    return min(
        (drawing for drawing in candidates
         if drawing.row.sequence_id != first.sequence_id and drawing.id not in {d.id for d in clip}),
        key=score,
        default=None,
    )


def read_rgb(path, size):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))


def write_clip(out, folder, clip, reference, size, hands=False):
    def save_video(filename, frames):
        path = folder / filename
        write_rgb_video(frames, out / path, FPS)
        return path.as_posix()

    target = save_video("target.mp4", (read_rgb(drawing.image, size) for drawing in clip))
    face = save_video("src_face.mp4", (read_rgb(drawing.face, FACE_SIZE) for drawing in clip))
    pose = folder / "src_pose.mp4"
    write_pose_video((drawing.skeleton for drawing in clip), out / pose, FPS, (size, size), hands)
    ref = folder / "src_ref.png"
    Image.fromarray(read_rgb(reference.image, size)).save(out / ref)
    return dict(zip(FIELDS, (target, pose.as_posix(), face, ref.as_posix(), STYLE)))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def export(data, out, *, holdouts, frames, size, hands=False):
    if frames < 9 or frames % 4 != 1 or size <= 0 or size % 16:
        raise ValueError("Use 4N+1 frames (at least 9) and a positive size divisible by 16")
    if out.exists() or out.is_symlink():
        raise ValueError(f"Output already exists at {out}")
    groups, held_ids = drawings_by_sequence(data, holdouts)
    references = defaultdict(list)
    for sequence, drawings in groups.items():
        if sequence not in holdouts:
            for drawing in drawings:
                if not drawing.replay and drawing.id not in held_ids:
                    references[drawing.row.video_id].append(drawing)

    out.parent.mkdir(parents=True, exist_ok=True)
    root = out.with_name(f".{out.name}-{uuid4().hex}.tmp")
    root.mkdir()
    try:
        metadata = {"train": [], "holdout": []}
        clips = []
        covered_holdouts = set()
        for sequence, drawings in sorted(groups.items()):
            split = "holdout" if sequence in holdouts else "train"
            eligible = [d for d in drawings if split == "holdout"
                        or not {d.row.id, d.id} & held_ids]
            for run in contiguous_runs(eligible):
                sampled = list(sample_holds(run))
                for start, clip in clip_windows(sampled, frames, salvage=split == "train",
                                                key=lambda drawing: drawing.id):
                    frame_ids = [drawing.id for drawing in clip]
                    reference = choose_reference(references[clip[0].row.video_id], clip)
                    if reference is None:
                        continue
                    folder = Path(split) / sequence / f"{run[0].row.index:04d}-{start:04d}"
                    files = write_clip(root, folder, clip, reference, size, hands)
                    metadata[split].append(files)
                    if split == "holdout":
                        covered_holdouts.add(sequence)
                    clips.append({"sequence": sequence, "split": split, "frame_ids": frame_ids,
                                  "reference_id": reference.id, "padded": len(sampled) < frames,
                                  "files": files})

        if not metadata["train"]:
            raise ValueError("No training clips. Check reviewed traces, face crops and clip length.")
        if missing := holdouts - covered_holdouts:
            raise ValueError(f"No complete holdout clip for {', '.join(sorted(missing))}")
        for split, rows in metadata.items():
            write_csv(root / f"{split}.csv", rows)
        write_csv(root / "probe.csv", metadata["train"][:2])
        bundle = {"fps": FPS, "frames": frames, "size": size, "hands": hands, "holdouts": sorted(holdouts), "clips": clips}
        (root / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise ValueError(f"Output already exists at {out}")
        root.rename(out)
    finally:
        if root.is_dir():
            shutil.rmtree(root)
    return len(metadata["train"]), len(metadata["holdout"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--hands", action="store_true", help="Draw synthetic hands at the wrists")
    args = parser.parse_args()
    try:
        train, held = export(args.data, args.out, holdouts=HOLDOUTS, frames=args.frames, size=args.size,
                             hands=args.hands)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {train} training clips and {held} held-out clips to {args.out}")


if __name__ == "__main__":
    main()
