"""Six-shot sample-sufficiency gate: render on the GPU, then build sheets and summarize verdicts locally.

    render   base Wan and LoRA checkpoints on three held-out clips and three rig shots (GPU, resumable)
    sheets   contact sheet and panel video per shot, a four-panel guide / base / mid / final video
             per shot, and a verdicts.csv template (CPU)
    summary  identity, pencil-style and pose verdicts per variant from the filled verdicts.csv (CPU)
"""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic

from PIL import Image, ImageDraw

from train.animate_compare import (CLOSE_UP_BOX, REFERENCE_BOX, RENDER_SIZE, close_up_motion,
                                   panel_frames, read_video, save_video)


ROOT = Path("outputs/plan3")
DATASET = ROOT / "dataset"  # replaced by --dataset
RIG = ROOT / "rig"  # replaced by --rig
CHECKPOINTS = ROOT / "train-v1"
FRAMES = 33
CELL = 256
IDENTITY = ("ears", "tail", "hair", "face")
VERDICT_FIELDS = ("shot", "frame", "variant", *IDENTITY, "pencil", "pose", "notes")
IDENTITY_THRESHOLD = 0.8


@dataclass(frozen=True)
class Shot:
    name: str
    source: str  # holdout clip directory under the dataset, or rig shot directory
    held_out: bool
    crop: tuple | None = None  # in 384² dataset pixels, scaled to the dataset's size
    reference_crop: tuple | None = None

    @property
    def directory(self):
        return DATASET / "holdout" / self.source if self.held_out else RIG / self.source

    @property
    def target_label(self):
        return "Held-out drawing" if self.held_out else "Character reference"

    @property
    def guide_label(self):
        return "Guide: held-out drawing" if self.held_out else "Guide: input pose"

    @property
    def sheet_frames(self):
        # Held-out clips ping-pong nine drawings: show every second drawing of the
        # first pass plus the last drawing of the second pass to expose drift.
        return (0, 2, 4, 6, 8, 24) if self.held_out else (0, 6, 12, 18, 24, 32)


SHOTS = (
    Shot("close-up", "40931624627/s057/0126-0000", True, CLOSE_UP_BOX, REFERENCE_BOX),
    Shot("full-body-a", "43969809945/s001/0015-0000", True),
    Shot("full-body-b", "43969809945/s001/0015-0008", True),
    Shot("wave", "wave", False),
    Shot("jump", "jump", False),
    Shot("side-view", "side-view", False),
)


def prompt():
    with (DATASET / "holdout.csv").open(encoding="utf-8", newline="") as stream:
        prompts = {row["prompt"] for row in csv.DictReader(stream)}
    if len(prompts) != 1:
        raise ValueError("Expected one shared prompt in holdout.csv")
    return prompts.pop()


def load_shot(shot, text):
    """Return Animate inputs at RENDER_SIZE and the matching target frames."""
    directory = shot.directory
    count = 9 if shot.held_out else FRAMES
    with Image.open(directory / "src_ref.png") as image:
        reference = image.convert("RGB")
    size = reference.width if shot.held_out else 384  # datasets export at 384² or 512²
    pose = read_video(directory / "src_pose.mp4", count, size)
    face = read_video(directory / "src_face.mp4", count, 512)
    crop, reference_crop = (None if box is None else tuple(round(v * size / 384) for v in box)
                            for box in (shot.crop, shot.reference_crop))
    if shot.held_out:
        target = read_video(directory / "target.mp4", count, size)
        if crop:
            pose = [frame.crop(crop) for frame in pose]
            target = [frame.crop(crop) for frame in target]
        pose, face, target = (close_up_motion(frames) for frames in (pose, face, target))
    else:
        target = [reference] * count
    if reference_crop:
        reference = reference.crop(reference_crop)
    reference = reference.resize((RENDER_SIZE, RENDER_SIZE), Image.Resampling.LANCZOS)
    pose = [frame.resize(reference.size, Image.Resampling.BILINEAR) for frame in pose]
    if not len(pose) == len(face) == len(target) == FRAMES:
        raise ValueError(f"{shot.name}: expected {FRAMES} synchronized frames")
    inputs = dict(prompt=text, input_image=reference, animate_pose_video=pose, animate_face_video=face)
    return inputs, target


def checkpoint_path(variant, checkpoints):
    if variant == "base":
        return None
    if not variant.startswith("step-") or not variant[5:].isdigit():
        raise ValueError(f"Variant must be 'base' or 'step-N': {variant}")
    path = checkpoints / f"{variant}.safetensors"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def render_path(run, variant, shot):
    return run / "renders" / variant / f"{shot.name}.mp4"


def run_inputs(run, checkpoints=None):
    """Return the inputs this process would render with, or the ones recorded for the run."""
    current = {"dataset": DATASET.as_posix(), "rig": RIG.as_posix()}
    if checkpoints is not None:
        current["checkpoints"] = Path(checkpoints).as_posix()
    path = run / "inputs.json"
    if path.is_file():
        return current, json.loads(path.read_text(encoding="utf-8"))
    if (run / "renders").is_dir():  # runs from before inputs.json used the default inputs
        return current, {"dataset": (ROOT / "dataset").as_posix(), "rig": (ROOT / "rig").as_posix()}
    return current, None


def check_inputs(run, checkpoints):
    """Refuse to resume a run into renders made from other inputs, and record them for a new run."""
    current, recorded = run_inputs(run, checkpoints)
    if recorded is None:
        run.mkdir(parents=True, exist_ok=True)
        (run / "inputs.json").write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        return
    clashes = {key: (recorded[key], current[key]) for key in recorded if recorded[key] != current[key]}
    if clashes:
        details = "; ".join(f"{key}: run has {old}, asked for {new}" for key, (old, new) in clashes.items())
        raise ValueError(f"{run} was rendered from other inputs ({details}). Use a new run directory.")


def render(run, variants, checkpoints, seed):
    from train.animate_compare import generate, load_pipeline
    from train.animate_models import MODELS_DIR, check_model_files

    text = prompt()
    shots = {shot.name: load_shot(shot, text) for shot in SHOTS}
    paths = {variant: checkpoint_path(variant, checkpoints) for variant in variants}
    check_model_files(MODELS_DIR)
    check_inputs(run, checkpoints)
    print(f"Inputs: {json.dumps(run_inputs(run, checkpoints)[0])}", flush=True)
    todo = [(v, s) for v in variants for s in SHOTS if not render_path(run, v, s).is_file()]
    print(f"{len(todo)} of {len(variants) * len(SHOTS)} renders left in {run}", flush=True)
    if not todo:
        return
    run.mkdir(parents=True, exist_ok=True)
    pipe = load_pipeline()
    for variant in variants:
        pending = [shot for shot in SHOTS if (variant, shot) in todo]
        if not pending:
            continue
        pipe.clear_lora(verbose=0)
        if paths[variant]:
            pipe.load_lora(pipe.dit, str(paths[variant]), alpha=1, hotload=True)
            if not any(getattr(module, "lora_A_weights", []) for module in pipe.dit.modules()):
                raise RuntimeError(f"No {variant} LoRA weights attached to the DiT")
        for shot in pending:
            inputs, target = shots[shot.name]
            print(f"Rendering {variant} / {shot.name}, seed {seed}", flush=True)
            started = monotonic()
            frames = generate(pipe, inputs, len(target), seed)
            path = render_path(run, variant, shot)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_video(path, frames)
            record = {"variant": variant, "shot": shot.name, "seed": seed,
                      "seconds": round(monotonic() - started, 1)}
            with (run / "render-log.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)


def rendered_variants(run):
    found = sorted(p.name for p in (run / "renders").iterdir() if p.is_dir())
    complete = [v for v in found if all(render_path(run, v, s).is_file() for s in SHOTS)]
    if not complete:
        raise FileNotFoundError(f"No variant in {run / 'renders'} has all {len(SHOTS)} shots")
    # Base first, then checkpoints in training order.
    return sorted(complete, key=lambda v: -1 if v == "base" else int(v[5:]))


def comparison_variants(variants, mid=None):
    """Pick base, a mid-training checkpoint and the final checkpoint from ordered variants.

    With a single checkpoint there is no mid one: return base and that checkpoint.
    """
    trained = [v for v in variants if v != "base"]
    if "base" not in variants or not trained:
        raise ValueError(f"Need base and at least one checkpoint, got {', '.join(variants)}")
    if len(trained) == 1 and mid is None:
        return "base", trained[0]
    if mid is None:
        mid = trained[(len(trained) - 1) // 2]
    elif mid not in trained[:-1]:
        raise ValueError(f"Mid variant must be a rendered checkpoint before {trained[-1]}: {mid}")
    return "base", mid, trained[-1]


def contact_sheet(columns, labels, rows):
    sheet = Image.new("RGB", (len(columns) * CELL, 24 + len(rows) * CELL), "black")
    draw = ImageDraw.Draw(sheet)
    for i, label in enumerate(labels):
        draw.text((i * CELL + 8, 6), label, fill="white")
    for r, frame in enumerate(rows):
        for i, column in enumerate(columns):
            sheet.paste(column[frame].resize((CELL, CELL), Image.Resampling.LANCZOS),
                        (i * CELL, 24 + r * CELL))
        draw.text((4, 24 + r * CELL + 4), f"f{frame}", fill="red")
    return sheet


def sheets(run, mid=None):
    variants = rendered_variants(run)
    picked = comparison_variants(variants, mid) if len(variants) >= 2 else None
    text = prompt()
    for folder in ("sheets", "videos", "compare"):
        (run / folder).mkdir(exist_ok=True)
    rows = []
    for shot in SHOTS:
        inputs, target = load_shot(shot, text)
        generated = [read_video(render_path(run, v, shot), FRAMES, RENDER_SIZE) for v in variants]
        columns = [inputs["animate_pose_video"], target, *generated]
        labels = ["Input pose", shot.target_label, *("Base Wan" if v == "base" else v for v in variants)]
        contact_sheet(columns, labels, shot.sheet_frames).save(run / "sheets" / f"{shot.name}.png")
        save_video(run / "videos" / f"{shot.name}.mp4", panel_frames(columns, labels))
        if picked:
            guide = target if shot.held_out else inputs["animate_pose_video"]
            renders = dict(zip(variants, generated))
            save_video(run / "compare" / f"{shot.name}.mp4", panel_frames(
                [guide, *(renders[v] for v in picked)],
                [shot.guide_label, "Base Wan", *(f"Mid: {v}" for v in picked[1:-1]), f"Final: {picked[-1]}"]))
        rows += [dict(shot=shot.name, frame=frame, variant=v) for v in variants if v != "base"
                 for frame in shot.sheet_frames]
    verdicts = run / "verdicts.csv"
    if verdicts.exists():
        print(f"Kept existing {verdicts}")
    else:
        with verdicts.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, VERDICT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {len(SHOTS)} sheets and videos for {', '.join(variants)} to {run}")
    if picked:
        print(f"Wrote {len(SHOTS)} guide / {' / '.join(picked)} videos to {run / 'compare'}")


def summarize(rows):
    """Score y/n/u verdicts per variant. A drawing passes identity when no observable trait is wrong."""
    result = {}
    for row in rows:
        values = {key: row[key].strip().lower() for key in (*IDENTITY, "pencil", "pose")}
        unknown = {key: value for key, value in values.items() if value not in ("y", "n", "u")}
        if unknown:
            raise ValueError(f"{row['shot']} f{row['frame']} {row['variant']}: use y, n or u, got {unknown}")
        score = result.setdefault(row["variant"], {"identity": [0, 0], "pencil": [0, 0], "pose": [0, 0]})
        identity = [values[key] for key in IDENTITY]
        if any(value != "u" for value in identity):
            score["identity"][0] += "n" not in identity
            score["identity"][1] += 1
        for key in ("pencil", "pose"):
            if values[key] != "u":
                score[key][0] += values[key] == "y"
                score[key][1] += 1
    for score in result.values():
        passed, judged = score["identity"]
        score["identity_pass"] = judged > 0 and passed / judged >= IDENTITY_THRESHOLD
        score["pose_pass"] = score["pose"][1] > 0 and score["pose"][0] == score["pose"][1]
    return result


def summary(run):
    with (run / "verdicts.csv").open(encoding="utf-8", newline="") as stream:
        result = summarize(list(csv.DictReader(stream)))
    lines = ["| Variant | Identity | ≥ 80 % | Pencil | Pose (all) |", "| --- | --- | --- | --- | --- |"]
    for variant, score in result.items():
        lines.append(f"| {variant} | {score['identity'][0]}/{score['identity'][1]} | "
                     f"{'yes' if score['identity_pass'] else 'no'} | {score['pencil'][0]}/{score['pencil'][1]} | "
                     f"{score['pose'][0]}/{score['pose'][1]} {'yes' if score['pose_pass'] else 'no'} |")
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("render", "sheets", "summary"))
    parser.add_argument("--run", type=Path, required=True, help="Gate run directory, e.g. outputs/plan3/gate-v1")
    parser.add_argument("--variants", default="base,step-72,step-120")
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", type=Path, help=f"Dataset with the held-out clips (default {DATASET}, "
                        "or the run's recorded one for sheets)")
    parser.add_argument("--rig", type=Path, help=f"Folder with the wave, jump and side-view shots (default {RIG}, "
                        "or the run's recorded one for sheets)")
    parser.add_argument("--mid", help="Mid-training checkpoint for the compare videos (default: middle one)")
    args = parser.parse_args()
    recorded = run_inputs(args.run)[1] if args.command == "sheets" else None
    for name, value in (("DATASET", args.dataset), ("RIG", args.rig)):
        if value is None and recorded:
            value = Path(recorded[name.lower()])
        if value is not None:
            globals()[name] = value
    if args.command == "render":
        render(args.run, [v.strip() for v in args.variants.split(",") if v.strip()], args.checkpoints, args.seed)
    elif args.command == "sheets":
        sheets(args.run, args.mid)
    else:
        summary(args.run)


if __name__ == "__main__":
    main()
