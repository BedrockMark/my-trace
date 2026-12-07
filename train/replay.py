"""Replay a long, unbroken stretch of a training video: can the LoRA reproduce what it trained on?

    export   cut every shot of the span into whole-shot target / pose / face / reference clips (CPU, local)
    render   base Wan and LoRA checkpoints, one generation per shot (GPU, resumable)
    sheets   stitched target | pose | variants video over the whole span, a per-shot contact sheet
             and line-overlap scores against the drawings (CPU)

The gate's 9-frame clips test generalization. This tests capacity: the default span is source
video 43969809945, frames 83-556 (shots s002-s019, 15.8 s). Every shot is training data except
s010, which replays held-out s001 and is scored separately.
"""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from train.animate_compare import RENDER_SIZE, panel_frames, read_video, save_video


VIDEO = "43969809945"
SEQUENCES = tuple(f"{VIDEO}/s{i:03d}" for i in range(2, 20))
MAX_FRAMES = 69  # longest single generation: 4 lead-in + 69 + 4 reference frames = 77 (Wan's clip length)
CELL = 256
SCORE_SIZE = 256
SCORE_TOLERANCE = 5  # px at SCORE_SIZE: line pixels within ~2 px count as matched


def render_length(count):
    """Frames to generate for a `count`-frame shot: Animate needs count ≡ 1 (mod 4) after the lead-in."""
    return max(5, count + (1 - count) % 4)


def nearest_face(drawings, index):
    """Index of the drawing nearest to `index` with a face crop, or None."""
    found = [i for i, drawing in enumerate(drawings) if drawing.face.is_file()]
    return min(found, key=lambda i: (abs(i - index), i), default=None)


def fill_faces(shot, span):
    """Replace missing face crops with the nearest one in the shot, else in the whole span."""
    filled = []
    for i, drawing in enumerate(shot):
        if drawing.face.is_file():
            filled.append(drawing)
            continue
        j = nearest_face(shot, i)
        source = shot[j] if j is not None else span[nearest_face(span, span.index(drawing))]
        filled.append(replace(drawing, face=source.face))
    return filled


def split_by_shot(sampled):
    shots = []
    for drawing in sampled:
        if not shots or shots[-1][0] != drawing.row.sequence_id:
            shots.append((drawing.row.sequence_id, []))
        shots[-1][1].append(drawing)
    return shots


def export(data, out, sequences, size, hands):
    from pipeline.prep.wan_dataset import (HOLDOUTS, STYLE, choose_reference, drawings_by_sequence,
                                           sample_holds, write_clip)

    if out.exists():
        raise ValueError(f"Output already exists at {out}")
    if set(sequences) & HOLDOUTS:
        raise ValueError(f"Held-out sequences are not training data: {sorted(set(sequences) & HOLDOUTS)}")
    groups, held_ids = drawings_by_sequence(data, HOLDOUTS)
    videos = {sequence.split("/")[0] for sequence in sequences}
    if len(videos) != 1:
        raise ValueError("Pick sequences from one source video")
    video, = videos
    span = []
    for sequence in sequences:
        drawings = sorted(groups.get(sequence, []), key=lambda d: d.row.start_frame)
        if not drawings:
            raise ValueError(f"No usable drawings in {sequence}")
        span += drawings
    for previous, drawing in zip(span, span[1:]):
        if drawing.row.start_frame != previous.row.start_frame + previous.row.hold_frames:
            raise ValueError(f"Gap before {drawing.row.id}: the span must be unbroken")
    references = [d for sequence, drawings in groups.items() if sequence.startswith(f"{video}/")
                  and sequence not in HOLDOUTS for d in drawings if not d.replay and d.id not in held_ids]

    # One 16 fps timeline over the whole span keeps the stitched video in sync with the source.
    shots = split_by_shot(list(sample_holds(span)))
    if [sequence for sequence, _ in shots] != list(sequences):
        raise ValueError("A shot is shorter than one 16 fps frame")
    out.mkdir(parents=True)
    records = []
    for sequence, clip in shots:
        if len(clip) > MAX_FRAMES:
            raise ValueError(f"{sequence} has {len(clip)} frames; one generation holds {MAX_FRAMES}")
        faces = fill_faces(clip, span)
        reference = choose_reference(references, clip)
        if reference is None:
            raise ValueError(f"No reference drawing outside {sequence} in video {video}")
        folder = Path("shots") / sequence.split("/")[1]
        files = write_clip(out, folder, faces, reference, size, hands)
        # A shot that replays held-out drawings was never trained on; keep it for continuity, score it apart.
        held_out = any({d.row.id, d.id} & held_ids for d in clip)
        records.append({"sequence": sequence, "folder": folder.as_posix(), "frames": len(clip), "held_out": held_out,
                        "frame_ids": [d.id for d in clip], "reference_id": reference.id,
                        "face_frames_filled": sum(a.face != b.face for a, b in zip(clip, faces)),
                        "files": files})
    first, last = span[0].row, span[-1].row
    manifest = {"video": video, "source_frames": [first.start_frame, last.start_frame + last.hold_frames],
                "source_fps": first.fps, "fps": 16, "size": size, "hands": hands, "prompt": STYLE,
                "frames": sum(r["frames"] for r in records), "shots": records}
    (out / "replay.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def read_manifest(replay):
    return json.loads((replay / "replay.json").read_text(encoding="utf-8"))


def load_shot(replay, manifest, record):
    """Animate inputs at RENDER_SIZE and the target drawings for one shot."""
    directory, size, count = replay / record["folder"], manifest["size"], record["frames"]
    with Image.open(directory / "src_ref.png") as image:
        reference = image.convert("RGB").resize((RENDER_SIZE, RENDER_SIZE), Image.Resampling.LANCZOS)
    pose = [frame.resize(reference.size, Image.Resampling.BILINEAR)
            for frame in read_video(directory / "src_pose.mp4", count, size)]
    face = read_video(directory / "src_face.mp4", count, 512)
    target = read_video(directory / "target.mp4", count, size)
    inputs = dict(prompt=manifest["prompt"], input_image=reference, animate_pose_video=pose,
                  animate_face_video=face)
    return inputs, target


def pad_inputs(inputs, count):
    """Hold the last pose and face frame up to the renderable length."""
    padded = dict(inputs)
    for key in ("animate_pose_video", "animate_face_video"):
        frames = list(inputs[key])
        padded[key] = frames + [frames[-1]] * (render_length(count) - count)
    return padded


def render_path(run, variant, record):
    return run / "renders" / variant / f"{record['folder'].split('/')[-1]}.mp4"


def check_inputs(run, replay, checkpoints):
    current = {"replay": replay.as_posix(), "checkpoints": checkpoints.as_posix()}
    path = run / "inputs.json"
    if path.is_file():
        recorded = json.loads(path.read_text(encoding="utf-8"))
        if recorded != current:
            raise ValueError(f"{run} was rendered from {recorded}, asked for {current}. Use a new run directory.")
    else:
        run.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def render(run, replay, variants, checkpoints, seed):
    from train.animate_compare import generate, load_pipeline
    from train.animate_models import MODELS_DIR, check_model_files
    from train.gate import checkpoint_path

    manifest = read_manifest(replay)
    paths = {variant: checkpoint_path(variant, checkpoints) for variant in variants}
    check_model_files(MODELS_DIR)
    check_inputs(run, replay, checkpoints)
    shots = manifest["shots"]
    todo = [(v, r["sequence"]) for v in variants for r in shots if not render_path(run, v, r).is_file()]
    print(f"Replay {replay}: {len(shots)} shots, {manifest['frames']} frames; "
          f"{len(todo)} of {len(variants) * len(shots)} renders left in {run}", flush=True)
    if not todo:
        return
    pipe = load_pipeline()
    for variant in variants:
        pending = [r for r in shots if (variant, r["sequence"]) in todo]
        if not pending:
            continue
        pipe.clear_lora(verbose=0)
        if paths[variant]:
            pipe.load_lora(pipe.dit, str(paths[variant]), alpha=1, hotload=True)
            if not any(getattr(module, "lora_A_weights", []) for module in pipe.dit.modules()):
                raise RuntimeError(f"No {variant} LoRA weights attached to the DiT")
        for record in pending:
            inputs, target = load_shot(replay, manifest, record)
            count = record["frames"]
            print(f"Rendering {variant} / {record['sequence']} ({count} frames), seed {seed}", flush=True)
            started = monotonic()
            frames = generate(pipe, pad_inputs(inputs, count), render_length(count), seed)[:count]
            path = render_path(run, variant, record)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_video(path, frames)
            log = {"variant": variant, "sequence": record["sequence"], "frames": count, "seed": seed,
                   "seconds": round(monotonic() - started, 1)}
            with (run / "render-log.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(log) + "\n")
            print(json.dumps(log), flush=True)


def line_mask(image):
    """Pencil lines as a boolean mask: pixels clearly darker than the local paper tone."""
    gray = image.convert("L").resize((SCORE_SIZE, SCORE_SIZE), Image.Resampling.LANCZOS)
    paper = gray.filter(ImageFilter.GaussianBlur(12))
    return np.asarray(gray, dtype=np.int16) < np.asarray(paper, dtype=np.int16) - 20


def line_f_score(generated, target):
    """F-score of line pixels matched within SCORE_TOLERANCE; 1.0 means the same drawing."""
    def dilate(mask):
        image = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(SCORE_TOLERANCE))
        return np.asarray(image) > 0

    a, b = line_mask(generated), line_mask(target)
    if not a.any() or not b.any():
        return 0.0
    precision = (a & dilate(b)).sum() / a.sum()
    recall = (b & dilate(a)).sum() / b.sum()
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def rendered_variants(run, shots):
    found = sorted(p.name for p in (run / "renders").iterdir() if p.is_dir())
    complete = [v for v in found if all(render_path(run, v, r).is_file() for r in shots)]
    if not complete:
        raise FileNotFoundError(f"No variant in {run / 'renders'} has all {len(shots)} shots")
    return sorted(complete, key=lambda v: -1 if v == "base" else int(v[5:]))


def label(frame, text):
    frame = frame.copy()
    ImageDraw.Draw(frame).text((8, 8), text, fill="red")
    return frame


def sheets(run, replay):
    manifest = read_manifest(replay)
    shots = manifest["shots"]
    variants = rendered_variants(run, shots)
    columns = {name: [] for name in ("Source drawing", "Input pose", *variants)}
    rows, middles, scores = [], [], []
    for record in shots:
        inputs, target = load_shot(replay, manifest, record)
        count, name = record["frames"], record["sequence"].split("/")[1]
        renders = {v: read_video(render_path(run, v, record), count, RENDER_SIZE) for v in variants}
        target = [frame.resize((RENDER_SIZE, RENDER_SIZE), Image.Resampling.LANCZOS) for frame in target]
        middles.append(len(columns["Source drawing"]) + count // 2)
        tag = f"{name}{' held-out' if record.get('held_out') else ''}"
        columns["Source drawing"] += [label(f, f"{tag} {i + 1}/{count}") for i, f in enumerate(target)]
        columns["Input pose"] += inputs["animate_pose_video"]
        for variant, frames in renders.items():
            columns[variant] += frames
            per_frame = [line_f_score(g, t) for g, t in zip(frames, target)]
            scores.append({"sequence": record["sequence"], "held_out": bool(record.get("held_out")),
                           "variant": variant, "frames": count,
                           "line_f": round(float(np.mean(per_frame)), 4)})
        rows.append(tag)
    labels = [*columns][:2] + ["Base Wan" if v == "base" else v for v in variants]
    save_video(run / "replay.mp4", panel_frames(list(columns.values()), labels))
    sheet = Image.new("RGB", (len(columns) * CELL, 24 + len(middles) * CELL), "black")
    draw = ImageDraw.Draw(sheet)
    for i, text in enumerate(labels):
        draw.text((i * CELL + 8, 6), text, fill="white")
    for r, frame in enumerate(middles):
        for i, column in enumerate(columns.values()):
            sheet.paste(column[frame].resize((CELL, CELL), Image.Resampling.LANCZOS), (i * CELL, 24 + r * CELL))
        draw.text((4, 24 + r * CELL + 4), rows[r], fill="red")
    sheet.save(run / "sheet.png")
    with (run / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ("sequence", "held_out", "variant", "frames", "line_f"))
        writer.writeheader()
        writer.writerows(scores)
    def weighted(rows):
        return "-" if not rows else f"{sum(r['line_f'] * r['frames'] for r in rows) / sum(r['frames'] for r in rows):.3f}"

    lines = ["| Variant | Line F, trained shots | Line F, held-out shots |", "| --- | --- | --- |"]
    for variant in variants:
        mine = [s for s in scores if s["variant"] == variant]
        lines.append(f"| {'Base Wan' if variant == 'base' else variant} | "
                     f"{weighted([s for s in mine if not s['held_out']])} | {weighted([s for s in mine if s['held_out']])} |")
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote replay.mp4 ({len(columns['Source drawing'])} frames), sheet.png and scores.csv to {run}")


def main():
    from pipeline.env import PROJECT_ROOT

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("export", "render", "sheets"))
    parser.add_argument("--replay", type=Path, required=True, help="Exported span, e.g. outputs/plan3/replay-v1")
    parser.add_argument("--run", type=Path, help="Render directory (render, sheets)")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--sequences", default=",".join(SEQUENCES), help="Consecutive training shots (export)")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--hands", action="store_true", help="Draw synthetic hands (match the checkpoint's dataset)")
    parser.add_argument("--variants", default="base,step-300,step-500")
    parser.add_argument("--checkpoints", type=Path, default=Path("outputs/plan3/train-v2"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        if args.command == "export":
            manifest = export(args.data, args.replay, [s.strip() for s in args.sequences.split(",") if s.strip()],
                              args.size, args.hands)
            seconds = manifest["frames"] / manifest["fps"]
            filled = sum(r["face_frames_filled"] for r in manifest["shots"])
            print(f"Wrote {len(manifest['shots'])} shots, {manifest['frames']} frames ({seconds:.1f} s), "
                  f"{filled} frames with a neighbour's face crop, to {args.replay}")
            return
        if args.run is None:
            parser.error("--run is required")
        if args.command == "render":
            render(args.run, args.replay, [v.strip() for v in args.variants.split(",") if v.strip()],
                   args.checkpoints, args.seed)
        else:
            sheets(args.run, args.replay)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
