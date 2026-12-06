"""Render the held-out close-up and rig wave with base Wan and the step-120 LoRA."""

import argparse
import csv
from pathlib import Path

import av
from PIL import Image, ImageDraw

from train.animate_models import MODELS_DIR, MODEL_FILES, check_model_files
from train.animate_probe import MODEL


ROOT = Path("outputs/plan3")
CHECKPOINT = ROOT / "train-v1/step-120.safetensors"
# Fixed framing for held-out sequence s057, in the 384px dataset coordinates.
CLOSE_UP_BOX = (78, 180, 282, 384)
REFERENCE_BOX = (4, 156, 232, 384)
RENDER_SIZE = 512
LEAD_IN = 4  # held frames rendered before each shot and dropped (one VAE latent)


def close_up_motion(frames):
    # Two forward/backward passes. Avoid dwelling at the turnarounds.
    cycle = list(frames) + list(frames[-2:0:-1])
    return cycle * 2 + [frames[0]]


def read_video(path, count, size):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != 16 or (stream.width, stream.height) != (size, size):
            raise ValueError(f"Unexpected frame rate or dimensions in {path}")
        frames = [frame.to_image().convert("RGB") for frame in container.decode(stream)]
    if len(frames) != count:
        raise ValueError(f"Expected {count} frames in {path}, found {len(frames)}")
    return frames


def read_shots():
    dataset = ROOT / "dataset"
    with (dataset / "holdout.csv").open(encoding="utf-8", newline="") as stream:
        row, = [row for row in csv.DictReader(stream)
                if row["video"].startswith("holdout/40931624627/s057/")]
    shots = {}
    for name, directory, count in [
        ("close-up", (dataset / row["video"]).parent, 9),
        ("wave", ROOT / "rig/wave", 33),
    ]:
        with Image.open(directory / "src_ref.png") as image:
            reference = image.convert("RGB")
        pose = read_video(directory / "src_pose.mp4", count, 384)
        face = read_video(directory / "src_face.mp4", count, 512)
        target = read_video(dataset / row["video"], count, 384) if name == "close-up" else [reference] * count
        if name == "close-up":
            pose = close_up_motion([frame.crop(CLOSE_UP_BOX) for frame in pose])
            target = close_up_motion([frame.crop(CLOSE_UP_BOX) for frame in target])
            face = close_up_motion(face)
            reference = reference.crop(REFERENCE_BOX)
        reference = reference.resize((RENDER_SIZE, RENDER_SIZE), Image.Resampling.LANCZOS)
        pose = [frame.resize(reference.size, Image.Resampling.BILINEAR) for frame in pose]
        shots[name] = (dict(prompt=row["prompt"], input_image=reference,
                            animate_pose_video=pose, animate_face_video=face), target)
    return shots


def panel_frames(columns, labels):
    """Yield frames that place each column's image side by side under a label row."""
    if len(columns) != len(labels) or len({len(column) for column in columns}) != 1:
        raise ValueError("Comparison frame counts differ")
    for frames in zip(*columns):
        size = frames[-1].width
        canvas = Image.new("RGB", (len(frames) * size, size + 32))
        draw = ImageDraw.Draw(canvas)
        for i, (image, label) in enumerate(zip(frames, labels)):
            canvas.paste(image.resize((size, size), Image.Resampling.LANCZOS), (i * size, 32))
            draw.text((i * size + 12, 9), label, fill="white")
        yield canvas


def comparison_frames(pose, reference, base, adapter, reference_label):
    return panel_frames([pose, reference, base, adapter],
                        ["Input pose", reference_label, "Base Wan", "Step 120"])


def save_video(path, frames):
    partial = path.with_suffix(".partial.mp4")
    with av.open(str(partial), "w") as container:
        stream = container.add_stream("libx264", rate=16)
        frames = iter(frames)
        first = next(frames)
        stream.width, stream.height = first.size
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "16"}
        container.mux(stream.encode(av.VideoFrame.from_image(first)))
        for image in frames:
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode())
    partial.replace(path)


def load_pipeline():
    """Load base Wan2.2-Animate with CPU offload and LoRA hot loading on one GPU."""
    import torch
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

    check_model_files(MODELS_DIR)
    dtype = torch.bfloat16
    memory = dict(offload_device="cpu", offload_dtype=dtype, onload_device="cuda",
                  onload_dtype=dtype, preparing_device="cuda", preparing_dtype=dtype,
                  computation_device="cuda", computation_dtype=dtype)
    converted = "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
    shards = [str(MODELS_DIR / MODEL / f) for f in MODEL_FILES[MODEL]]
    configs = [ModelConfig(path=shards, **memory)]
    configs.extend(ModelConfig(path=str(MODELS_DIR / converted / f), **memory)
                   for f in MODEL_FILES[converted])
    tokenizer = MODELS_DIR / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
    pipe = WanVideoPipeline.from_pretrained(torch_dtype=dtype, device="cuda", model_configs=configs,
                                            tokenizer_config=ModelConfig(path=str(tokenizer)))
    # The pinned DiffSynth offload map omits the standalone EqualConv2d
    # at the end of EncoderApp and the Direction projection that follows it.
    motion = pipe.animate_adapter.motion_encoder
    motion.enc.net_app.convs[-1].to(pipe.device)
    motion.dec.direction.to(pipe.device)
    return pipe


def generate(pipe, inputs, count, seed):
    """Render `count` frames; Animate reserves one latent (four video frames) for the reference.

    The causal VAE decodes the first video frame from a latent of its own, and that frame came
    out washed out in every gate render. A held lead-in of LEAD_IN copies of the first pose and
    face frame absorbs it and is dropped from the result.
    """
    inputs = dict(inputs)
    for key in ("animate_pose_video", "animate_face_video"):
        inputs[key] = [inputs[key][0]] * LEAD_IN + list(inputs[key])
    frames = pipe(**inputs, seed=seed, height=RENDER_SIZE, width=RENDER_SIZE,
                  num_frames=LEAD_IN + count + 4, num_inference_steps=32, cfg_scale=1, tiled=True)
    if len(frames) != LEAD_IN + count:
        raise ValueError(f"Expected {LEAD_IN + count} generated frames, got {len(frames)}")
    return frames[LEAD_IN:]


def run(out, seed):
    shots = read_shots()
    check_model_files(MODELS_DIR)
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    out.mkdir(parents=True, exist_ok=False)
    pipe = load_pipeline()
    base = {}
    for variant in ("base", "step-120"):
        if variant == "step-120":
            pipe.load_lora(pipe.dit, str(CHECKPOINT), alpha=1)
            if not any(getattr(module, "lora_A_weights", []) for module in pipe.dit.modules()):
                raise RuntimeError("No step-120 LoRA weights attached to the DiT")
        for name, (inputs, target) in shots.items():
            print(f"Rendering {variant} / {name}, seed {seed}", flush=True)
            frames = generate(pipe, inputs, len(target), seed)
            if variant == "base":
                base[name] = frames
            else:
                label = "Held-out drawing" if name == "close-up" else "Character reference"
                panels = comparison_frames(inputs["animate_pose_video"], target, base[name], frames, label)
                save_video(out / f"{name}.mp4", panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.out, args.seed)
