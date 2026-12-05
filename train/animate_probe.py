"""Measure two LoRA optimizer steps on one NVIDIA L40S using real Animate inputs."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
import runpy
import subprocess
import sys
from time import monotonic

DIFFSYNTH_COMMIT = "32ef37e4fc38400f9fe14b1affd335dad9cdf50d"
MODEL = "Wan-AI/Wan2.2-Animate-14B"
WEIGHTS = ("diffusion_pytorch_model*.safetensors", "models_t5_umt5-xxl-enc-bf16.pth",
           "Wan2.1_VAE.pth", "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth")
MEDIA_KEYS = ("video", "animate_pose_video", "animate_face_video", "src_ref")


def read_probe(root):
    bundle = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    size, frames = bundle["size"], bundle["frames"]
    if bundle["fps"] != 16 or size != 384 or frames != 9:
        raise ValueError("The baseline probe expects the 384×384, 9-frame, 16 fps dataset")
    with (root / "probe.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 2 or len({row.get("video") for row in rows}) != 2:
        raise ValueError("probe.csv must contain two distinct training clips")
    for row in rows:
        if not row.get("prompt") or not all(row.get(key) for key in MEDIA_KEYS):
            raise ValueError("Probe metadata needs target, pose, face, reference and prompt for each clip")
        for key in MEDIA_KEYS:
            path = (root / row[key]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError(f"Probe media outside the dataset: {path}")
            if not path.is_file():
                raise ValueError(f"Probe media missing: {path}")
    return size, frames


def run(args):
    size, frames = read_probe(args.dataset)
    upstream = args.trainer / "examples/wanvideo/model_training/train.py"
    commit = subprocess.check_output(["git", "-C", str(args.trainer), "rev-parse", "HEAD"], text=True).strip()
    if commit != DIFFSYNTH_COMMIT:
        raise ValueError(f"Expected DiffSynth-Studio commit {DIFFSYNTH_COMMIT}, found {commit}")
    sys.path.insert(0, str(args.trainer))

    import torch
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from safetensors.torch import load_file

    accelerator = Accelerator(mixed_precision="no")
    device = accelerator.device
    if device.type != "cuda" or accelerator.num_processes != 1 or torch.cuda.device_count() != 1:
        raise RuntimeError("The probe requires one visible CUDA GPU and one process")
    gpu = torch.cuda.get_device_properties(device)
    if "L40S" not in gpu.name:
        raise RuntimeError(f"Expected an NVIDIA L40S, found {gpu.name}")
    set_seed(0)
    torch.cuda.reset_peak_memory_stats(device)
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    print(f"GPU: {gpu.name}, total bytes: {gpu.total_memory}, DiffSynth: {commit}")

    api = runpy.run_path(str(upstream))
    dataset_class = api["UnifiedDataset"]
    video_operator = dataset_class.default_video_operator(base_path=str(args.dataset), height=size,
                                                         width=size, num_frames=frames)
    face_operator = dataset_class.default_video_operator(base_path=str(args.dataset), height=512,
                                                        width=512, num_frames=frames)
    dataset = dataset_class(base_path=str(args.dataset), metadata_path=str(args.dataset / "probe.csv"),
                            data_file_keys=MEDIA_KEYS, main_data_operator=video_operator,
                            special_operator_map={"animate_face_video": face_operator})

    class AnimateTrainingModule(api["WanTrainingModule"]):
        def get_pipeline_inputs(self, data):
            shared, positive, negative = super().get_pipeline_inputs(data)
            for key in MEDIA_KEYS[:3]:
                if len(data[key]) != frames:
                    raise ValueError(f"Expected {frames} decoded frames in {key}")
            # The default Animate recipe uses the first target frame here.
            shared["input_image"], = data["src_ref"]
            return shared, positive, negative

    steps = []

    class ProbeLogger(api["ModelLogger"]):
        def on_step_end(self, accelerator, model, save_steps=None, **kwargs):
            loss = kwargs["loss"].detach().float().item()
            if not isfinite(loss):
                raise RuntimeError(f"Non-finite loss on step {len(steps) + 1}")
            stats = {"loss": loss, "elapsed_seconds": monotonic() - started,
                     "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)}
            steps.append(stats)
            print(json.dumps({"step": len(steps), **stats}))
            super().on_step_end(accelerator, model, save_steps, **kwargs)

    sources = [f"{MODEL}:{name}" for name in WEIGHTS]
    model = AnimateTrainingModule(model_id_with_origin_paths=",".join(sources),
                                  extra_inputs="animate_pose_video,animate_face_video",
                                  lora_base_model="dit", lora_target_modules="q,k,v,o", lora_rank=8,
                                  use_gradient_checkpointing_offload=True, device="cpu")
    logger = ProbeLogger(str(args.out), remove_prefix_in_ckpt="pipe.dit.", enable_csv_log=True)
    api["launch_training_task"](accelerator, dataset, model, logger, learning_rate=1e-4,
                                num_workers=0, num_epochs=1, save_steps=1, enable_model_cpu_offload=True)
    if len(steps) != 2:
        raise RuntimeError(f"Expected two optimizer steps, recorded {len(steps)}")

    checkpoint = args.out / "step-2.safetensors"
    weights = load_file(str(checkpoint))
    updates = [tensor for name, tensor in weights.items() if ".lora_B." in name]
    if (not updates or not all(torch.isfinite(tensor).all().item() for tensor in weights.values())
            or not any(torch.count_nonzero(tensor).item() for tensor in updates)):
        raise RuntimeError(f"No finite, nonzero LoRA update found in {checkpoint}")
    report = {"gpu": gpu.name, "gpu_total_bytes": gpu.total_memory, "diffsynth_commit": commit,
              "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
              "elapsed_seconds": monotonic() - started, "steps": steps, "checkpoint": checkpoint.name}
    (args.out / "probe-result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dataset", "trainer", "out"):
        parser.add_argument(f"--{flag}", type=lambda value: Path(value).resolve(), required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
