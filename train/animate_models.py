"""Stage the Wan Animate probe's model files from a host with ModelScope access."""

import argparse
from pathlib import Path

from train.animate_probe import MODEL, WEIGHTS


MODELS_DIR = Path(".temp/diffsynth-models")
MODEL_FILES = {
    MODEL: tuple(f"diffusion_pytorch_model-{index:05d}-of-00004.safetensors" for index in range(1, 5)),
    "DiffSynth-Studio/Wan-Series-Converted-Safetensors": tuple(
        Path(name).with_suffix(".safetensors").name for name in WEIGHTS if name.endswith(".pth")
    ),
    "Wan-AI/Wan2.1-T2V-1.3B": (
        "google/umt5-xxl/special_tokens_map.json",
        "google/umt5-xxl/spiece.model",
        "google/umt5-xxl/tokenizer.json",
        "google/umt5-xxl/tokenizer_config.json",
    ),
}


def check_model_files(root):
    missing = []
    for repo, files in MODEL_FILES.items():
        for name in files:
            path = root / repo / name
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(f"{repo}/{name}")
    if missing:
        files = "\n  ".join(missing)
        raise ValueError(
            f"Missing or empty Wan model files under {root}:\n  {files}\n"
            "Run python -m train.animate_models from a checkout on a host with ModelScope access."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    root = parser.parse_args().models_dir.resolve()

    from modelscope import snapshot_download

    for repo, files in MODEL_FILES.items():
        snapshot_download(repo, local_dir=str(root / repo), allow_file_pattern=list(files))

    try:
        check_model_files(root)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wan probe model files are ready under {root}")


if __name__ == "__main__":
    main()
