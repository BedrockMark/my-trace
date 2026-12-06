"""Submit a Wan Animate probe or training job from the synced checkout."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from pipeline.env import PROJECT_ROOT, load_env
from train.animate_models import MODELS_DIR, check_model_files
from train.animate_probe import read_dataset


def probe_command(root, dataset, trainer, output):
    dataset, trainer, output = ((root / path).resolve() for path in (dataset, trainer, output))
    for path in (dataset, trainer, output):
        if not path.is_relative_to(root):
            raise ValueError(f"Use paths inside the synced checkout: {path}")
    for path in (dataset, trainer):
        if not path.is_dir():
            raise ValueError(f"Directory does not exist: {path}")
    if output.exists():
        raise ValueError(f"Choose a new run directory: {output}")
    email = load_env(root / ".env").get("EMAIL", "")
    if "@" not in email or any(character.isspace() for character in email):
        raise ValueError("Set EMAIL in the checkout's .env")
    return ["sbatch", "--parsable", f"--chdir={root}", "--mail-type=END,FAIL", f"--mail-user={email}",
            f"--output={root / 'outputs/plan3/slurm-logs/%x-%j.log'}",
            str(root / "train/animate_probe.sbatch"), sys.executable, str(dataset), str(trainer), str(output)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/plan3/dataset"))
    parser.add_argument("--trainer", type=Path, default=Path(".temp/DiffSynth-Studio"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", action="store_true", help="Train on train.csv")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs (with --train)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        command = probe_command(PROJECT_ROOT, args.dataset, args.trainer, args.out)
        if args.train:
            read_dataset((PROJECT_ROOT / args.dataset).resolve(), "train.csv")
            command.insert(2, "--job-name=trace-animate-train")
            if args.epochs < 1:
                raise ValueError("--epochs must be at least 1")
            command += ["--train", "--epochs", str(args.epochs)]
        offline = os.environ.get("DIFFSYNTH_SKIP_DOWNLOAD", "True").lower() == "true"
        if offline:
            command.insert(2, "--export=ALL,DIFFSYNTH_SKIP_DOWNLOAD=True")
        if args.dry_run:
            print(shlex.join("--mail-user=<EMAIL>" if arg.startswith("--mail-user=") else arg for arg in command))
            return
        if offline:
            check_model_files(PROJECT_ROOT / MODELS_DIR)
        (PROJECT_ROOT / "outputs/plan3/slurm-logs").mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            parser.exit(exc.returncode, f"sbatch exited with status {exc.returncode}\n")
        parser.error(str(exc))


if __name__ == "__main__":
    main()
