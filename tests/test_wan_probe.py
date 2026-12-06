import json
from pathlib import Path
import shlex
import sys

import pytest

from pipeline.slurm import submit
from train import animate_probe


def test_probe_submission_uses_slurm_job_and_dotenv_email(tmp_path):
    (tmp_path / ".env").write_text("EMAIL=first+jobs@example.org\n")
    script = tmp_path / "train" / "animate_probe.sbatch"
    script.parent.mkdir()
    script.write_text("#!/bin/bash\n")
    for folder in ("dataset", "trainer"):
        (tmp_path / folder).mkdir()
    cmd = submit.probe_command(tmp_path, Path("dataset"), Path("trainer"), Path("runs/probe"))
    assert cmd[0] == "sbatch"
    assert "--mail-type=END,FAIL" in cmd
    assert "--mail-user=first+jobs@example.org" in cmd
    assert not any(arg.startswith("--account") for arg in cmd)
    assert cmd[-3:] == [str(tmp_path / part) for part in ("dataset", "trainer", "runs/probe")]


def test_probe_submits_offline_only_after_all_model_files_are_staged(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text("EMAIL=jobs@example.org\n")
    (tmp_path / "outputs/plan3/dataset").mkdir(parents=True)
    (tmp_path / ".temp/DiffSynth-Studio").mkdir(parents=True)
    monkeypatch.delenv("DIFFSYNTH_SKIP_DOWNLOAD", raising=False)
    monkeypatch.setattr(submit, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["submit", "--out", "outputs/plan3/probe"])
    submitted = []
    monkeypatch.setattr(submit.subprocess, "run", lambda command, **kwargs: submitted.append(command))

    models = tmp_path / ".temp/diffsynth-models"
    files = [
        *(models / f"Wan-AI/Wan2.2-Animate-14B/diffusion_pytorch_model-{index:05d}-of-00004.safetensors"
          for index in range(1, 5)),
        models / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.1_VAE.safetensors",
        models / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors",
        models / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors",
        *(models / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl" / name
          for name in ("special_tokens_map.json", "spiece.model", "tokenizer.json", "tokenizer_config.json")),
    ]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"staged")
    files[3].write_bytes(b"")

    with pytest.raises(SystemExit) as exc:
        submit.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert files[3].name in error
    assert "python -m train.animate_models" in error
    assert submitted == []

    files[3].write_bytes(b"staged")
    submit.main()
    assert len(submitted) == 1
    assert "--export=ALL,DIFFSYNTH_SKIP_DOWNLOAD=True" in submitted[0]


def test_probe_rejects_duplicate_clip_and_paths_outside_the_bundle(tmp_path):
    for name in ("target.mp4", "other.mp4", "pose.mp4", "face.mp4", "ref.png"):
        (tmp_path / name).touch()
    (tmp_path / "bundle.json").write_text(json.dumps({"size": 384, "frames": 9, "fps": 16}))
    csv = tmp_path / "probe.csv"
    line = "target.mp4,pose.mp4,face.mp4,ref.png,caption\n"
    header = "video,animate_pose_video,animate_face_video,src_ref,prompt\n"
    csv.write_text(header + line + line)
    with pytest.raises(ValueError, match="two distinct"):
        animate_probe.read_probe(tmp_path)
    csv.write_text(header + line + line.replace("target.mp4", "../other.mp4"))
    with pytest.raises(ValueError, match="outside"):
        animate_probe.read_probe(tmp_path)
    csv.write_text(header + line + line.replace("target.mp4", "other.mp4"))
    assert animate_probe.read_probe(tmp_path) == (384, 9)


def test_formal_training_checks_full_manifest_and_requests_training_job(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text("EMAIL=jobs@example.org\n")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (tmp_path / "trainer").mkdir()
    (dataset / "bundle.json").write_text(json.dumps({"size": 384, "frames": 9, "fps": 16}))
    for name in ("target.mp4", "other.mp4", "pose.mp4", "face.mp4", "ref.png"):
        (dataset / name).touch()
    (dataset / "train.csv").write_text(
        "video,animate_pose_video,animate_face_video,src_ref,prompt\n"
        "target.mp4,pose.mp4,face.mp4,ref.png,caption\n"
        "other.mp4,pose.mp4,face.mp4,ref.png,caption\n"
        "third.mp4,pose.mp4,face.mp4,ref.png,caption\n"
    )
    monkeypatch.setattr(submit, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["submit", "--train", "--dataset", "dataset", "--trainer", "trainer",
                                     "--out", "runs/train", "--dry-run"])

    with pytest.raises(SystemExit) as exc:
        submit.main()
    assert exc.value.code == 2
    assert "third.mp4" in capsys.readouterr().err

    (dataset / "third.mp4").touch()
    submit.main()
    args = shlex.split(capsys.readouterr().out)
    assert "--job-name=trace-animate-train" in args
    assert args[-3:] == ["--train", "--epochs", "5"]
