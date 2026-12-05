import json
from pathlib import Path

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
