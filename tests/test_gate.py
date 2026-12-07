import csv
import json

import av

from PIL import Image
import pytest

from train import gate
from train.animate_compare import save_video


PROMPT = "Pencil cat-ear girl."


def write_video(path, count, size, color="white"):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_video(path, [Image.new("RGB", (size, size), color) for _ in range(count)])


@pytest.fixture
def plan3(tmp_path, monkeypatch):
    root = tmp_path / "plan3"
    monkeypatch.setattr(gate, "ROOT", root)
    monkeypatch.setattr(gate, "DATASET", root / "dataset")
    monkeypatch.setattr(gate, "RIG", root / "rig")
    rows = []
    for shot in gate.SHOTS:
        directory = shot.directory
        count = 9 if shot.held_out else 33
        write_video(directory / "src_pose.mp4", count, 384, "black")
        write_video(directory / "src_face.mp4", count, 512)
        if shot.held_out:
            write_video(directory / "target.mp4", count, 384, "gray")
            rows.append({"video": f"holdout/{shot.source}/target.mp4", "prompt": PROMPT})
        Image.new("RGB", (384, 384), "white").save(directory / "src_ref.png")
    with (root / "dataset/holdout.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["video", "prompt"])
        writer.writeheader()
        writer.writerows(rows)
    return root


def test_every_shot_loads_33_synchronized_frames_at_render_size(plan3):
    assert gate.prompt() == PROMPT
    for shot in gate.SHOTS:
        inputs, target = gate.load_shot(shot, PROMPT)
        assert len(inputs["animate_pose_video"]) == len(inputs["animate_face_video"]) == len(target) == 33
        assert inputs["input_image"].size == inputs["animate_pose_video"][0].size == (512, 512)
    close_up, _ = gate.load_shot(gate.SHOTS[0], PROMPT)
    assert close_up["animate_pose_video"][0].size == (512, 512)


def test_512_datasets_scale_the_close_up_crop(plan3):
    shot = gate.SHOTS[0]
    for name in ("src_pose.mp4", "target.mp4"):
        write_video(shot.directory / name, 9, 512, "black" if name == "src_pose.mp4" else "gray")
    Image.new("RGB", (512, 512), "white").save(shot.directory / "src_ref.png")
    inputs, target = gate.load_shot(shot, PROMPT)
    assert len(target) == 33 and inputs["input_image"].size == (512, 512)


def test_six_shots_cover_three_held_out_clips_and_three_rig_shots():
    assert [shot.held_out for shot in gate.SHOTS].count(True) == 3
    assert {shot.name for shot in gate.SHOTS if not shot.held_out} == {"wave", "jump", "side-view"}
    assert len({shot.name for shot in gate.SHOTS}) == 6


def test_held_out_sheet_frames_show_distinct_drawings():
    shot = gate.SHOTS[0]
    order = gate.close_up_motion(list(range(9)))
    assert [order[i] for i in shot.sheet_frames] == [0, 2, 4, 6, 8, 8]


def test_checkpoint_variant_names_are_validated(tmp_path):
    (tmp_path / "step-72.safetensors").write_bytes(b"")
    assert gate.checkpoint_path("base", tmp_path) is None
    assert gate.checkpoint_path("step-72", tmp_path) == tmp_path / "step-72.safetensors"
    with pytest.raises(ValueError):
        gate.checkpoint_path("final", tmp_path)
    with pytest.raises(FileNotFoundError):
        gate.checkpoint_path("step-120", tmp_path)


def test_sheets_order_variants_skip_incomplete_and_keep_verdicts(plan3):
    run = plan3 / "gate-v1"
    for variant in ("step-120", "base", "step-72"):
        for shot in gate.SHOTS:
            write_video(gate.render_path(run, variant, shot), 33, 512)
    write_video(gate.render_path(run, "step-96", gate.SHOTS[0]), 33, 512)
    assert gate.rendered_variants(run) == ["base", "step-72", "step-120"]

    gate.sheets(run)
    sheet = Image.open(run / "sheets/close-up.png")
    assert sheet.size == (5 * gate.CELL, 24 + 6 * gate.CELL)
    assert (run / "videos/wave.mp4").is_file()
    with av.open(str(run / "compare/close-up.mp4")) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height) == (4 * 512, 512 + 32) and stream.frames in (0, 33)
    with (run / "verdicts.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6 * 6 * 2 and {row["variant"] for row in rows} == {"step-72", "step-120"}

    (run / "verdicts.csv").write_text("kept", encoding="utf-8")
    gate.sheets(run)
    assert (run / "verdicts.csv").read_text(encoding="utf-8") == "kept"


def test_comparison_variants_pick_base_mid_and_final():
    assert gate.comparison_variants(["base", "step-300", "step-500"]) == ("base", "step-300", "step-500")
    assert gate.comparison_variants(["base", "step-100", "step-200", "step-300", "step-400", "step-500"])         == ("base", "step-300", "step-500")
    assert gate.comparison_variants(["base", "step-100", "step-200", "step-500"], "step-100")         == ("base", "step-100", "step-500")
    with pytest.raises(ValueError):
        gate.comparison_variants(["base", "step-300", "step-500"], "step-500")
    assert gate.comparison_variants(["base", "step-500"]) == ("base", "step-500")
    with pytest.raises(ValueError):
        gate.comparison_variants(["base", "step-500"], "step-500")
    with pytest.raises(ValueError):
        gate.comparison_variants(["base"])


def test_render_inputs_are_recorded_and_mismatched_resumes_refused(plan3, monkeypatch):
    run = plan3 / "gate-v9"
    gate.check_inputs(run, plan3 / "train")
    recorded = json.loads((run / "inputs.json").read_text(encoding="utf-8"))
    assert recorded["rig"] == (plan3 / "rig").as_posix()
    gate.check_inputs(run, plan3 / "train")  # same inputs resume
    monkeypatch.setattr(gate, "RIG", plan3 / "rig-v2")
    with pytest.raises(ValueError, match="rig: run has"):
        gate.check_inputs(run, plan3 / "train")


def test_runs_without_inputs_json_count_as_default_inputs(plan3, monkeypatch):
    run = plan3 / "gate-v2"
    write_video(gate.render_path(run, "base", gate.SHOTS[0]), 33, 512)
    gate.check_inputs(run, plan3 / "train")
    monkeypatch.setattr(gate, "DATASET", plan3 / "dataset-v3")
    with pytest.raises(ValueError, match="dataset: run has"):
        gate.check_inputs(run, plan3 / "train")


def verdict(variant, ears="y", tail="y", hair="y", face="y", pencil="y", pose="y"):
    return dict(shot="wave", frame="0", variant=variant, ears=ears, tail=tail, hair=hair,
                face=face, pencil=pencil, pose=pose, notes="")


def test_summary_excludes_unobservable_drawings_and_applies_thresholds():
    rows = [verdict("step-120") for _ in range(4)]
    rows.append(verdict("step-120", tail="n"))
    rows.append(verdict("step-120", ears="u", tail="u", hair="u", face="u", pose="u"))
    rows.append(verdict("step-72", tail="n", pose="n", pencil="n"))
    result = gate.summarize(rows)
    assert result["step-120"]["identity"] == [4, 5] and result["step-120"]["identity_pass"]
    assert result["step-120"]["pose"] == [5, 5] and result["step-120"]["pose_pass"]
    assert result["step-72"]["identity"] == [0, 1] and not result["step-72"]["identity_pass"]
    assert not result["step-72"]["pose_pass"] and result["step-72"]["pencil"] == [0, 1]


def test_summary_rejects_unfilled_verdicts():
    with pytest.raises(ValueError, match="y, n or u"):
        gate.summarize([verdict("step-120", tail="")])
