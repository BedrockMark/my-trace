import pytest

from pipeline.env import load_env, require


def test_load_env_parses_values_with_spaces(tmp_path):
    p = tmp_path / ".env"
    p.write_text("# c\nEMAIL=a@b.c\nBLENDER=E:/Program Files/B/blender.exe\n\n")
    env = load_env(p)
    assert env == {"EMAIL": "a@b.c", "BLENDER": "E:/Program Files/B/blender.exe"}


def test_require_missing_key_names_it(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("EMAIL=a@b.c\n")
    monkeypatch.setattr("pipeline.env.PROJECT_ROOT", tmp_path)
    assert require("EMAIL") == "a@b.c"
    with pytest.raises(KeyError, match="NOPE"):
        require("NOPE")
