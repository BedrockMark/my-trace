"""Read project settings from the `.env` file at the project root."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path = Path(".env")) -> dict[str, str]:
    """Parse KEY=VALUE lines; blanks and '#' comments are ignored, values may contain spaces."""
    env: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip()
    return env


def require(key: str) -> str:
    """Return a setting from the project `.env`; KeyError naming the key if missing."""
    env = load_env(PROJECT_ROOT / ".env")
    if key not in env:
        raise KeyError(f"{key} not set in {PROJECT_ROOT / '.env'}")
    return env[key]
