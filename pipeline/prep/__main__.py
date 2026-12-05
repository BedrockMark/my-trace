"""CLI: uv run python -m pipeline.prep build|report"""
import argparse
from pathlib import Path

from pipeline.prep.manifest import build, read_manifest, report


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m pipeline.prep")
    ap.add_argument("command", choices=["build", "report"])
    ap.add_argument("--videos", type=Path, default=Path("data/videos.yaml"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--allow-reindex", action="store_true", help="rebuild even if existing ids would shift")
    args = ap.parse_args()
    if args.command == "build":
        rows = build(args.videos, args.out, args.allow_reindex)
        print(f"wrote {len(rows)} rows to {args.out / 'manifest.jsonl'}")
    else:
        md = report(read_manifest(args.out / "manifest.jsonl"))
        (args.out / "REPORT.md").write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
