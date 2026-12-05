"""Coverage check for the cat-ear review pass (plan 1, Task 9).

Every non-duplicate cat-ear train row must have a verified|corrected skeleton, every
extended point reviewed (placed, or present with conf 0 = checked and not visible),
a caption and an expression. CLI exits 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline.pose.schema import EXTENDED_NAMES, Skeleton
from pipeline.prep.manifest import ManifestRow

EXPRESSIONS = ("neutral", "happy_closed_eyes", "><", "shocked", "crying", "sleepy", "smug", "other")


def coverage(rows: list[ManifestRow], skels: dict[str, Skeleton]) -> dict:
    c = {"total": len(rows), "verified_or_corrected": 0, "needs_manual": 0, "unverified": 0,
         "missing_extended": 0, "missing_caption": 0, "missing_expression": 0}
    for r in rows:
        s = skels.get(r.id)
        if s is not None and s.status in ("verified", "corrected"):
            c["verified_or_corrected"] += 1
        elif s is not None and s.status == "needs_manual":
            c["needs_manual"] += 1
        else:
            c["unverified"] += 1
        if s is not None and not set(EXTENDED_NAMES) <= set(s.extended):
            c["missing_extended"] += 1
        c["missing_caption"] += not r.caption.strip()
        c["missing_expression"] += r.expression not in EXPRESSIONS
    return c


def failures(c: dict) -> list[str]:
    bad = [k for k in ("needs_manual", "unverified", "missing_extended", "missing_caption", "missing_expression") if c[k]]
    if c["verified_or_corrected"] != c["total"] and "unverified" not in bad:
        bad.append("unverified")
    return bad


def main() -> None:
    from pipeline.pose.review import load_skeletons
    from pipeline.prep.manifest import read_manifest

    ap = argparse.ArgumentParser(prog="python -m pipeline.pose.check")
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    ap.add_argument("--skeletons", type=Path, default=Path("data/skeletons"))
    args = ap.parse_args()
    rows = [r for r in read_manifest(args.manifest)
            if r.character == "cat_ear" and r.status == "train" and r.duplicate_of is None]
    c = coverage(rows, load_skeletons(args.skeletons, rows))
    print(c)
    bad = failures(c)
    if bad:
        print("FAIL:", ", ".join(bad))
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
