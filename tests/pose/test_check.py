import numpy as np

from pipeline.pose.check import coverage, failures
from pipeline.pose.schema import EXTENDED_NAMES, Skeleton
from pipeline.prep.manifest import ManifestRow


def row(i: int, caption="sitting", expression="neutral") -> ManifestRow:
    return ManifestRow(f"v/{i:04d}", "v", i, 0, 3, 30.0, "x.png", "cat_ear", "train", None, None,
                       "full", "auto", "v/s000", caption, expression)


def skel(i: int, status: str, extended=True) -> Skeleton:
    ext = {n: (1.0, 1.0, 1.0) for n in EXTENDED_NAMES} if extended else {}
    ext.pop("tail_mid", None) if extended else None
    if extended:
        ext["tail_mid"] = (0.0, 0.0, 0.0)  # reviewed: not visible
    return Skeleton(f"v/{i:04d}", 1080, 1080, np.ones((20, 3)), ext, status)


def test_check_flags_unverified_and_missing_fields():
    rows = [row(0), row(1), row(2, caption="")]
    skels = {"v/0000": skel(0, "verified"), "v/0001": skel(1, "auto"), "v/0002": skel(2, "corrected")}
    c = coverage(rows, skels)
    assert c == {"total": 3, "verified_or_corrected": 2, "needs_manual": 0, "unverified": 1,
                 "missing_extended": 0, "missing_caption": 1, "missing_expression": 0}
    assert failures(c)


def test_check_flags_unreviewed_extended_points_and_missing_skeletons():
    rows = [row(0), row(1)]
    c = coverage(rows, {"v/0000": skel(0, "verified", extended=False)})
    assert c["missing_extended"] == 1
    assert c["unverified"] == 1  # v/0001 has no skeleton at all


def test_complete_rows_pass():
    c = coverage([row(0)], {"v/0000": skel(0, "verified")})
    assert not failures(c)
