"""Build data/manifest.jsonl: one row per held drawing, tagged and cleaned.

Rules (plan 1, Task 4):
- drop_reason: black_card (mean < 30), end_card (t >= end_card_start_s),
  text_over_figure (typed-text mask covers > 15 % of the figure bbox);
- shot from figure-bbox height ratio r: < 0.45 full, < 0.8 medium, else close_up;
  touching >= 3 frame edges -> close_up, all 4 -> extreme_close_up; no bbox -> full;
- new sequence when the max block diff to the previous drawing exceeds 40 (a cut);
- rebuild keeps caption, expression, and shot when shot_source == "review".
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import yaml

from pipeline.env import PROJECT_ROOT
from pipeline.prep.segment import block_diff, find_duplicates, is_black_card, segment_video, signature
from pipeline.prep.subtitles import figure_bbox, remove_typed_text

TEXT_OVER_FIGURE = 0.15
CUT_DIFF = 40.0
EDGE_MARGIN = 2


@dataclass
class ManifestRow:
    id: str
    video_id: str
    index: int
    start_frame: int
    hold_frames: int
    fps: float
    image_path: str
    character: str
    status: str  # train | reserve | dropped
    drop_reason: str | None
    duplicate_of: str | None
    shot: str  # full | medium | close_up | extreme_close_up
    shot_source: str  # auto | review
    sequence_id: str
    caption: str = ""
    expression: str = ""


def read_manifest(path: Path) -> list[ManifestRow]:
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ManifestRow(**json.loads(line)) for line in lines if line.strip()]


def write_manifest(rows: list[ManifestRow], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


def drop_reason(black: bool, t: float, end_card_start_s: float | None, overlap: float) -> str | None:
    if black:
        return "black_card"
    if end_card_start_s is not None and t >= end_card_start_s:
        return "end_card"
    if overlap > TEXT_OVER_FIGURE:
        return "text_over_figure"
    return None


def shot_from_bbox(bbox: tuple[int, int, int, int] | None, width: int, height: int) -> str:
    if bbox is None:
        return "full"
    x0, y0, x1, y1 = bbox
    edges = sum([
        x0 <= EDGE_MARGIN, y0 <= EDGE_MARGIN,
        x1 >= width - EDGE_MARGIN, y1 >= height - EDGE_MARGIN,
    ])
    if edges == 4:
        return "extreme_close_up"
    r = (y1 - y0) / height
    if r >= 0.8 or edges >= 3:
        return "close_up"
    if r >= 0.45:
        return "medium"
    return "full"


def _merge_review(row: ManifestRow, old: ManifestRow | None) -> ManifestRow:
    if old is None:
        return row
    row.caption, row.expression = old.caption, old.expression
    if old.shot_source == "review":
        row.shot, row.shot_source = old.shot, "review"
    return row


def _video_path(file: str) -> Path:
    p = Path(file)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _check_indices(vid: str, drawings, previous: dict[str, "ManifestRow"]) -> None:
    """Refuse to rebuild when existing ids would now name different holds (review work is keyed by id)."""
    new = {f"{vid}/{d.index:04d}": d.start_frame for d in drawings}
    moved = sorted(
        rid for rid, r in previous.items()
        if r.video_id == vid and new.get(rid) != r.start_frame
    )
    if moved:
        raise ValueError(
            f"{vid}: segmentation changed for {len(moved)} existing ids ({', '.join(moved[:5])}...); "
            "skeletons, corrections and review fields are keyed by id. Re-run with allow_reindex "
            "(--allow-reindex) only after migrating or discarding that review work."
        )


def build(videos_yaml: Path, out_dir: Path, allow_reindex: bool = False) -> list[ManifestRow]:
    """Segment, clean and tag every video; write images and out_dir/manifest.jsonl."""
    out_dir = Path(out_dir)
    manifest = out_dir / "manifest.jsonl"
    previous = {r.id: r for r in read_manifest(manifest)}
    videos = yaml.safe_load(Path(videos_yaml).read_text(encoding="utf-8"))
    segmented = []
    for video in videos:
        vid = str(video["id"])
        drawings = segment_video(_video_path(video["file"]), vid)
        if not allow_reindex:
            _check_indices(vid, drawings, previous)
        segmented.append((video, vid, drawings))
    rows: list[ManifestRow] = []
    for video, vid, drawings in segmented:
        black = [is_black_card(d.image) for d in drawings]
        cleaned = [(d.image, 0.0) if b else remove_typed_text(d.image) for d, b in zip(drawings, black)]
        # Duplicates on the cleaned images, so a replay under a different subtitle still matches.
        dups = find_duplicates([replace(d, image=c) for d, (c, _) in zip(drawings, cleaned)])
        img_dir = out_dir / "drawings" / vid
        img_dir.mkdir(parents=True, exist_ok=True)
        seq, prev_sig = 0, None
        for d, is_black, (clean, overlap) in zip(drawings, black, cleaned):
            sig = signature(d.image)
            if prev_sig is not None and block_diff(prev_sig, sig) > CUT_DIFF:
                seq += 1
            prev_sig = sig

            image_path = img_dir / f"{d.index:04d}.png"
            cv2.imwrite(str(image_path), clean)

            reason = drop_reason(is_black, d.start_frame / d.fps, video.get("end_card_start_s"), overlap)
            h, w = clean.shape[:2]
            row = ManifestRow(
                id=f"{vid}/{d.index:04d}",
                video_id=vid,
                index=d.index,
                start_frame=d.start_frame,
                hold_frames=d.hold_frames,
                fps=d.fps,
                image_path=image_path.as_posix(),
                character=video["character"],
                status="dropped" if reason else video["status"],
                drop_reason=reason,
                duplicate_of=f"{vid}/{dups[d.index]:04d}" if d.index in dups else None,
                shot=shot_from_bbox(None if is_black else figure_bbox(clean), w, h),
                shot_source="auto",
                sequence_id=f"{vid}/s{seq:03d}",
            )
            rows.append(_merge_review(row, previous.get(row.id)))
    write_manifest(rows, manifest)
    return rows


def report(rows: list[ManifestRow]) -> str:
    by_cell = Counter((r.character, r.status, r.shot) for r in rows)
    drops = Counter(r.drop_reason for r in rows if r.drop_reason)
    usable = [r for r in rows if r.status != "dropped" and r.duplicate_of is None]
    train = [r for r in usable if r.status == "train"]
    lines = [
        "# Data report",
        "",
        f"- drawings: {len(rows)} from {len({r.video_id for r in rows})} videos",
        f"- train drawings (non-duplicate): {len(train)}",
        f"- reserve drawings (non-duplicate): {sum(r.status == 'reserve' for r in usable)}",
        f"- duplicates: {sum(r.duplicate_of is not None for r in rows)}",
        f"- dropped: {dict(sorted(drops.items()))}",
        f"- train sequences: {len({r.sequence_id for r in train})}",
        "",
        "## By character / status / shot (all rows, duplicates included)",
        "",
        "| character | status | shot | count |",
        "|---|---|---|---|",
    ]
    lines += [f"| {c} | {s} | {sh} | {n} |" for (c, s, sh), n in sorted(by_cell.items())]
    lines += ["", "## Per video", "", "| video | character | drawings | usable | duplicates | dropped |", "|---|---|---|---|---|---|"]
    for vid in dict.fromkeys(r.video_id for r in rows):
        vr = [r for r in rows if r.video_id == vid]
        lines.append(
            f"| {vid} | {vr[0].character} | {len(vr)} | "
            f"{sum(r in usable for r in vr)} | {sum(r.duplicate_of is not None for r in vr)} | "
            f"{sum(r.status == 'dropped' for r in vr)} |"
        )
    lines += ["", "## Train by shot (non-duplicate)", "", "| shot | count |", "|---|---|"]
    lines += [f"| {s} | {n} |" for s, n in sorted(Counter(r.shot for r in train).items())]
    labelled = [r for r in train if r.expression]
    if labelled:
        lines += ["", "## Train by expression", "", "| expression | count |", "|---|---|"]
        lines += [f"| {e} | {n} |" for e, n in sorted(Counter(r.expression for r in labelled).items())]
    return "\n".join(lines) + "\n"
