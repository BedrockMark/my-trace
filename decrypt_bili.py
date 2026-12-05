"""Decrypt Bilibili PC client cache folders under reference/ and place results in reference/.

Each cache .m4s file starts with a 9-byte "000000000" prefix; stripping it yields a
valid fMP4 stream. Video and audio are written as <cid>.mp4 / <cid>.m4a.
If ffmpeg is on PATH, they are additionally merged into <cid>.mp4 (stream copy, audio file removed).
"""
import shutil
import subprocess
import sys
from pathlib import Path

PREFIX = b"000000000"
ROOT = Path(__file__).resolve().parent / "reference"


def strip_prefix(src: Path) -> bytes:
    data = src.read_bytes()
    if data.startswith(PREFIX):
        data = data[len(PREFIX):]
    if data[4:8] != b"ftyp":
        raise ValueError(f"{src} is not a valid MP4 after decryption")
    return data


def track_kind(data: bytes) -> str:
    head = data[:4096]
    if b"hdlr" in head:
        i = head.index(b"hdlr")
        handler = head[i + 12:i + 16]
        if handler == b"vide":
            return "video"
        if handler == b"soun":
            return "audio"
    return "unknown"


def process(folder: Path, ffmpeg: str | None) -> None:
    base = folder.name

    streams = {}
    for m4s in sorted(folder.glob("*.m4s")):
        data = strip_prefix(m4s)
        streams[track_kind(data)] = data
    video, audio = streams.get("video"), streams.get("audio")
    if video is None and audio is None:
        print(f"[skip] {folder.name}: no decodable m4s")
        return

    out_v = ROOT / f"{base}.mp4"
    out_a = ROOT / f"{base}.m4a"
    if video is not None:
        out_v.write_bytes(video)
    if audio is not None:
        out_a.write_bytes(audio)

    if ffmpeg and video is not None and audio is not None:
        out = ROOT / f"{base}.merged.mp4"
        r = subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(out_v), "-i", str(out_a),
             "-c", "copy", str(out)],
        )
        if r.returncode == 0:
            out_a.unlink()
            out.replace(out_v)
            print(f"[ok] {out_v.name}")
            return
        print(f"[warn] ffmpeg merge failed for {folder.name}, keeping separate streams")
    print(f"[ok] {base} (separate video/audio)")


def main() -> int:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ffmpeg not found: writing separate video/audio files.")
    for folder in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        try:
            process(folder, ffmpeg)
        except Exception as e:  # keep going on other folders
            print(f"[error] {folder.name}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
