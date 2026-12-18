"""Command-line tools.

uv run deeptrace extract-faces photo.jpg clip.mp4 --out crops/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import cv2

from deeptrace.faces import CropSettings, FaceDetector, extract_faces
from deeptrace.faces.pipeline import IMAGE_EXTS, VIDEO_EXTS


def _collect_inputs(paths: list[Path]) -> list[Path]:
    """Expand folders into the image and video files they contain.

    Folders we are not allowed to read are reported instead of silently skipped
    (on macOS, for example, the Photos library is protected).
    """
    exts = IMAGE_EXTS | VIDEO_EXTS
    files: list[Path] = []
    for p in paths:
        if p.is_file():
            files.append(p)
            continue
        if not p.is_dir():
            raise SystemExit(f"Not found: {p}")

        unreadable: list[str] = []
        found: list[Path] = []

        def note_error(err: OSError, bad: list[str] = unreadable) -> None:
            bad.append(str(err.filename))

        for root, _dirs, names in os.walk(p, onerror=note_error):
            found.extend(Path(root) / n for n in names if Path(n).suffix.lower() in exts)
        for folder in unreadable:
            logging.warning("Permission denied, skipped: %s", folder)
        if unreadable:
            logging.warning(
                "macOS protects some folders, such as the Photos library. "
                "Export the photos to a normal folder first (Photos > File > Export)."
            )
        if not found:
            logging.warning("No images or videos found in %s", p)
        files.extend(sorted(found))
    return files


def _crop_name(stem: str, frame_index: int | None, rank: int) -> str:
    frame = "img" if frame_index is None else f"f{frame_index:06d}"
    return f"{stem}_{frame}_face{rank}.png"


def cmd_extract_faces(args: argparse.Namespace) -> int:
    settings = CropSettings(
        margin=args.margin,
        size=None if args.size == 0 else args.size,
        max_faces=args.max_faces,
        num_frames=args.frames,
    )
    files = _collect_inputs(args.inputs)
    if not files:
        logging.error("Nothing to process: no image or video files in the given inputs.")
        return 1

    detector = FaceDetector(score_threshold=args.min_score)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    with (out_dir / "faces.jsonl").open("a", encoding="utf-8") as index:
        for path in files:
            try:
                crops = extract_faces(path, detector, settings)
            except ValueError as e:
                logging.error("%s", e)
                continue
            for crop in crops:
                name = _crop_name(path.stem, crop.frame_index, crop.extra["face_rank"])
                # PNG is lossless: saving as JPEG would add compression artifacts
                # on top of the ones we are trying to detect.
                cv2.imwrite(str(out_dir / name), crop.image)
                index.write(json.dumps({"crop": name, **crop.to_dict()}) + "\n")
            total += len(crops)
            print(f"{path}: {len(crops)} face crop(s)")

    print(f"Saved {total} crop(s) from {len(files)} file(s) to {out_dir}")
    if total == 0:
        logging.error("No faces were found in any of the files.")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="deeptrace", description="DeepTrace tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract-faces", help="Detect and save face crops from images/videos")
    p.add_argument("inputs", nargs="+", type=Path, help="Image/video files or folders")
    p.add_argument("--out", type=Path, required=True, help="Output folder for crops")
    p.add_argument("--frames", type=int, default=32, help="Frames sampled per video")
    p.add_argument("--size", type=int, default=224, help="Crop size in px (0 = native)")
    p.add_argument("--margin", type=float, default=1.3, help="Crop size relative to face box")
    p.add_argument("--max-faces", type=int, default=1, help="Faces kept per image/frame")
    p.add_argument("--min-score", type=float, default=0.6, help="Detection confidence 0-1")
    p.set_defaults(func=cmd_extract_faces)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
