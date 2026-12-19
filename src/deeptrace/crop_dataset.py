"""Crop the faces of every FaceForensics++ and DFD video.

uv run python -m deeptrace.crop_dataset data/ffpp data/crops

Which faces are kept in each sampled frame:
- FF++ fakes: the face that was changed. Frames where no face changed are skipped.
- FF++ originals: the same person, found by comparing with the Deepfakes version.
- DFD: every face, because we can't tell which one was changed.

videos.jsonl gets one line per finished video, so an interrupted run continues
where it stopped.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2

from deeptrace.faces import CropSettings, FaceDetector
from deeptrace.faces.changed import changed_face
from deeptrace.faces.crop import crop_face
from deeptrace.faces.video import iter_frames, video_info
from deeptrace.splits import SPLITS, Video, dfd_videos, ffpp_videos

SETTINGS = CropSettings()
MAX_FACES = 5  # per DFD frame

_detector: FaceDetector


def _is_dfd(video: Video) -> bool:
    return "actors" in video.path.parts or video.method == "DeepFakeDetection"


def _init_worker() -> None:
    global _detector
    cv2.setNumThreads(1)  # one process per core is faster than sharing threads
    _detector = FaceDetector()


def _faces_per_frame(video: Video, detector: FaceDetector):
    """Yield (frame_index, frame, faces to keep) for each sampled frame."""
    n = SETTINGS.num_frames
    if video.compare_to is None:
        for index, _, frame in iter_frames(video.path, n):
            yield index, frame, detector.detect(frame)[:MAX_FACES]
        return
    # Face2Face clips can be longer than the original: stop where it ends.
    first = min(video_info(video.path).frame_count, video_info(video.compare_to).frame_count)
    pairs = zip(
        iter_frames(video.path, n, first), iter_frames(video.compare_to, n, first), strict=True
    )
    for (index, _, frame), (_, _, other) in pairs:
        face = changed_face(frame, other, detector.detect(frame))
        yield index, frame, [face] if face else []


def crop_video(video: Video, out: Path, detector: FaceDetector) -> dict:
    """Save the face crops of one video and return its line for videos.jsonl."""
    dataset = "dfd" if _is_dfd(video) else "ffpp"
    folder = Path(dataset) / video.split / video.method / video.path.stem
    (out / folder).mkdir(parents=True, exist_ok=True)
    frames, crops = 0, []
    for index, frame, faces in _faces_per_frame(video, detector):
        frames += 1
        for rank, face in enumerate(faces):
            name = folder / f"f{index:06d}_face{rank}.png"
            image = crop_face(frame, face, SETTINGS.margin, SETTINGS.size)
            if not cv2.imwrite(str(out / name), image):
                raise OSError(f"Could not write {out / name}")
            crops.append({"crop": str(name), "frame_index": index, **face.to_dict()})
    return {
        "video": str(video.path),
        "dataset": dataset,
        "split": video.split,
        "fake": video.fake,
        "method": video.method,
        "source_ids": video.source_ids,
        "frames_sampled": frames,
        "crops": crops,
    }


def _crop_job(job: tuple[Video, Path]) -> dict:
    return crop_video(*job, _detector)


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop faces from FaceForensics++ and DFD")
    parser.add_argument("root", type=Path, help="Folder with the downloaded videos")
    parser.add_argument("out", type=Path, help="Output folder")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    videos = [v for s in SPLITS for v in ffpp_videos(args.root, s)] + dfd_videos(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    index_path = args.out / "videos.jsonl"
    done = set()
    if index_path.exists():
        done = {json.loads(line)["video"] for line in index_path.read_text().splitlines()}
    jobs = [(v, args.out) for v in videos if str(v.path) not in done]
    print(f"{len(jobs)} videos to crop, {len(done)} already done", flush=True)

    with Pool(args.workers, _init_worker) as pool, index_path.open("a") as index:
        for i, row in enumerate(pool.imap_unordered(_crop_job, jobs), 1):
            index.write(json.dumps(row) + "\n")
            index.flush()
            if i % 500 == 0:
                print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
