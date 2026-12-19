"""Cropping whole datasets: the changed face for FF++ fakes, every face for DFD."""

import cv2
import numpy as np

from deeptrace.crop_dataset import crop_video
from deeptrace.faces.types import Face
from deeptrace.splits import Video

BIG = Face((10, 10, 100, 120), np.zeros((5, 2)), 0.9)
SMALL = Face((150, 30, 40, 50), np.zeros((5, 2)), 0.9)


class TwoPeople:
    def detect(self, frame):
        return [BIG, SMALL]


def write_video(path, frames, changed_until=0):
    """Flat grey video; SMALL's face is bright in the first `changed_until` frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (224, 160))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((160, 224, 3), 90, np.uint8)
        if i < changed_until:
            frame[30:80, 150:190] = 160
        writer.write(frame)
    writer.release()
    return path


def test_fake_keeps_only_the_changed_face_while_the_original_lasts(tmp_path):
    original = write_video(tmp_path / "001.avi", 10)
    fake = write_video(tmp_path / "001_002.avi", 20, changed_until=8)
    video = Video(fake, "train", True, "Face2Face", ("001", "002"), original)

    row = crop_video(video, tmp_path / "out", TwoPeople())

    assert row["frames_sampled"] == 10  # the original's length, not the fake's 20
    assert [c["frame_index"] for c in row["crops"]] == list(range(8))  # unchanged ones skipped
    assert all(c["box"] == list(SMALL.box) for c in row["crops"])
    assert all((tmp_path / "out" / c["crop"]).is_file() for c in row["crops"])


def test_original_keeps_the_person_who_gets_changed(tmp_path):
    original = write_video(tmp_path / "001.avi", 10)
    fake = write_video(tmp_path / "001_002.avi", 10, changed_until=10)
    row = crop_video(
        Video(original, "train", False, "real", ("001",), fake), tmp_path / "out", TwoPeople()
    )
    assert [c["box"] for c in row["crops"]] == [list(SMALL.box)] * 10


def test_dfd_keeps_every_face(tmp_path):
    path = write_video(tmp_path / "actors" / "01__talk.avi", 3)
    row = crop_video(Video(path, "test", False, "real", ("01",)), tmp_path / "out", TwoPeople())
    assert len(row["crops"]) == 3 * 2
