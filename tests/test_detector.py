"""Tests that run the real YuNet model on a public-domain photo."""

import cv2
import numpy as np
import pytest

from deeptrace.cli import main
from deeptrace.faces import CropSettings, FaceDetector, extract_faces
from deeptrace.faces.pipeline import read_image

pytestmark = pytest.mark.model

# Where the astronaut's face is in the 512x512 photo (checked by eye once).
FACE_CENTER = (223, 120)


def _assert_near_face(face, scale=1.0, tol=25):
    cx, cy = face.center
    assert abs(cx - FACE_CENTER[0] * scale) < tol * scale
    assert abs(cy - FACE_CENTER[1] * scale) < tol * scale


def test_finds_the_face(detector, astronaut):
    faces = detector.detect(astronaut)
    assert len(faces) == 1
    assert faces[0].score > 0.8
    _assert_near_face(faces[0])
    assert faces[0].landmarks.shape == (5, 2)


def test_no_face_in_blank_image(detector):
    assert detector.detect(np.full((300, 300, 3), 127, np.uint8)) == []


def test_large_image_is_mapped_back_to_original_coordinates(detector, astronaut):
    big = cv2.resize(astronaut, (2048, 2048), interpolation=cv2.INTER_CUBIC)
    faces = detector.detect(big)
    assert len(faces) == 1
    _assert_near_face(faces[0], scale=4.0)


def test_close_up_needs_the_smaller_retry(detector, astronaut):
    # Extreme close-up: the face is bigger than the frame.
    close_up = cv2.resize(astronaut[95:160, 195:255], (1000, 1000), interpolation=cv2.INTER_CUBIC)
    assert FaceDetector(detect_sides=(640,)).detect(close_up) == []  # first pass misses it
    assert len(detector.detect(close_up)) == 1  # the 320 px retry finds it


def test_grayscale_input(detector, astronaut):
    gray = cv2.cvtColor(astronaut, cv2.COLOR_BGR2GRAY)
    assert len(detector.detect(gray)) == 1


def test_phone_photo_rotation_is_applied(tmp_path):
    # Phones often store photos sideways plus an EXIF tag saying how to rotate them.
    from PIL import Image
    from skimage import data

    upright = data.astronaut()[:, :400]  # 512 tall x 400 wide
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees clockwise to display"
    path = tmp_path / "phone.jpg"
    Image.fromarray(upright).rotate(90, expand=True).save(path, exif=exif.tobytes())
    assert read_image(path).shape == (512, 400, 3)


def test_extract_from_image_file(tmp_path, detector, astronaut):
    path = tmp_path / "astronaut.png"
    cv2.imwrite(str(path), astronaut)
    crops = extract_faces(path, detector, CropSettings(size=128))
    assert len(crops) == 1
    assert crops[0].image.shape == (128, 128, 3)
    assert crops[0].frame_index is None


def test_extract_from_video_file(astronaut_video, detector):
    crops = extract_faces(astronaut_video, detector, CropSettings(num_frames=5))
    assert [c.frame_index for c in crops] == [2, 6, 10, 14, 18]
    assert all(c.image.shape == (224, 224, 3) for c in crops)
    # The astronaut drifts right by 2 px per frame, so the face boxes should too.
    xs = [c.face.center[0] for c in crops]
    assert xs == sorted(xs)


def test_cli_writes_crops_and_index(tmp_path, astronaut, astronaut_video):
    image = tmp_path / "photo.png"
    cv2.imwrite(str(image), astronaut)
    out = tmp_path / "crops"

    assert (
        main(
            ["extract-faces", str(image), str(astronaut_video), "--out", str(out), "--frames", "3"]
        )
        == 0
    )

    pngs = sorted(p.name for p in out.glob("*.png"))
    assert len(pngs) == 4  # 1 from the photo + 3 video frames
    assert "photo_img_face0.png" in pngs
    assert len((out / "faces.jsonl").read_text().splitlines()) == 4
