"""A fake crop must show the face that was changed, not a bystander."""

import numpy as np
import pytest

from deeptrace.faces.changed import changed_face, match_original
from deeptrace.faces.types import Face

BIG = Face((10, 10, 100, 120), np.zeros((5, 2)), 0.9)
SMALL = Face((150, 30, 40, 50), np.zeros((5, 2)), 0.9)


@pytest.fixture
def original():
    return np.random.default_rng(0).integers(40, 200, (160, 220, 3), dtype=np.uint8)


def change(frame, face, amount):
    x, y, w, h = face.box
    out = frame.copy()
    out[y : y + h, x : x + w] += np.uint8(amount)
    return out


def test_picks_the_changed_face_even_if_smaller(original):
    assert changed_face(change(original, SMALL, 30), original, [BIG, SMALL]) is SMALL


def test_compression_noise_is_not_a_change(original):
    assert changed_face(change(original, BIG, 2), original, [BIG, SMALL]) is None
    assert changed_face(original, original, []) is None


def test_trimmed_fakes_are_lined_up(original):
    fake = change(original, SMALL, 30)[:, 8:-8]
    shifted = Face((SMALL.box[0] - 8, *SMALL.box[1:]), SMALL.landmarks, 0.9)
    bystander = Face((BIG.box[0] - 8, *BIG.box[1:]), BIG.landmarks, 0.9)
    assert changed_face(fake, original, [bystander, shifted]) is shifted


def test_frames_of_different_height_are_rejected(original):
    with pytest.raises(ValueError, match="don't match"):
        match_original(original[:-10], original)
