import cv2
import numpy as np
import pytest

from deeptrace.augment import augment
from deeptrace.self_blend import self_blend


@pytest.fixture
def face():
    """A smooth colourful 224px image and face-shaped points in the middle of it."""
    rng = np.random.default_rng(0)
    image = cv2.resize(rng.integers(40, 215, (14, 14, 3), np.uint8), (224, 224))
    angles = np.linspace(0, 2 * np.pi, 478, endpoint=False)
    radius = np.sqrt(np.linspace(0.02, 1, 478))
    points = np.stack(
        [112 + 55 * radius * np.cos(angles * 20), 112 + 70 * radius * np.sin(angles * 20)], 1
    )
    return image, points.astype(np.float32)


def test_blend_changes_the_image_and_keeps_its_format(face):
    image, points = face
    before = image.copy()
    for seed in range(300):
        blended, mask = self_blend(image, points, np.random.default_rng(seed))
        assert blended.shape == image.shape and blended.dtype == np.uint8
        assert mask.shape == (224, 224) and 0 <= mask.min() and mask.max() < 1.001
        assert mask.max() > 0.35, f"seed {seed}: nothing was pasted"
        assert cv2.absdiff(blended, image).max() > 5
    assert np.array_equal(image, before), "the real image must stay untouched"


def test_paste_stays_on_the_face(face):
    image, points = face
    for seed in range(50):
        _, mask = self_blend(image, points, np.random.default_rng(seed))
        corners = [mask[:20, :20], mask[:20, -20:], mask[-20:, :20], mask[-20:, -20:]]
        assert max(c.max() for c in corners) < 0.01


def test_same_seed_gives_same_result(face):
    image, points = face
    a, _ = self_blend(image, points, np.random.default_rng(7))
    b, _ = self_blend(image, points, np.random.default_rng(7))
    c, _ = self_blend(image, points, np.random.default_rng(8))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.array_equal(
        augment(image, np.random.default_rng(7)), augment(image, np.random.default_rng(7))
    )


def test_augment_keeps_format(face):
    image, _ = face
    for seed in range(50):
        out = augment(image, np.random.default_rng(seed))
        assert out.shape == image.shape and out.dtype == np.uint8
