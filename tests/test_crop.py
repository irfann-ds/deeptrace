import numpy as np
import pytest

from deeptrace.faces import Face, crop_face


def make_face(x=40.0, y=40.0, w=20.0, h=20.0) -> Face:
    """A fake detection with plausible landmarks."""
    landmarks = np.array(
        [
            [x + 5, y + 7],
            [x + 15, y + 7],
            [x + 10, y + 12],
            [x + 6, y + 16],
            [x + 14, y + 16],
        ]
    )
    return Face(box=(x, y, w, h), landmarks=landmarks, score=0.99)


@pytest.fixture
def gradient() -> np.ndarray:
    """100x100 BGR image whose pixel values encode their position."""
    ys, xs = np.mgrid[0:100, 0:100]
    return np.dstack([xs, ys, np.zeros_like(xs)]).astype(np.uint8)


def test_output_is_square_at_requested_size(gradient):
    crop = crop_face(gradient, make_face(), size=64)
    assert crop.shape == (64, 64, 3)
    assert crop.dtype == np.uint8


def test_native_size_crop_is_an_exact_copy(gradient):
    # Face box 20x20 at (40, 40), margin 1.5 -> 30x30 square centered at (50, 50).
    crop = crop_face(gradient, make_face(), margin=1.5, size=None)
    assert crop.shape == (30, 30, 3)
    np.testing.assert_array_equal(crop, gradient[35:65, 35:65])


def test_crop_outside_image_is_padded_black(gradient):
    face = make_face(x=-10, y=-10)  # face partly off the top-left corner
    crop = crop_face(gradient, face, margin=1.0, size=None)
    assert crop.shape == (20, 20, 3)
    assert crop[:10, :10].sum() == 0  # off-image part is black
    np.testing.assert_array_equal(crop[10:, 10:], gradient[0:10, 0:10])


def test_invalid_margin_rejected(gradient):
    with pytest.raises(ValueError):
        crop_face(gradient, make_face(), margin=0)
