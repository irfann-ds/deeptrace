import pytest

from deeptrace.faces.video import iter_frames, sample_frame_indices, video_info


@pytest.mark.parametrize(
    ("frame_count", "num_frames", "expected"),
    [
        (10, 2, [2, 7]),
        (100, 4, [12, 37, 62, 87]),
        (5, 10, [0, 1, 2, 3, 4]),  # short video: every frame
        (0, 8, []),
        (10, 0, []),
    ],
)
def test_sample_frame_indices(frame_count, num_frames, expected):
    assert sample_frame_indices(frame_count, num_frames) == expected


def test_indices_are_sorted_unique_and_in_range():
    idx = sample_frame_indices(1000, 32)
    assert len(idx) == 32
    assert idx == sorted(set(idx))
    assert 0 < idx[0] and idx[-1] < 999  # avoids the very first and last frame


def test_video_info(astronaut_video):
    info = video_info(astronaut_video)
    assert info.frame_count == 20
    assert info.fps == pytest.approx(10)
    assert (info.width, info.height) == (512, 512)
    assert info.duration_s == pytest.approx(2.0)


def test_iter_frames_returns_requested_frames(astronaut_video):
    frames = list(iter_frames(astronaut_video, num_frames=4))
    assert [i for i, _, _ in frames] == sample_frame_indices(20, 4)
    for index, t, frame in frames:
        assert t == pytest.approx(index / 10)
        assert frame.shape == (512, 512, 3)


def test_unreadable_video_raises(tmp_path):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        video_info(bad)
