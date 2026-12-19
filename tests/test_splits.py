"""A video that leaks from train into val or test makes every score look too good."""

from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from deeptrace.splits import FFPP_METHODS, SPLITS, dfd_videos, ffpp_videos

ROOT = Path("ffpp")
DATA = Path(__file__).parents[1] / "data" / "ffpp"
needs_data = pytest.mark.skipif(not DATA.is_dir(), reason="FaceForensics++ is not downloaded")


@pytest.mark.parametrize(("split", "n_real"), [("train", 720), ("val", 140), ("test", 140)])
def test_official_counts(split, n_real):
    videos = ffpp_videos(ROOT, split)
    assert len({v.path for v in videos}) == len(videos)
    counts = Counter(v.method for v in videos)
    assert counts == {"real": n_real, **dict.fromkeys(FFPP_METHODS, n_real)}
    assert all(v.fake == (v.method != "real") and v.split == split for v in videos)


def test_no_source_video_in_two_splits():
    ids = {s: {i for v in ffpp_videos(ROOT, s) for i in v.source_ids} for s in SPLITS}
    for a, b in combinations(SPLITS, 2):
        assert not ids[a] & ids[b], f"{a} and {b} share source videos"
    assert set.union(*ids.values()) == {f"{i:03d}" for i in range(1000)}


def test_dfd_is_test_only(tmp_path):
    real = tmp_path / "original_sequences/actors/c23/videos/01__kitchen_pan.mp4"
    fake = tmp_path / "manipulated_sequences/DeepFakeDetection/c23/videos/01_02__talk__YVGY8LOK.mp4"
    for path in (real, fake):
        path.parent.mkdir(parents=True)
        path.touch()

    videos = dfd_videos(tmp_path)
    assert [(v.path, v.split, v.fake, v.source_ids) for v in videos] == [
        (real, "test", False, ("01",)),
        (fake, "test", True, ("01", "02")),
    ]


@needs_data
def test_splits_match_the_files_on_disk():
    listed = {v.path for s in SPLITS for v in ffpp_videos(DATA, s)}
    listed |= {v.path for v in dfd_videos(DATA)}
    assert listed == set(DATA.rglob("*.mp4"))
