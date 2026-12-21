import json

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from deeptrace.dataset import (
    EvalCrops,
    TrainPairs,
    collate_pairs,
    list_crops,
    wilddeepfake_crops,
)


@pytest.fixture
def crops_root(tmp_path, astronaut):
    """A tiny crops folder: two people with one fake each, plus val and DFD videos."""
    image = cv2.resize(astronaut[0:260, 90:350], (224, 224))
    rows, names = [], []

    def add(dataset, split, method, ids, brightness, width=90):
        stem = "_".join(ids)
        crops = []
        for frame in range(3):
            name = f"{dataset}/{split}/{method}/{stem}/f{frame:06d}_face0.png"
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(tmp_path / name), np.clip(image * brightness, 0, 255).astype(np.uint8))
            crops.append({"crop": name, "frame_index": frame, "box": [0, 0, width, width]})
            if dataset == "ffpp":
                names.append(name)
        rows.append(
            {
                "video": f"{dataset}/{method}/{stem}.mp4",
                "dataset": dataset,
                "split": split,
                "method": method,
                "source_ids": ids,
                "crops": crops,
            }
        )

    add("ffpp", "train", "real", ["000"], 1.0)
    add("ffpp", "train", "real", ["003"], 0.1)
    add("ffpp", "train", "Deepfakes", ["000", "003"], 1.0)
    add("ffpp", "train", "Deepfakes", ["003", "000"], 0.1)
    add("ffpp", "train", "FaceSwap", ["000", "003"], 1.0, width=20)  # tiny background face
    add("ffpp", "val", "real", ["005"], 1.0)
    add("dfd", "test", "real", ["01"], 1.0, width=20)
    (tmp_path / "videos.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    angles = np.linspace(0, 2 * np.pi, 478)
    points = np.stack([112 + 50 * np.cos(angles), 112 + 65 * np.sin(angles)], 1)
    landmarks = np.tile(points, (len(names), 1, 1)).astype(np.float16)
    landmarks[names.index("ffpp/train/real/000/f000001_face0.png")] = np.nan
    np.save(tmp_path / "landmarks.npy", landmarks)
    (tmp_path / "landmarks.txt").write_text("\n".join(names) + "\n")
    return tmp_path


def test_training_uses_only_ffpp_train_crops(crops_root):
    pairs = TrainPairs(crops_root, "ffpp")
    used = pairs.reals + [c for m in pairs._fakes_of.values() for cs in m.values() for c in cs]
    assert all(c.name.startswith("ffpp/train/") for c in used)
    assert len(pairs) == 5  # six real crops, one without landmarks
    assert "FaceSwap" not in pairs._fakes_of["000"]  # its faces are too small


def test_both_kinds_of_fakes_use_the_same_real_images(crops_root):
    assert TrainPairs(crops_root, "ffpp").reals == TrainPairs(crops_root, "self_blend").reals


@pytest.mark.parametrize("fakes", ["ffpp", "self_blend", "both"])
def test_pairs_show_the_same_person(crops_root, fakes):
    pairs = TrainPairs(crops_root, fakes)
    for i, crop in enumerate(pairs.reals):
        real, fake = pairs[i]
        dark = crop.source_ids[0] == "003"  # this "person" is a much darker image
        assert (real.mean() < 0.25) == dark and (fake.mean() < 0.25) == dark


def test_batches_are_balanced_and_random(crops_root):
    pairs = TrainPairs(crops_root, "self_blend")
    torch.manual_seed(0)
    loader = DataLoader(pairs, batch_size=5, collate_fn=collate_pairs)
    (images, labels), (again, _) = next(iter(loader)), next(iter(loader))
    assert images.shape == (10, 3, 224, 224) and images.dtype == torch.float32
    assert 0 <= images.min() and images.max() <= 1
    assert labels.tolist() == [0.0] * 5 + [1.0] * 5
    assert not torch.equal(images, again)
    torch.manual_seed(0)
    assert torch.equal(images, next(iter(loader))[0])


def test_eval_gives_every_crop_unchanged(crops_root):
    data = EvalCrops(crops_root, list_crops(crops_root, "dfd", "test"))
    assert len(data) == 3  # small faces stay in the DFD test set
    image, label, index = data[1]
    assert label == 0.0 and data.crops[index].name.endswith("f000001_face0.png")
    saved = cv2.imread(str(crops_root / data.crops[index].name))
    assert np.array_equal(
        (image * 255).round().byte().numpy(), saved[:, :, ::-1].transpose(2, 0, 1)
    )


def test_rejects_unknown_fakes(crops_root):
    with pytest.raises(ValueError, match="fakes must be"):
        TrainPairs(crops_root, "typo")


def test_wilddeepfake_crops_are_spread_over_each_clip(tmp_path):
    for clip, count in (("1/real/7", 100), ("1/fake/7", 3)):
        (tmp_path / clip).mkdir(parents=True)
        for i in range(count):
            (tmp_path / clip / f"{i}.png").touch()
    crops = wilddeepfake_crops(tmp_path, frames=4)
    assert [c.fake for c in crops] == [True] * 3 + [False] * 4
    numbers = [int(c.name.split("/")[-1][:-4]) for c in crops if not c.fake]
    assert numbers == sorted(numbers) and numbers[-1] - numbers[0] > 50
    assert {c.video for c in crops} == {"1/real/7", "1/fake/7"}
