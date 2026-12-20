import numpy as np
import pytest

from deeptrace.metrics import auc, tpr_at_fpr, video_scores


def test_auc():
    assert auc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert auc([0.9, 0.8, 0.2, 0.1], [False, False, True, True]) == 0.0
    assert auc([0.5, 0.5, 0.5], [False, True, True]) == 0.5
    # fakes 0.4 and 0.8 against reals 0.3 and 0.6: 3 of 4 pairs in the right order
    assert auc([0.3, 0.6, 0.4, 0.8], [False, False, True, True]) == 0.75


def test_tpr_at_fpr():
    reals = np.arange(100) / 100  # 0.00 to 0.99, so one real (0.99) may be flagged
    scores = np.concatenate([reals, [0.5, 0.98, 0.985, 0.995]])
    fake = np.arange(104) >= 100
    assert tpr_at_fpr(scores, fake, 0.01) == 0.5
    assert tpr_at_fpr(scores, fake, 0.0) == 0.25


def test_one_class_is_an_error():
    for metric in (auc, tpr_at_fpr):
        with pytest.raises(ValueError, match="both real and fake"):
            metric([0.1, 0.2], [True, True])


def test_video_score_uses_the_most_fake_face_of_each_frame():
    scores = [0.1, 0.9, 0.5, 0.2]
    result = video_scores(scores, ["a", "a", "a", "b"], ["a1", "a1", "a2", "b1"])
    assert result == pytest.approx({"a": 0.7, "b": 0.2})
