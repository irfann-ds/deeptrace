"""The extract-faces command must fail loudly, never silently, when it has nothing to do."""

import logging

import cv2
import numpy as np
import pytest

from deeptrace.cli import main


def test_empty_folder_fails_with_a_message(tmp_path, caplog):
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "crops"

    with caplog.at_level(logging.WARNING):
        assert main(["extract-faces", str(empty), "--out", str(out)]) == 1

    assert "No images or videos found" in caplog.text
    assert "Nothing to process" in caplog.text
    assert not out.exists()  # no empty output folder left behind


def test_unreadable_folder_is_reported(tmp_path, caplog):
    root = tmp_path / "pictures"
    locked = root / "Photos Library"
    locked.mkdir(parents=True)
    locked.chmod(0)  # like macOS blocking access to the Photos library
    try:
        with caplog.at_level(logging.WARNING):
            assert main(["extract-faces", str(root), "--out", str(tmp_path / "out")]) == 1
    finally:
        locked.chmod(0o755)

    assert "Permission denied, skipped" in caplog.text
    assert "Photos Library" in caplog.text


def test_missing_input_exits(tmp_path):
    with pytest.raises(SystemExit, match="Not found"):
        main(["extract-faces", str(tmp_path / "nope.jpg"), "--out", str(tmp_path / "out")])


@pytest.mark.model
def test_files_without_faces_fail(tmp_path, caplog):
    cv2.imwrite(str(tmp_path / "blank.png"), np.full((200, 200, 3), 127, np.uint8))
    with caplog.at_level(logging.WARNING):
        assert main(["extract-faces", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    assert "No faces were found" in caplog.text
