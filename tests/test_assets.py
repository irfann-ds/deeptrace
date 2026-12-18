import hashlib

import pytest

from deeptrace.assets import ModelAsset, fetch


def _asset_for(path, sha256):
    return ModelAsset(filename="model.bin", url=path.as_uri(), sha256=sha256)


def test_fetch_downloads_and_verifies(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"weights")
    asset = _asset_for(src, hashlib.sha256(b"weights").hexdigest())

    out = fetch(asset, tmp_path / "cache")
    assert out.read_bytes() == b"weights"
    assert fetch(asset, tmp_path / "cache") == out  # second call uses the cache


def test_fetch_rejects_wrong_checksum(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"tampered")
    asset = _asset_for(src, hashlib.sha256(b"weights").hexdigest())

    with pytest.raises(ValueError, match="Checksum mismatch"):
        fetch(asset, tmp_path / "cache")
    assert list((tmp_path / "cache").iterdir()) == []  # nothing half-written left behind
