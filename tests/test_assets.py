import pytest

from vifactcheck.data.assets import ensure_assets
from vifactcheck.io import sha256, write_json


def test_offline_corruption_is_rejected_and_online_repairs_original_pin(tmp_path, monkeypatch):
    asset = tmp_path / "model.bin"
    asset.write_bytes(b"original pinned model")
    manifest = {
        "files": [
            {"path": "model.bin", "url": "https://example.invalid/pinned", "sha256": sha256(asset)}
        ]
    }
    entry = manifest["files"][0]
    monkeypatch.setattr("vifactcheck.data.assets.CHECKSUMS", {"model.bin": entry["sha256"]})
    monkeypatch.setattr("vifactcheck.data.assets.asset_urls", lambda: {"model.bin": entry["url"]})
    write_json(tmp_path / "assets.json", manifest)
    asset.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        ensure_assets(tmp_path, offline=True)

    def download(url, target):
        assert url == manifest["files"][0]["url"]
        target.write_bytes(b"original pinned model")

    monkeypatch.setattr("vifactcheck.data.assets.download", download)
    repaired = ensure_assets(tmp_path)
    assert repaired["files"][0]["sha256"] == entry["sha256"]
    assert ensure_assets(tmp_path, offline=True) == repaired
    assert asset.read_bytes() == b"original pinned model"


def test_invalid_download_preserves_existing_file(tmp_path, monkeypatch):
    from vifactcheck.data.assets import ensure_file

    target = tmp_path / "model.bin"
    target.write_bytes(b"previous")
    monkeypatch.setattr("vifactcheck.data.assets.CHECKSUMS", {"model.bin": "0" * 64})
    monkeypatch.setattr(
        "vifactcheck.data.assets.download", lambda url, path: path.write_bytes(b"invalid")
    )
    with pytest.raises(ValueError, match="checksum"):
        ensure_file(tmp_path, "model.bin", "https://example.invalid/pinned")
    assert target.read_bytes() == b"previous"
