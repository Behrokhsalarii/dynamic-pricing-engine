"""Data contracts: pinned SHA-256 digests, zone-lookup verification, and the download script's integrity check."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

from pricing.config import load_config
from pricing.data import sha256_file, verify_sha256
from pricing.pipeline_data import load_zone_lookup

ROOT = Path(__file__).resolve().parents[1]


def _load_download_module():
    spec = importlib.util.spec_from_file_location("download_data", ROOT / "scripts" / "download_data.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_config_pins_three_months_and_zone_lookup_digests() -> None:
    cfg = load_config(ROOT / "config" / "config.yaml")
    data = cfg["data"]
    assert data["months"] == ["2024-01", "2024-02", "2024-03"]
    for month in data["months"]:
        assert len(data["hashes"][month]) == 64
    assert len(data["zone_lookup_sha256"]) == 64


def test_train_and_test_months_do_not_overlap() -> None:
    data = load_config(ROOT / "config" / "config.yaml")["data"]
    assert not set(data["train_months"]) & set(data["test_months"])


def test_verify_sha256_accepts_match_and_rejects_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "file.bin"
    path.write_bytes(b"dynamic pricing")
    digest = hashlib.sha256(b"dynamic pricing").hexdigest()
    verify_sha256(path, digest)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_sha256(path, "0" * 64)


def test_zone_lookup_rejects_wrong_digest() -> None:
    path = ROOT / "data" / "reference" / "taxi_zone_lookup.csv"
    if not path.exists():
        pytest.skip("zone lookup not downloaded; run scripts/download_data.py")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_zone_lookup(path, "0" * 64)


def test_ensure_file_refuses_a_mismatching_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_download_module()
    destination = tmp_path / "x.parquet"

    def fake_fetch(url: str, dest: Path) -> None:
        dest.write_bytes(b"not the pinned file")

    monkeypatch.setattr(module, "_fetch", fake_fetch)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        module.ensure_file("https://example.invalid/x", destination, "f" * 64)
    assert not destination.exists()


def test_ensure_file_keeps_a_matching_local_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_download_module()
    destination = tmp_path / "y.bin"
    destination.write_bytes(b"pinned")
    digest = sha256_file(destination)

    def no_network(url: str, dest: Path) -> None:  # pragma: no cover - must not run
        raise AssertionError("network must not be used for a matching file")

    monkeypatch.setattr(module, "_fetch", no_network)
    assert module.ensure_file("https://example.invalid/y", destination, digest) == "present"
