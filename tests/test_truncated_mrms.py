from __future__ import annotations

import gzip
import os
from pathlib import Path

import pytest

from mpwg_radar.config import CookerConfig
from mpwg_radar.cooker import cook
from mpwg_radar.geo import CONUS
from mpwg_radar.ingest import (
    TruncatedMrmsError,
    _download_ncep,
    download_s3_key,
    validate_mrms_payload,
)


def _complete_gzip() -> bytes:
    # Incompressible so the gzip stays above the 1000-byte floor used for real MRMS files.
    return gzip.compress(b"GRIB" + os.urandom(4000))


def test_validate_rejects_truncated_gzip():
    good = _complete_gzip()
    assert len(good) >= 1000
    validate_mrms_payload(good, source="test")
    with pytest.raises(TruncatedMrmsError):
        validate_mrms_payload(good[:-40], source="test")
    with pytest.raises(TruncatedMrmsError):
        validate_mrms_payload(b"not-grib-or-gzip" * 80, source="test")
    with pytest.raises(TruncatedMrmsError):
        validate_mrms_payload(b"short", source="test")


def test_download_ncep_redownloads_truncated_gzip_once(tmp_path: Path, monkeypatch):
    import mpwg_radar.ingest as ingest

    good = _complete_gzip()
    bad = good[:-80]
    calls = {"n": 0}

    def fake_request(url, timeout, user_agent):
        calls["n"] += 1
        return bad if calls["n"] == 1 else good

    monkeypatch.setattr(ingest, "_request", fake_request)
    cfg = CookerConfig(data_dir=tmp_path, output_dir=tmp_path, bbox=CONUS, upload=False)
    path = _download_ncep(cfg, tmp_path)
    assert calls["n"] == 2
    assert path.is_file()
    assert path.read_bytes() == good


def test_download_ncep_raises_after_retry_still_truncated(tmp_path: Path, monkeypatch):
    import mpwg_radar.ingest as ingest

    bad = _complete_gzip()[:-80]
    monkeypatch.setattr(ingest, "_request", lambda *a, **k: bad)
    cfg = CookerConfig(data_dir=tmp_path, output_dir=tmp_path, bbox=CONUS, upload=False)
    with pytest.raises(TruncatedMrmsError):
        _download_ncep(cfg, tmp_path)
    leftovers = list(tmp_path.glob("*.grib2.gz"))
    assert leftovers == []


def test_download_s3_key_redownloads_once(tmp_path: Path, monkeypatch):
    import mpwg_radar.ingest as ingest

    good = _complete_gzip()
    bad = good[:-80]
    calls = {"n": 0}

    def fake_request(url, timeout, user_agent):
        calls["n"] += 1
        return bad if calls["n"] == 1 else good

    monkeypatch.setattr(ingest, "_request", fake_request)
    cfg = CookerConfig(data_dir=tmp_path, output_dir=tmp_path, bbox=CONUS, upload=False)
    path = download_s3_key(cfg, "CONUS/20261207/MRMS_x_00.00_20261207-000000.grib2.gz", tmp_path)
    assert calls["n"] == 2
    assert path.read_bytes() == good


def test_cook_skips_truncated_input_and_keeps_previous_manifest(tmp_path: Path):
    cfg = CookerConfig(
        data_dir=tmp_path / "data",
        output_dir=tmp_path,
        bbox=CONUS,
        upload=False,
        min_zoom=6,
        max_zoom=6,
    )
    first = cook(cfg, source="synthetic", upload=False)
    assert first.get("skipped") is None
    manifest_path = tmp_path / "radar" / "manifest.json"
    before = manifest_path.read_text()

    bad = tmp_path / "trunc.grib2.gz"
    bad.write_bytes(_complete_gzip()[:-80])
    result = cook(cfg, grib_path=bad, upload=False)
    assert result["skipped"] == "truncated_input"
    assert result["uploaded"] == 0
    assert manifest_path.read_text() == before
