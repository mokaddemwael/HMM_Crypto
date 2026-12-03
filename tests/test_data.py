from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from hmm_crypto.config import ProjectConfig
from hmm_crypto.data import (
    ManifestMismatchError,
    build_manifest,
    load_raw_ohlcv,
    validate_ohlcv,
    verify_manifest,
)
from tests.conftest import make_ohlcv, write_raw_csv

# ------------------------------------------------------------------ loader


def test_loader_roundtrip(config: ProjectConfig) -> None:
    original = make_ohlcv()
    path = write_raw_csv(config, "BTC-USD", original)
    before = path.read_bytes()

    loaded = load_raw_ohlcv(config, "BTC-USD")

    assert isinstance(loaded.index, pd.DatetimeIndex)
    np.testing.assert_allclose(loaded["Close"], original["Close"])
    assert path.read_bytes() == before, "le CSV brut ne doit jamais être modifié"


def test_loader_unknown_asset(config: ProjectConfig) -> None:
    with pytest.raises(KeyError):
        load_raw_ohlcv(config, "DOGE-USD")


def test_loader_missing_file(config: ProjectConfig) -> None:
    with pytest.raises(FileNotFoundError, match="collecte"):
        load_raw_ohlcv(config, "ETH-USD")


def test_loader_missing_column(config: ProjectConfig) -> None:
    write_raw_csv(config, "BTC-USD", make_ohlcv().drop(columns="Volume"))
    with pytest.raises(ValueError, match="Volume"):
        load_raw_ohlcv(config, "BTC-USD")


# ------------------------------------------------------------------ validation


def test_clean_series_passes() -> None:
    report = validate_ohlcv(make_ohlcv(), "BTC-USD")
    assert report.is_clean
    assert report.n_admissible == report.n_rows


def test_validation_detects_each_anomaly() -> None:
    frame = make_ohlcv(periods=10)
    frame.iloc[1, frame.columns.get_loc("Close")] = -5.0  # cours négatif
    frame.iloc[2, frame.columns.get_loc("Volume")] = -1.0  # volume négatif
    frame.iloc[3, frame.columns.get_loc("High")] = 1.0  # High < Low
    frame.iloc[4, frame.columns.get_loc("Open")] = np.nan  # valeur manquante
    frame = pd.concat([frame, frame.iloc[[5]]])  # date dupliquée
    frame = frame.drop(frame.index[7])  # jour manquant

    report = validate_ohlcv(frame, "BTC-USD")

    assert report.issues["cours <= 0"] >= 1
    assert report.issues["volume < 0"] == 1
    assert report.issues["bougie incohérente (High/Low)"] >= 1
    assert report.issues["valeur non finie (NaN/inf)"] == 1
    assert report.issues["date dupliquée"] == 2
    assert len(report.missing_days) == 1
    assert not report.is_clean
    assert len(report.admissible) == len(frame)


def test_validation_does_not_mutate_input() -> None:
    frame = make_ohlcv()
    frame.iloc[0, 0] = -1.0
    snapshot = frame.copy()
    validate_ohlcv(frame, "BTC-USD")
    pd.testing.assert_frame_equal(frame, snapshot)


def test_validation_flags_out_of_period() -> None:
    frame = make_ohlcv(start="2024-01-01", periods=10)
    report = validate_ohlcv(
        frame, "BTC-USD", start=date(2024, 1, 3), end_inclusive=date(2024, 1, 8)
    )
    assert report.issues["hors période"] == 4


# ------------------------------------------------------------------ intégrité


def test_manifest_build_then_verify(config: ProjectConfig) -> None:
    write_raw_csv(config, "BTC-USD", make_ohlcv())
    manifest = build_manifest(config)
    assert "data/raw/BTC-USD_1d.csv" in manifest["files"]
    verify_manifest(config)  # ne lève rien


def test_manifest_detects_tampering(config: ProjectConfig) -> None:
    path = write_raw_csv(config, "BTC-USD", make_ohlcv())
    build_manifest(config)
    path.write_text(path.read_text(encoding="utf-8").replace("1", "2", 1), encoding="utf-8")
    with pytest.raises(ManifestMismatchError, match="empreinte"):
        verify_manifest(config)


def test_manifest_detects_missing_file(config: ProjectConfig) -> None:
    path = write_raw_csv(config, "BTC-USD", make_ohlcv())
    build_manifest(config)
    path.unlink()
    with pytest.raises(ManifestMismatchError, match="absent"):
        verify_manifest(config)


def test_manifest_rejects_path_outside_project(config: ProjectConfig) -> None:
    write_raw_csv(config, "BTC-USD", make_ohlcv())
    build_manifest(config)
    data = json.loads(config.data.manifest.read_text(encoding="utf-8"))
    data["files"]["../../outside.csv"] = {"sha256": "0" * 64, "bytes": 0}
    config.data.manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ManifestMismatchError, match="hors projet"):
        verify_manifest(config)
