from __future__ import annotations

import logging
from pathlib import Path

import pytest

from hmm_crypto.config import ProjectConfig
from hmm_crypto.data import integrity
from hmm_crypto.logging_utils import get_logger
from tests.conftest import make_ohlcv, write_raw_csv


def test_logger_has_single_handler() -> None:
    first = get_logger("hmm_crypto.test")
    second = get_logger("hmm_crypto.test", level=logging.DEBUG)
    assert first is second
    assert len(second.handlers) == 1
    assert second.level == logging.DEBUG


def test_cli_build_and_verify(
    config: ProjectConfig, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project)
    write_raw_csv(config, "BTC-USD", make_ohlcv())
    assert integrity.main(["build"]) == 0
    assert integrity.main(["verify"]) == 0


def test_cli_verify_reports_mismatch(
    config: ProjectConfig,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(project)
    path = write_raw_csv(config, "BTC-USD", make_ohlcv())
    integrity.main(["build"])
    path.write_bytes(path.read_bytes() + b"\n")
    assert integrity.main(["verify"]) == 1
    assert "empreinte" in capsys.readouterr().err


def test_build_without_raw_data_fails(config: ProjectConfig) -> None:
    with pytest.raises(FileNotFoundError):
        integrity.build_manifest(config)
