"""Fixtures partagées : un mini-projet isolé dans un dossier temporaire."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hmm_crypto.config import ProjectConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate_root_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Aucun test ne doit dépendre d'une variable HMM_CRYPTO_ROOT de la machine."""
    monkeypatch.delenv("HMM_CRYPTO_ROOT", raising=False)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Copie de la configuration réelle dans un projet temporaire."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='tmp'\n", encoding="utf-8")
    (tmp_path / "configs").mkdir()
    shutil.copy(REPO_ROOT / "configs" / "default.yaml", tmp_path / "configs" / "default.yaml")
    return tmp_path


@pytest.fixture
def config(project: Path) -> ProjectConfig:
    return load_config(root=project)


def make_ohlcv(start: str = "2024-01-01", periods: int = 30, seed: int = 0) -> pd.DataFrame:
    """Série OHLCV synthétique et cohérente (High >= max(O, C), Low <= min(O, C))."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, periods)))
    open_ = close * np.exp(rng.normal(0, 0.005, periods))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, periods))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, periods))
    volume = rng.uniform(1e6, 2e6, periods)
    index = pd.date_range(start, periods=periods, freq="D", name="Date")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )


def write_raw_csv(config: ProjectConfig, ticker: str, frame: pd.DataFrame) -> Path:
    """Écrit un CSV au format produit par collecte_donnees.py."""
    config.data.raw_dir.mkdir(parents=True, exist_ok=True)
    path = config.data.raw_dir / f"{ticker}_{config.data.frequency}.csv"
    out = frame.copy()
    out["Adj Close"] = out["Close"]
    out.to_csv(path)
    return path
