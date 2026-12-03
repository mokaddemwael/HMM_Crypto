"""Chargement et validation de la configuration du projet.

La configuration est lue avec ``yaml.safe_load`` (jamais ``yaml.load``, qui peut
exécuter du code), puis convertie en dataclasses immuables et validées. Une
configuration incohérente échoue immédiatement, avant tout calcul.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from hmm_crypto.paths import project_root, resolve_in_project

DEFAULT_CONFIG = Path("configs/default.yaml")

# Un ticker sert à construire un nom de fichier : on n'accepte qu'un alphabet sûr.
_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,19}$")
_COVARIANCE_TYPES = frozenset({"full", "diag", "spherical", "tied"})


class ConfigError(ValueError):
    """Configuration absente, mal formée ou incohérente."""


@dataclass(frozen=True)
class DataConfig:
    source: str
    frequency: str
    start: date
    end_inclusive: date
    raw_dir: Path
    processed_dir: Path
    manifest: Path
    assets: dict[str, str]


@dataclass(frozen=True)
class SplitConfig:
    fit_end: date
    validation_end: date


@dataclass(frozen=True)
class HMMConfig:
    n_states_grid: tuple[int, ...]
    covariance_type: str
    n_iter: int
    tol: float
    min_covar: float
    restarts_seeds: tuple[int, ...]


@dataclass(frozen=True)
class BacktestConfig:
    fees_bps: float
    slippage_bps: float
    periods_per_year: int


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    seed: int
    data: DataConfig
    splits: SplitConfig
    hmm: HMMConfig
    backtest: BacktestConfig


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"Section « {key} » absente ou invalide")
    return value


def _date(value: Any, field: str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ConfigError(f"{field} : date ISO attendue (AAAA-MM-JJ), reçu {value!r}") from exc


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{field} : entier strictement positif attendu, reçu {value!r}")
    return int(value)


def _non_negative_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        raise ConfigError(f"{field} : nombre positif ou nul attendu, reçu {value!r}")
    return float(value)


def _parse_data(raw: dict[str, Any], root: Path) -> DataConfig:
    assets = raw.get("assets")
    if not isinstance(assets, dict) or not assets:
        raise ConfigError("data.assets : au moins un actif requis")
    for ticker in assets:
        if not isinstance(ticker, str) or not _TICKER_RE.fullmatch(ticker):
            raise ConfigError(f"data.assets : ticker invalide {ticker!r}")

    start = _date(raw.get("start"), "data.start")
    end = _date(raw.get("end_inclusive"), "data.end_inclusive")
    if start >= end:
        raise ConfigError("data.start doit précéder data.end_inclusive")

    return DataConfig(
        source=str(raw.get("source", "")),
        frequency=str(raw.get("frequency", "")),
        start=start,
        end_inclusive=end,
        raw_dir=resolve_in_project(raw.get("raw_dir", "data/raw"), root),
        processed_dir=resolve_in_project(raw.get("processed_dir", "data/processed"), root),
        manifest=resolve_in_project(raw.get("manifest", "configs/data_manifest.json"), root),
        assets={str(k): str(v) for k, v in assets.items()},
    )


def _parse_hmm(raw: dict[str, Any]) -> HMMConfig:
    grid = raw.get("n_states_grid")
    if not isinstance(grid, list) or not grid:
        raise ConfigError("hmm.n_states_grid : liste non vide attendue")
    states = tuple(_positive_int(n, "hmm.n_states_grid") for n in grid)
    if min(states) < 2:
        raise ConfigError("hmm.n_states_grid : un HMM a au moins 2 états")

    cov = raw.get("covariance_type")
    if cov not in _COVARIANCE_TYPES:
        raise ConfigError(f"hmm.covariance_type doit être dans {sorted(_COVARIANCE_TYPES)}")

    seeds = raw.get("restarts_seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ConfigError("hmm.restarts_seeds : liste non vide attendue")

    return HMMConfig(
        n_states_grid=states,
        covariance_type=str(cov),
        n_iter=_positive_int(raw.get("n_iter"), "hmm.n_iter"),
        tol=_non_negative_float(raw.get("tol"), "hmm.tol"),
        min_covar=_non_negative_float(raw.get("min_covar"), "hmm.min_covar"),
        restarts_seeds=tuple(int(s) for s in seeds),
    )


def load_config(path: str | Path | None = None, root: Path | None = None) -> ProjectConfig:
    """Charge, valide et renvoie la configuration du projet."""
    base = root or project_root()
    config_path = resolve_in_project(path or DEFAULT_CONFIG, base)
    if not config_path.is_file():
        raise ConfigError(f"Fichier de configuration introuvable : {config_path}")

    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ConfigError("La configuration doit être un dictionnaire YAML")

    project = _section(raw, "project")
    data = _parse_data(_section(raw, "data"), base)
    splits_raw = _section(raw, "splits")
    splits = SplitConfig(
        fit_end=_date(splits_raw.get("fit_end"), "splits.fit_end"),
        validation_end=_date(splits_raw.get("validation_end"), "splits.validation_end"),
    )
    if not data.start < splits.fit_end < splits.validation_end < data.end_inclusive:
        raise ConfigError(
            "Découpage incohérent : il faut start < fit_end < validation_end < end_inclusive"
        )

    bt = _section(raw, "backtest")
    backtest = BacktestConfig(
        fees_bps=_non_negative_float(bt.get("fees_bps"), "backtest.fees_bps"),
        slippage_bps=_non_negative_float(bt.get("slippage_bps"), "backtest.slippage_bps"),
        periods_per_year=_positive_int(bt.get("periods_per_year"), "backtest.periods_per_year"),
    )

    return ProjectConfig(
        root=base,
        seed=_positive_int(project.get("seed"), "project.seed"),
        data=data,
        splits=splits,
        hmm=_parse_hmm(_section(raw, "hmm")),
        backtest=backtest,
    )
