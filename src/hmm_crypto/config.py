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


# Variables d'observation optionnelles (indicateurs techniques du sujet).
ALLOWED_EXTRA_FEATURES = frozenset({"RSI", "MACD_pct"})


@dataclass(frozen=True)
class FeatureConfig:
    with_volatility: bool
    volatility_window: int
    extra: tuple[str, ...] = ()


@dataclass(frozen=True)
class HMMConfig:
    selected_states: dict[str, int]
    n_states_grid: tuple[int, ...]
    covariance_type: str
    n_iter: int
    tol: float
    min_covar: float
    restarts_seeds: tuple[int, ...]


@dataclass(frozen=True)
class IndicatorConfig:
    rsi_window: int
    rsi_lower: float
    rsi_upper: float
    macd_fast: int
    macd_slow: int
    macd_signal: int


@dataclass(frozen=True)
class BacktestConfig:
    fees_bps: float
    slippage_bps: float
    periods_per_year: int
    hmm_thresholds: tuple[float, ...]


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    seed: int
    data: DataConfig
    splits: SplitConfig
    features: FeatureConfig
    hmm: HMMConfig
    indicators: IndicatorConfig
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


def _parse_features(raw: dict[str, Any]) -> FeatureConfig:
    with_vol = raw.get("with_volatility")
    if not isinstance(with_vol, bool):
        raise ConfigError("features.with_volatility : booléen attendu")
    window = _positive_int(raw.get("volatility_window"), "features.volatility_window")
    if window < 2:
        raise ConfigError("features.volatility_window : au moins 2 jours")
    extra_raw = raw.get("extra", [])
    if not isinstance(extra_raw, list):
        raise ConfigError("features.extra : liste attendue")
    unknown = [e for e in extra_raw if e not in ALLOWED_EXTRA_FEATURES]
    if unknown:
        raise ConfigError(
            f"features.extra : variables inconnues {unknown} "
            f"(autorisées : {sorted(ALLOWED_EXTRA_FEATURES)})"
        )
    if len(set(extra_raw)) != len(extra_raw):
        raise ConfigError("features.extra : doublons")
    return FeatureConfig(with_volatility=with_vol, volatility_window=window, extra=tuple(extra_raw))


def _parse_hmm(raw: dict[str, Any], assets: dict[str, str]) -> HMMConfig:
    selected_raw = raw.get("selected_states")
    if not isinstance(selected_raw, dict):
        raise ConfigError("hmm.selected_states : dictionnaire actif -> nombre d'états attendu")
    selected: dict[str, int] = {}
    for ticker, n in selected_raw.items():
        if ticker not in assets:
            raise ConfigError(f"hmm.selected_states : actif non déclaré {ticker!r}")
        selected[str(ticker)] = _positive_int(n, f"hmm.selected_states.{ticker}")
        if selected[str(ticker)] < 2:
            raise ConfigError("hmm.selected_states : un HMM a au moins 2 états")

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
        selected_states=selected,
        n_states_grid=states,
        covariance_type=str(cov),
        n_iter=_positive_int(raw.get("n_iter"), "hmm.n_iter"),
        tol=_non_negative_float(raw.get("tol"), "hmm.tol"),
        min_covar=_non_negative_float(raw.get("min_covar"), "hmm.min_covar"),
        restarts_seeds=tuple(int(s) for s in seeds),
    )


def _parse_indicators(raw: dict[str, Any]) -> IndicatorConfig:
    cfg = IndicatorConfig(
        rsi_window=_positive_int(raw.get("rsi_window"), "indicators.rsi_window"),
        rsi_lower=_non_negative_float(raw.get("rsi_lower"), "indicators.rsi_lower"),
        rsi_upper=_non_negative_float(raw.get("rsi_upper"), "indicators.rsi_upper"),
        macd_fast=_positive_int(raw.get("macd_fast"), "indicators.macd_fast"),
        macd_slow=_positive_int(raw.get("macd_slow"), "indicators.macd_slow"),
        macd_signal=_positive_int(raw.get("macd_signal"), "indicators.macd_signal"),
    )
    if not 0 < cfg.rsi_lower < cfg.rsi_upper < 100:
        raise ConfigError("indicators : il faut 0 < rsi_lower < rsi_upper < 100")
    if cfg.macd_fast >= cfg.macd_slow:
        raise ConfigError("indicators : macd_fast doit être < macd_slow")
    return cfg


def _parse_backtest(raw: dict[str, Any]) -> BacktestConfig:
    thresholds = raw.get("hmm_thresholds")
    if not isinstance(thresholds, list) or not thresholds:
        raise ConfigError("backtest.hmm_thresholds : liste non vide attendue")
    values: list[float] = []
    for t in thresholds:
        if isinstance(t, bool) or not isinstance(t, int | float):
            raise ConfigError(f"backtest.hmm_thresholds : nombre attendu, reçu {t!r}")
        values.append(float(t))
    return BacktestConfig(
        fees_bps=_non_negative_float(raw.get("fees_bps"), "backtest.fees_bps"),
        slippage_bps=_non_negative_float(raw.get("slippage_bps"), "backtest.slippage_bps"),
        periods_per_year=_positive_int(raw.get("periods_per_year"), "backtest.periods_per_year"),
        hmm_thresholds=tuple(values),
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

    return ProjectConfig(
        root=base,
        seed=_positive_int(project.get("seed"), "project.seed"),
        data=data,
        splits=splits,
        features=_parse_features(_section(raw, "features")),
        hmm=_parse_hmm(_section(raw, "hmm"), data.assets),
        indicators=_parse_indicators(_section(raw, "indicators")),
        backtest=_parse_backtest(_section(raw, "backtest")),
    )
