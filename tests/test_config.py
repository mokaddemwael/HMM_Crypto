from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml

from hmm_crypto.config import ConfigError, ProjectConfig, load_config


def _rewrite(project: Path, mutate: object) -> None:
    path = project / "configs" / "default.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(raw)  # type: ignore[operator]
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")


def test_default_config_is_valid(config: ProjectConfig, project: Path) -> None:
    assert config.root == project
    assert set(config.data.assets) == {"BTC-USD", "ETH-USD"}
    assert config.data.start == date(2018, 1, 1)
    assert config.splits.fit_end < config.splits.validation_end
    assert config.data.raw_dir == (project / "data" / "raw").resolve()
    assert min(config.hmm.n_states_grid) >= 2


def test_real_repository_config_loads() -> None:
    """La configuration versionnée dans le dépôt doit toujours rester valide."""
    load_config(root=Path(__file__).resolve().parents[1])


def test_missing_file(project: Path) -> None:
    with pytest.raises(ConfigError):
        load_config("configs/absent.yaml", root=project)


def test_rejects_unsafe_ticker(project: Path) -> None:
    _rewrite(project, lambda raw: raw["data"]["assets"].update({"../../evil": "x"}))
    with pytest.raises(ConfigError, match="ticker"):
        load_config(root=project)


def test_rejects_path_traversal_in_raw_dir(project: Path) -> None:
    _rewrite(project, lambda raw: raw["data"].update({"raw_dir": "../outside"}))
    with pytest.raises(ValueError, match="sort du projet"):
        load_config(root=project)


def test_rejects_incoherent_splits(project: Path) -> None:
    _rewrite(project, lambda raw: raw["splits"].update({"fit_end": "2025-06-01"}))
    with pytest.raises(ConfigError, match="Découpage"):
        load_config(root=project)


def test_rejects_single_state_hmm(project: Path) -> None:
    _rewrite(project, lambda raw: raw["hmm"].update({"n_states_grid": [1, 2]}))
    with pytest.raises(ConfigError, match="2 états"):
        load_config(root=project)


def test_rejects_negative_fees(project: Path) -> None:
    _rewrite(project, lambda raw: raw["backtest"].update({"fees_bps": -1}))
    with pytest.raises(ConfigError):
        load_config(root=project)


def test_yaml_code_execution_is_refused(project: Path) -> None:
    """safe_load doit refuser les balises Python (exécution de code arbitraire)."""
    (project / "configs" / "default.yaml").write_text(
        "!!python/object/apply:os.system ['echo pwned']\n", encoding="utf-8"
    )
    with pytest.raises(yaml.YAMLError):
        load_config(root=project)


@pytest.mark.parametrize(
    ("section", "patch", "message"),
    [
        ("features", {"with_volatility": "oui"}, "booléen"),
        ("features", {"volatility_window": 1}, "au moins 2 jours"),
        ("hmm", {"selected_states": [7]}, "dictionnaire"),
        ("hmm", {"selected_states": {"DOGE-USD": 3}}, "non déclaré"),
        ("hmm", {"selected_states": {"BTC-USD": 1}}, "au moins 2 états"),
        ("hmm", {"covariance_type": "banana"}, "covariance_type"),
        ("hmm", {"restarts_seeds": []}, "restarts_seeds"),
        ("hmm", {"n_states_grid": []}, "n_states_grid"),
    ],
)
def test_rejects_invalid_model_sections(
    project: Path, section: str, patch: dict[str, object], message: str
) -> None:
    _rewrite(project, lambda raw: raw[section].update(patch))
    with pytest.raises(ConfigError, match=message):
        load_config(root=project)


def test_model_sections_are_parsed(config: ProjectConfig) -> None:
    assert config.features.with_volatility is True
    assert config.features.volatility_window == 30
    assert config.hmm.selected_states == {"BTC-USD": 7, "ETH-USD": 8}


@pytest.mark.parametrize(
    ("section", "patch", "message"),
    [
        ("indicators", {"rsi_lower": 80}, "rsi_lower < rsi_upper"),
        ("indicators", {"macd_fast": 30}, "macd_fast"),
        ("indicators", {"rsi_window": 0}, "rsi_window"),
        ("backtest", {"hmm_thresholds": []}, "hmm_thresholds"),
        ("backtest", {"hmm_thresholds": ["haut"]}, "nombre attendu"),
    ],
)
def test_rejects_invalid_strategy_sections(
    project: Path, section: str, patch: dict[str, object], message: str
) -> None:
    _rewrite(project, lambda raw: raw[section].update(patch))
    with pytest.raises(ConfigError, match=message):
        load_config(root=project)


def test_strategy_sections_are_parsed(config: ProjectConfig) -> None:
    assert config.indicators.rsi_window == 14
    assert (config.indicators.macd_fast, config.indicators.macd_slow) == (12, 26)
    assert 0.0 in config.backtest.hmm_thresholds
