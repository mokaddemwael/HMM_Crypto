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
