from __future__ import annotations

from pathlib import Path

import pytest

from hmm_crypto.paths import PathOutsideProjectError, project_root, resolve_in_project


def test_project_root_found_from_subdirectory(project: Path) -> None:
    sub = project / "a" / "b"
    sub.mkdir(parents=True)
    assert project_root(sub) == project.resolve()


def test_project_root_from_env(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HMM_CRYPTO_ROOT", str(project))
    assert project_root(Path("/")) == project.resolve()


def test_project_root_env_without_marker_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HMM_CRYPTO_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        project_root()


def test_project_root_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        project_root(tmp_path)


def test_resolve_inside_project(project: Path) -> None:
    assert resolve_in_project("data/raw", project) == (project / "data" / "raw").resolve()


@pytest.mark.parametrize("bad", ["../secrets", "data/../../etc/passwd"])
def test_resolve_rejects_traversal(project: Path, bad: str) -> None:
    with pytest.raises(PathOutsideProjectError):
        resolve_in_project(bad, project)


def test_resolve_rejects_absolute(project: Path) -> None:
    with pytest.raises(PathOutsideProjectError):
        resolve_in_project(project.resolve() / "data", project)
