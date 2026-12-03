"""Manifeste SHA-256 des données brutes.

Yahoo Finance peut réviser ses historiques : deux membres de l'équipe qui lancent
la collecte à des dates différentes peuvent obtenir des fichiers différents, donc
des résultats différents. Le manifeste (versionné dans Git, contrairement aux
données) fige l'empreinte exacte des fichiers utilisés pour le rapport.

Usage en ligne de commande ::

    python -m hmm_crypto.data.integrity build    # après une collecte validée
    python -m hmm_crypto.data.integrity verify   # avant toute analyse
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hmm_crypto.config import ProjectConfig, load_config

_CHUNK = 1 << 20  # lecture par blocs de 1 Mio
_MANIFEST_VERSION = 1


class ManifestMismatchError(RuntimeError):
    """Les données locales ne correspondent pas au manifeste de référence."""


def sha256_file(path: Path) -> str:
    """Empreinte SHA-256 d'un fichier, lue par blocs."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _tracked_files(config: ProjectConfig) -> list[Path]:
    raw_dir = config.data.raw_dir
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"{raw_dir} absent : lancer d'abord la collecte")
    return sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix in {".csv", ".json"})


def build_manifest(config: ProjectConfig) -> dict[str, Any]:
    """Calcule le manifeste des fichiers bruts et l'écrit à l'emplacement configuré."""
    files = _tracked_files(config)
    if not files:
        raise FileNotFoundError(f"Aucun fichier brut dans {config.data.raw_dir}")
    manifest: dict[str, Any] = {
        "version": _MANIFEST_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": {
            p.relative_to(config.root).as_posix(): {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in files
        },
    }
    config.data.manifest.parent.mkdir(parents=True, exist_ok=True)
    config.data.manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def verify_manifest(config: ProjectConfig, only_csv: bool = True) -> None:
    """Vérifie que les fichiers locaux correspondent au manifeste.

    Par défaut, seuls les CSV sont comparés : les métadonnées JSON contiennent la
    date de téléchargement et changent donc à chaque collecte.
    """
    path = config.data.manifest
    if not path.is_file():
        raise FileNotFoundError(f"Manifeste absent : {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("version") != _MANIFEST_VERSION:
        raise ManifestMismatchError(
            f"Version de manifeste non supportée : {manifest.get('version')}"
        )

    problems: list[str] = []
    for relative, expected in manifest["files"].items():
        if only_csv and not relative.endswith(".csv"):
            continue
        local = (config.root / relative).resolve()
        if not local.is_relative_to(config.root):
            problems.append(f"{relative} : chemin hors projet refusé")
        elif not local.is_file():
            problems.append(f"{relative} : absent")
        elif sha256_file(local) != expected["sha256"]:
            problems.append(
                f"{relative} : empreinte différente (données modifiées ou re-téléchargées)"
            )
    if problems:
        raise ManifestMismatchError(
            "Données non conformes au manifeste :\n- " + "\n- ".join(problems)
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manifeste SHA-256 des données brutes")
    parser.add_argument("action", choices=["build", "verify"])
    parser.add_argument("--config", default=None, help="chemin relatif du fichier YAML")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.action == "build":
        manifest = build_manifest(config)
        print(f"Manifeste écrit : {config.data.manifest} ({len(manifest['files'])} fichiers)")
        return 0
    try:
        verify_manifest(config)
    except ManifestMismatchError as exc:
        print(exc, file=sys.stderr)
        return 1
    print("Données conformes au manifeste.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
