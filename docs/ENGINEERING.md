# Guide d'ingénierie — HMM Crypto

Ce guide décrit le socle technique ajouté dans `src/`. Il ne remplace ni le
notebook CRISP-DM ni le script de collecte de l'équipe, qui restent inchangés.

## Installation

```bash
py -3.12 -m venv .venv            # Python 3.11 ou 3.12 recommandé (paquets précompilés)
.venv\Scripts\activate            # Windows  (Linux/macOS : source .venv/bin/activate)
python -m pip install -e ".[dev]"
```

## Données

```bash
python collecte_donnees.py                       # télécharge data/raw/ (non versionné)
python -m hmm_crypto.data.integrity build        # une fois, sur la collecte de référence
python -m hmm_crypto.data.integrity verify       # avant chaque analyse
```

- `data/` n'est jamais commité. Le **manifeste** `configs/data_manifest.json`, lui,
  est versionné : il garantit que toute l'équipe travaille sur des fichiers identiques
  (Yahoo Finance peut réviser ses historiques d'un téléchargement à l'autre).
- Yahoo Finance limite le nombre de requêtes : en cas d'erreur « Aucune donnée
  reçue », attendre quelques minutes avant de relancer.

## Configuration

Tous les paramètres (actifs, dates, découpage apprentissage/validation/test, grille
d'états du HMM, frais de transaction) sont dans `configs/default.yaml`. La
configuration est validée au chargement : une incohérence (dates, ticker invalide,
chemin hors du projet) échoue immédiatement.

```python
from hmm_crypto.config import load_config
from hmm_crypto.data import load_raw_ohlcv, validate_ohlcv

cfg = load_config()
btc = load_raw_ohlcv(cfg, "BTC-USD")
print(validate_ohlcv(btc, "BTC-USD", cfg.data.start, cfg.data.end_inclusive).summary())
```

## Contrôles qualité

| Commande | Rôle |
|---|---|
| `pytest` | tests unitaires (couverture minimale exigée en CI : 80 %) |
| `ruff check src tests` / `ruff format src tests` | lint et formatage |
| `mypy` | typage statique strict |
| `bandit -c pyproject.toml -r src` | analyse de sécurité du code |
| `pip-audit --skip-editable` | vulnérabilités connues des dépendances |
| `pre-commit install` | (optionnel, une fois) active ces contrôles avant chaque commit |

La CI GitHub Actions (`.github/workflows/ci.yml`) exécute ces contrôles sur chaque
pull request, avec des permissions en lecture seule.

## Règles de sécurité

- Aucun secret dans le code ni dans Git : utiliser un `.env` local (modèle :
  `.env.example`). Les clés d'exchange éventuelles doivent être en **lecture seule**.
- Configuration lue uniquement avec `yaml.safe_load`.
- Aucun chemin absolu en dur ; tout chemin de la configuration est confiné au projet.
- Ne jamais charger un modèle `pickle`/`joblib` d'origine non fiable (exécution de code).
- `.secrets.baseline` : les 55 entrées existantes sont des images PNG en base64 dans
  les sorties du notebook (faux positifs vérifiés). Tout nouveau secret est bloqué.

## Règles méthodologiques (anti-fuite d'information)

- Découpage chronologique strict : apprentissage ≤ 2022, validation 2023-2024, test ≥ 2025.
- Toute transformation (standardisation, choix du nombre d'états) est ajustée sur
  l'apprentissage seulement.
- Pour un signal de trading, n'utiliser que les probabilités **filtrées**
  P(S_t | F_t) (algorithme Forward). `predict_proba` de hmmlearn renvoie des
  probabilités **lissées** qui utilisent le futur ; Viterbi aussi.
