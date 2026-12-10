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

## Modèle HMM (pipeline)

```bash
python -m hmm_crypto.pipelines.train_hmm                       # tous les actifs
python -m hmm_crypto.pipelines.train_hmm --ticker BTC-USD --select
```

Chaîne : CSV brut → validation → nettoyage (`data/cleaning.py`, reconstitue l'étape
`*_clean.csv` absente du dépôt) → variables causales (`features.py`) → découpage
(`splits.py`) → HMM (`hmm/gaussian_hmm.py`) → filtrage (`hmm/inference.py`).

Sorties dans `outputs/hmm/<ticker>/` (ignoré par Git) :

| Fichier | Contenu |
|---|---|
| `probabilities.csv` | `pred_k` = P(S_t=k \| F_{t-1}) (décision du jour t), `filt_k` = P(S_t=k \| F_t), `smooth_k` et `viterbi` (a posteriori, **analyse seulement**) |
| `regimes.csv` | moyennes, volatilité, persistance a_ii, durée 1/(1-a_ii), loi stationnaire |
| `params.json` | paramètres du HMM et du scaler (JSON, pas de pickle) |
| `selection.csv` | (`--select`) log-vraisemblance, AIC, BIC, log-score de validation par nb d'états |

Les états sont triés par rendement moyen croissant (état 0 = le plus baissier) pour
éviter le *label switching*. Le dossier Python s'appelle `hmm/` et non `models/`
car le `.gitignore` de l'équipe ignore tout dossier `models/`.

## Backtest (HMM, RSI, MACD contre Buy & Hold)

```bash
python -m hmm_crypto.pipelines.backtest_hmm --ticker BTC-USD
```

- **Convention** : `position[t]` est détenue de la clôture de t-1 à celle de t et
  décidée avec F_{t-1} (processus prévisible, chapitre 4) : `pred_k` du HMM et
  indicateurs de la veille (`shift(1)`).
- **Stratégie HMM** : long si E[r_t | F_{t-1}] = Σ_k pred_k · μ_k > seuil, à plat sinon.
- **RSI** (14, Wilder) : achat sous 30, sortie au-dessus de 70. **MACD** (12, 26, 9) :
  long si MACD > signal. **HMM et MACD** : long si les deux le sont.
- **Coûts** : (frais + glissement) × |variation de position|, 10 + 5 points de base.
- **Seuil HMM** choisi sur la validation (Sharpe net) ; le test n'est lu qu'une fois.
- **Métriques** : rendement total et annualisé, volatilité, Sharpe, Sortino, max
  drawdown, Calmar, taux de gain, exposition, nombre de transactions, coûts, PSR,
  et Sharpe dégonflé (DSR) qui corrige le nombre de configurations essayées.

Sorties dans `outputs/backtest/<ticker>/` : `metrics.csv`, `daily.csv`,
`threshold_selection.csv`, `summary.json`.

## Prédiction du régime futur et des transitions (objectif du sujet)

```bash
python -m hmm_crypto.pipelines.regime_prediction --ticker BTC-USD
```

Protocole fixé avant les résultats :

1. Candidats : variables de l'équipe, avec ou sans RSI et MACD en % (`features.extra`), K de 2 à 8.
2. K = argmin BIC sur l'apprentissage, parmi les modèles convergés dont chaque état est occupé au moins 5 % du temps.
3. Jeu de variables = meilleur log-score du rendement en validation (règle de score propre, même cible pour tous). L'accuracy de régime n'est pas utilisée pour choisir : elle favoriserait des états artificiellement persistants.
4. Évaluation sur la validation et le test (test lu une seule fois).

| Métrique | Définition |
|---|---|
| Accuracy du régime de demain | argmax P(S_t \| F_{t-1}) comparé au régime constaté argmax P(S_t \| F_t), **toujours à côté de la persistance** |
| Macro-régimes | haussier / baissier / panique ; panique = volatilité 30 j de l'état > quantile 75 % de l'apprentissage |
| Transitions | P(changement \| F_{t-1}) = 1 − Σₖ P(S_{t-1}=k \| F_{t-1}) aₖₖ : AUC, Brier skill score, précision, rappel (seuil choisi sur la validation) |
| Horizons | P(S_{t+h} \| F_t) = α_t Aʰ, h = 1, 2, 5, 10 |

**Ne jamais** mesurer une accuracy avec `predict_proba` ou Viterbi (ils utilisent le futur), ni prédire r_t avec l'état filtré du jour t (qui contient déjà r_t).

Sorties dans `outputs/regimes/<ticker>/`.

## Extension avancée du sujet : LSTM-HMM (PyTorch)

Installation de l'option (CPU) :

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<3"
python -m hmm_crypto.pipelines.lstm_hmm_regimes --ticker BTC-USD
```

Sécurité : la roue CPU (`torch==x.y.z+cpu`) vient de l'index officiel PyTorch, pas de PyPI. `pip-audit` ne peut donc pas l'auditer (il le signale) ; il faut suivre les avis de sécurité de PyTorch. L'installation peut aussi rétrograder `setuptools` : vérifier ensuite avec `pip-audit` et, au besoin, lancer `pip install -U "setuptools>=84.1"`.

**Modèle** ([lstm_hmm.py](../src/hmm_crypto/deep/lstm_hmm.py)). Un LSTM lit les entrées u_1..u_t : les observations standardisées, le RSI et le MACD en %.

- **Transitions :** P(S_{t+1}=j | S_t=i) = softmax_j(log a_ij + g(h_t)_ij).
- **Émissions :** N(μ_k, e^{2 s_{k,t}} Σ_k), avec s_{k,t} = c·tanh(f(h_{t−1})_k). La volatilité varie à l'intérieur d'un régime.
- **Initialisation résiduelle :** g et f partent de zéro, donc le modèle part exactement du HMM retenu. Le test le vérifie.
- **Apprentissage :** Adam sur la log-vraisemblance exacte (algorithme Forward en espace log). Pénalité L2 sur la partie neuronale, dropout, écrêtage du gradient.
- **Arrêt anticipé et choix de la configuration :** log-score par jour en validation.
- **Causalité :** LSTM unidirectionnel. Un test vérifie qu'un changement du futur ne modifie pas les probabilités filtrées passées.

Le pipeline compare HMM et LSTM-HMM sur la validation et le test : log-score, précision des régimes, transitions et backtest. Il rapporte aussi la robustesse à la graine.

Sorties dans `outputs/lstm_hmm/<ticker>/`.

## Ré-entraînement glissant (walk-forward)

```bash
python -m hmm_crypto.pipelines.walk_forward --ticker BTC-USD [--no-lstm]
```

**Pourquoi :** un modèle estimé une seule fois sur 2018-2022 garde la volatilité de cette période. Sur 2025-2026, plus calme, il surestime donc le risque : 3,7 % prévu contre 2,3 % réalisé.

**Méthode :**
- Tous les R jours, le scaler et le HMM (ou le LSTM-HMM) sont ré-estimés sur les W derniers jours, avec les données passées seulement.
- Le filtre traverse ensuite le bloc : la prévision du jour t n'utilise que les jours ≤ t−1.
- Les log-scores sont ramenés en unités d'origine (ln p(y) = ln p(x) − Σ ln sⱼ) pour pouvoir comparer les blocs entre eux.

**Réglages :** R ∈ {30, 90} et W ∈ {toute l'histoire, 1 095 jours}, choisis sur la validation par le QLIKE du HMM. Le résultat retenu est R = 30 et W = 1 095.

**Compromis à connaître :** la volatilité et les transitions sont bien mieux prédites. En revanche, les régimes sont redéfinis à chaque ré-estimation, ce qui fait baisser la précision du macro-régime affichée (la référence de persistance baisse aussi).

Sorties dans `outputs/walk_forward/<ticker>/`.

## Analyse stochastique (chapitres 1, 3, 5, 6)

```bash
python -m hmm_crypto.pipelines.stochastic_analysis --ticker BTC-USD [--n-paths 20000]
```

| Chapitre | Module | Contenu |
|---|---|---|
| 1 | `stochastic/brownian_tests.py` | Jarque-Bera, Ljung-Box (r et r²), ratio de variance de Lo-MacKinlay, normalité par régime |
| 3 | `stochastic/martingale.py` | durées de séjour (temps d'arrêt) contre loi géométrique 1/(1-a_ii) ; théorème d'arrêt simulé |
| 5 | `stochastic/regime_gbm.py` | GBM à régimes calibré sur le HMM, correction d'Itô μ = m + s²/2, variation quadratique |
| 6 | `stochastic/regime_gbm.py` | Euler contre solution exacte (ordres fort 1/2, faible 1), ré-estimation, VaR/ES Monte-Carlo |
| Risque | `stochastic/risk.py` | VaR/ES prédictive du mélange HMM, VaR gaussienne et historique glissantes, Kupiec, Christoffersen |

Sorties dans `outputs/stochastic/<ticker>/` : un CSV par tableau et `summary.json`.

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
