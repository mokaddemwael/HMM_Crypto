"""HMM Crypto : détection des régimes de marché des cryptomonnaies par modèles de Markov cachés.

Organisation du package :

- ``hmm_crypto.config`` : chargement et validation de la configuration YAML ;
- ``hmm_crypto.paths`` : localisation de la racine du projet (aucun chemin en dur) ;
- ``hmm_crypto.data`` : lecture, validation et contrôle d'intégrité des données OHLCV ;
- ``hmm_crypto.reproducibility`` : graines aléatoires ;
- ``hmm_crypto.logging_utils`` : journalisation homogène.
"""

__version__ = "0.1.0"
