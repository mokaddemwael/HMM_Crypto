"""Crypto market regime detection with Hidden Markov Models."""

from .hmm import GaussianHMM
from .student_t_hmm import StudentTHMM

__all__ = ["GaussianHMM", "StudentTHMM"]
__version__ = "0.2.0"
