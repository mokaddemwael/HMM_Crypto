from __future__ import annotations

import numpy as np
import pytest

from hmm_crypto.reproducibility import set_global_seed


def test_same_seed_same_draws() -> None:
    a = set_global_seed(123).normal(size=5)
    b = set_global_seed(123).normal(size=5)
    np.testing.assert_array_equal(a, b)


def test_negative_seed_rejected() -> None:
    with pytest.raises(ValueError):
        set_global_seed(-1)
