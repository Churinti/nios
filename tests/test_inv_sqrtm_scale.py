"""Scale invariance of ``_inv_sqrtm`` (P1 baseline guard).

The eigenvalue floor must be relative to the largest eigenvalue, otherwise a
covariance in µV² (scale ~1e-12) is dominated by an absolute floor and the
Euclidean Alignment whitener stops being scale-invariant.
"""

from __future__ import annotations

import numpy as np
import pytest

from nios.data.decoders import _eigh_spd, _inv_sqrtm


@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1.0, 1e6])  # 1e-12 = µV² → V²
def test_inv_sqrtm_scale(scale):
    a = np.random.default_rng(0).standard_normal((7, 64))
    cov = a @ a.T / 64
    np.testing.assert_allclose(
        _inv_sqrtm(scale * cov) * np.sqrt(scale), _inv_sqrtm(cov), rtol=1e-6
    )


def test_inv_sqrtm_ill_conditioned():
    # Ill-conditioned but full-rank covariance: eigenvalues span many orders.
    rng = np.random.default_rng(1)
    a = rng.standard_normal((7, 64))
    cov = a @ a.T / 64
    # Inject a very small eigenvalue direction.
    cov = cov + np.eye(7) * 1e-10
    for scale in (1e-12, 1.0, 1e6):
        w = _inv_sqrtm(scale * cov)
        assert np.all(np.isfinite(w))


def test_inv_sqrtm_rank_deficient_car():
    # Common-average-reference style: one (near) zero eigenvalue, rest positive.
    rng = np.random.default_rng(2)
    a = rng.standard_normal((7, 64))
    cov = a @ a.T / 64
    # Project out the mean direction (CAR) -> rank deficient.
    j = np.eye(7) - np.ones((7, 7)) / 7.0
    cov = j @ cov @ j.T
    cov = cov + np.eye(7) * 1e-12  # tiny jitter, still ill-conditioned
    for scale in (1e-12, 1.0, 1e6):
        w = _inv_sqrtm(scale * cov)
        assert np.all(np.isfinite(w))
    # Scale invariance still holds.
    np.testing.assert_allclose(
        _inv_sqrtm(1e-12 * cov) * np.sqrt(1e-12),
        _inv_sqrtm(cov),
        rtol=1e-5,
    )


def test_eigh_spd_null_matrix_raises():
    zero = np.zeros((4, 4))
    with pytest.raises(ValueError):
        _eigh_spd(zero)