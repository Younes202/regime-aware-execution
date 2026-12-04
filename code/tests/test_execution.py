"""Checks: (1) one-regime recursion = closed-form discrete Almgren-Chriss;
(2) regime-aware policy with identical regimes = classic AC; (3) stressed regime sells faster."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rae.execution import Market, Program, ac_closed_form_check, sell_fractions  # noqa: E402


def closed_form(eta, s, lam, M, X=1.0):
    # Almgren-Chriss (2001) discrete solution with tau = 1: cosh(kappa) - 1 = lam s^2 / (2 eta)
    kappa = np.arccosh(1 + lam * s ** 2 / (2 * eta))
    j = np.arange(M + 1)
    return X * np.sinh(kappa * (M - j)) / np.sinh(kappa * M)


def test_one_regime_matches_closed_form():
    for eta, s, lam, M in [(20.0, 0.5, 1e-1, 65), (5.0, 1.0, 2.0, 13), (1.0, 0.2, 1e-3, 30)]:
        a = ac_closed_form_check(eta, s, lam, M)
        b = closed_form(eta, s, lam, M)
        assert np.max(np.abs(a - b)) < 1e-9, (eta, s, lam, M, np.max(np.abs(a - b)))


def test_identical_regimes_equal_classic():
    P = np.array([[0.9, 0.1], [0.2, 0.8]])
    mk = Market(s=np.array([0.5, 0.5]), eta=np.array([10.0, 10.0]), P=P)
    f = sell_fractions(mk, Program(days=5, spd=13, lam=0.05))
    assert np.allclose(f[:, 0], f[:, 1])


def test_stress_sells_faster():
    P = np.array([[0.95, 0.05], [0.1, 0.9]])
    mk = Market(s=np.array([0.3, 1.5]), eta=np.array([10.0, 10.0]), P=P)
    f = sell_fractions(mk, Program(days=5, spd=13, lam=0.05))
    assert f[0, 1] > f[0, 0]


if __name__ == "__main__":
    test_one_regime_matches_closed_form(); test_identical_regimes_equal_classic(); test_stress_sells_faster()
    print("all tests passed")
