from __future__ import annotations

import math

import numpy as np
import scipy.stats as st

from config import ALPHA
from mop import NormalMOPEstimator, MOPResult
from chi2 import ChiSquareCriterion, ChiSquareResult


def _fmt(x: float) -> str:
    if np.isinf(x):
        return "-∞" if x < 0 else "+∞"
    return f"{x:.3f}"


def print_table(label: str, result: ChiSquareResult, mop: MOPResult) -> None:
    print(f"\n{'=' * 75}")
    print(f"  {label}")
    print(f"  МОП: μ̂ = {mop.mu:.5f},  σ̂ = {mop.sigma:.5f}")
    print(f"{'=' * 75}")
    header = (
        f"{'Интервал':<25} {'nᵢ':>5} {'pᵢ':>8} {'npᵢ':>8}"
        f" {'nᵢ-npᵢ':>9} {'(nᵢ-npᵢ)²/npᵢ':>14}"
    )
    print(header)
    print("-" * 75)
    for iv, obs, exp in zip(result.intervals, result.observed, result.expected):
        interval_str = f"({_fmt(iv.left)}, {_fmt(iv.right)}]"
        diff = obs - exp
        term = diff ** 2 / exp
        print(
            f"{interval_str:<25} {obs:>5.0f} {iv.prob:>8.4f} {exp:>8.3f}"
            f" {diff:>9.3f} {term:>14.3f}"
        )
    print("-" * 75)
    diff_sum = float(np.sum(result.observed - result.expected))
    print(
        f"{'Суммы:':<25} {result.observed.sum():>5.0f}"
        f" {sum(iv.prob for iv in result.intervals):>8.4f}"
        f" {result.expected.sum():>8.3f}"
        f" {diff_sum:>9.3f} {result.stat:>14.3f}"
    )
    print(f"\n  χ² = {result.stat:.3f}")
    print(f"  χ²_крит(α={ALPHA}, df={result.df}) = {result.critical:.3f}")
    verdict = "НЕ отвергается" if not result.rejected else "ОТВЕРГАЕТСЯ"
    print(f"  Гипотеза H₀: {verdict}")


def run(
    label: str,
    true_dist,
    n: int,
    rng: np.random.Generator,
    estimator: NormalMOPEstimator,
    criterion: ChiSquareCriterion,
) -> None:
    data = true_dist.rvs(size=n, random_state=rng)
    mop = estimator.fit(data)
    fitted = st.norm(loc=mop.mu, scale=mop.sigma)
    result = criterion.test(data, fitted)
    print_table(label, result, mop)


def main() -> None:
    rng = np.random.default_rng()
    estimator = NormalMOPEstimator()
    criterion = ChiSquareCriterion(alpha=ALPHA, n_params=2)

    sqrt3 = math.sqrt(3)

    cases = [
        ("N(0,1),  n=100",          st.norm(0, 1),                    100),
        ("U(-√3,√3),  n=20",        st.uniform(-sqrt3, 2 * sqrt3),     20),
        ("U(-√3,√3),  n=100",       st.uniform(-sqrt3, 2 * sqrt3),    100),
        ("Лаплас L(0,1),  n=20",    st.laplace(0, 1),                  20),
        ("Лаплас L(0,1),  n=100",   st.laplace(0, 1),                 100),
    ]

    for label, true_dist, n in cases:
        run(label, true_dist, n, rng, estimator, criterion)


if __name__ == "__main__":
    main()
