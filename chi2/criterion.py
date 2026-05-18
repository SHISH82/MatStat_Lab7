from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.stats as st

from .intervals import Interval, IntervalBuilder, IntervalData


@dataclass(frozen=True)
class ChiSquareResult:
    stat: float
    critical: float
    df: int
    p_value: float
    rejected: bool
    intervals: list[Interval]
    observed: np.ndarray
    expected: np.ndarray


class ChiSquareCriterion:
    def __init__(self, alpha: float, n_params: int = 2) -> None:
        self._alpha = alpha
        self._n_params = n_params
        self._builder = IntervalBuilder()

    def test(self, data: np.ndarray, scipy_dist) -> ChiSquareResult:
        iv: IntervalData = self._builder.build(data, scipy_dist)
        k = len(iv.intervals)

        stat = float(np.sum((iv.observed - iv.expected) ** 2 / iv.expected))
        df = max(k - 1 - self._n_params, 1)
        critical = float(st.chi2.ppf(1 - self._alpha, df))
        p_value = float(1 - st.chi2.cdf(stat, df))

        return ChiSquareResult(
            stat=stat,
            critical=critical,
            df=df,
            p_value=p_value,
            rejected=stat >= critical,
            intervals=iv.intervals,
            observed=iv.observed,
            expected=iv.expected,
        )
