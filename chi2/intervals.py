from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    left: float
    right: float
    prob: float


@dataclass
class IntervalData:
    intervals: list[Interval]
    observed: np.ndarray
    expected: np.ndarray


class IntervalBuilder:
    def __init__(self, k_initial: int = 20) -> None:
        self._k = k_initial

    def build(self, data: np.ndarray, scipy_dist) -> IntervalData:
        n = len(data)
        mu = float(scipy_dist.mean())
        sigma = float(scipy_dist.std())

        inner = list(np.linspace(mu - 4 * sigma, mu + 4 * sigma, self._k - 1))
        bounds = [-np.inf] + inner + [np.inf]

        obs = list(self._count(data, inner))
        p = self._probs(bounds, scipy_dist)
        exp = [n * pi for pi in p]

        obs, exp, p, bounds = self._merge(obs, exp, p, bounds)

        intervals = [
            Interval(left=bounds[i], right=bounds[i + 1], prob=p[i])
            for i in range(len(p))
        ]
        return IntervalData(
            intervals=intervals,
            observed=np.array(obs, dtype=float),
            expected=np.array(exp, dtype=float),
        )

    def _count(self, data: np.ndarray, inner: list[float]) -> np.ndarray:
        if not inner:
            return np.array([len(data)])
        indices = np.searchsorted(np.array(inner), data, side="left")
        return np.bincount(indices, minlength=len(inner) + 1)

    def _probs(self, bounds: list[float], scipy_dist) -> list[float]:
        cdf = [float(scipy_dist.cdf(b)) for b in bounds]
        return [cdf[i + 1] - cdf[i] for i in range(len(bounds) - 1)]

    def _merge(
        self,
        obs: list,
        exp: list,
        p: list,
        bounds: list,
    ) -> tuple[list, list, list, list]:
        while True:
            idx = next((i for i, e in enumerate(exp) if e < 5), None)
            if idx is None:
                break

            has_left = idx > 0
            has_right = idx < len(exp) - 1

            if has_left and has_right:
                merge_right = exp[idx + 1] < exp[idx - 1]
            elif has_left:
                merge_right = False
            else:
                merge_right = True

            if merge_right:
                obs[idx] += obs[idx + 1]
                exp[idx] += exp[idx + 1]
                p[idx] += p[idx + 1]
                bounds.pop(idx + 1)
                obs.pop(idx + 1)
                exp.pop(idx + 1)
                p.pop(idx + 1)
            else:
                obs[idx - 1] += obs[idx]
                exp[idx - 1] += exp[idx]
                p[idx - 1] += p[idx]
                bounds.pop(idx)
                obs.pop(idx)
                exp.pop(idx)
                p.pop(idx)

        return obs, exp, p, bounds
