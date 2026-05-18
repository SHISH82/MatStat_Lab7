from __future__ import annotations

import numpy as np

from .base import MOPEstimator, MOPResult


class NormalMOPEstimator(MOPEstimator):
    def fit(self, data: np.ndarray) -> MOPResult:
        mu = float(np.mean(data))
        sigma = float(np.std(data, ddof=0))
        return MOPResult(mu=mu, sigma=sigma)
