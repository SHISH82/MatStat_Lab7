from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MOPResult:
    mu: float
    sigma: float


class MOPEstimator(ABC):
    @abstractmethod
    def fit(self, data: np.ndarray) -> MOPResult: ...
