"""Robust z-score per channel, fit on training indices only. NaN stays NaN."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_VALUES = 20


@dataclass(frozen=True)
class RobustScaler:
    median: np.ndarray
    iqr: np.ndarray
    observed: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> RobustScaler:
        C = X.shape[-1]
        med = np.zeros(C, np.float32)
        iqr = np.ones(C, np.float32)
        obs = np.zeros(C, bool)
        flat = X.reshape(-1, C)
        for c in range(C):
            v = flat[:, c]
            v = v[np.isfinite(v)]
            if len(v) >= MIN_VALUES:
                q1, m, q3 = np.percentile(v, [25, 50, 75])
                med[c] = m
                iqr[c] = q3 - q1 if q3 - q1 > 1e-6 else max(float(np.std(v)), 1e-6)
                obs[c] = True
        return cls(med, iqr, obs)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.median) / self.iqr).astype(np.float32)

    def inverse(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.iqr + self.median

    def to_dict(self) -> dict:
        return {"median": self.median.tolist(), "iqr": self.iqr.tolist(), "observed": self.observed.tolist()}
