from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from tls_sentinel.exceptions import TlsSentinelError
from tls_sentinel.stages.schema import NUMERIC_FEATURE_COLUMNS

MIN_FEATURE_STD = 1e-8


def signed_log1p(arr: np.ndarray) -> np.ndarray:
    """Apply sign-preserving `sign(x) * ln(1 + |x|)` compression across heavy-tailed features."""
    return np.sign(arr) * np.log1p(np.abs(arr))


class FeaturePreprocessor:
    """Zero-leakage feature transformer applying signed `log1p` compression and `StandardScaler` normalization."""

    def __init__(self, feature_names: Sequence[str] = NUMERIC_FEATURE_COLUMNS) -> None:
        if not feature_names:
            raise ValueError("feature_names must not be empty.")
        self._feature_names = tuple(feature_names)
        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return ordered numeric feature column names expected by this preprocessor."""
        return self._feature_names

    @property
    def input_dim(self) -> int:
        """Return expected numeric feature vector dimensionality."""
        return len(self._feature_names)

    @property
    def is_fitted(self) -> bool:
        """Return True once training statistics (`mean`, `scale`) have been fitted."""
        return self._mean is not None and self._scale is not None

    @property
    def mean_(self) -> np.ndarray:
        """Return a copy of the fitted per-feature log-space means."""
        if self._mean is None:
            raise TlsSentinelError("FeaturePreprocessor has not been fitted.")
        return self._mean.copy()

    @property
    def scale_(self) -> np.ndarray:
        """Return a copy of the fitted per-feature log-space standard deviations."""
        if self._scale is None:
            raise TlsSentinelError("FeaturePreprocessor has not been fitted.")
        return self._scale.copy()

    def _validate_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """Validate 2D shape `(N, D)` and finite float values."""
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.input_dim:
            raise TlsSentinelError(
                f"Expected 2D feature matrix with {self.input_dim} columns, got shape {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise TlsSentinelError("Feature matrix contains non-finite (NaN or Inf) values.")
        return arr

    def fit(self, benign_train_matrix: np.ndarray) -> FeaturePreprocessor:
        """Fit log-space mean and standard deviation strictly on benign training rows."""
        arr = self._validate_matrix(benign_train_matrix)
        if arr.shape[0] == 0:
            raise TlsSentinelError("Cannot fit FeaturePreprocessor on an empty training matrix.")

        compressed = signed_log1p(arr)
        mean = compressed.mean(axis=0)
        std = compressed.std(axis=0)
        safe_scale = np.where(std > MIN_FEATURE_STD, std, 1.0)

        self._mean = mean.astype(np.float64)
        self._scale = safe_scale.astype(np.float64)
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        """Transform a 2D feature matrix into standardized `float32` array without refitting."""
        if self._mean is None or self._scale is None:
            raise TlsSentinelError("FeaturePreprocessor.transform() called before fit().")
        arr = self._validate_matrix(matrix)
        if arr.shape[0] == 0:
            return np.empty((0, self.input_dim), dtype=np.float32)

        compressed = signed_log1p(arr)
        scaled = (compressed - self._mean) / self._scale
        return scaled.astype(np.float32)

    def transform_single(self, vector: Sequence[float]) -> np.ndarray:
        """Transform a single 1D numeric feature sequence into a `(1, D)` `float32` array."""
        row = np.asarray(vector, dtype=np.float64).reshape(1, -1)
        return self.transform(row)

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize fitted parameters into primitive Python types safe for `weights_only=True`."""
        if self._mean is None or self._scale is None:
            raise TlsSentinelError("Cannot serialize an unfitted FeaturePreprocessor.")
        return {
            "feature_names": list(self._feature_names),
            "mean": [float(v) for v in self._mean],
            "scale": [float(v) for v in self._scale],
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> FeaturePreprocessor:
        """Reconstruct a fitted `FeaturePreprocessor` from a primitive state dictionary."""
        names = state.get("feature_names")
        mean_vals = state.get("mean")
        scale_vals = state.get("scale")
        if not isinstance(names, list) or not isinstance(mean_vals, list) or not isinstance(scale_vals, list):
            raise TlsSentinelError("Malformed preprocessor state dictionary in checkpoint.")
        if len(names) != len(mean_vals) or len(names) != len(scale_vals):
            raise TlsSentinelError("Preprocessor state dimension mismatch in checkpoint.")

        inst = cls(feature_names=names)
        inst._mean = np.asarray(mean_vals, dtype=np.float64)
        inst._scale = np.asarray(scale_vals, dtype=np.float64)
        return inst
