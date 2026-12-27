from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from tls_sentinel.exceptions import TlsSentinelError
from tls_sentinel.stages.schema import NUMERIC_FEATURE_COLUMNS


def extract_numeric_matrix(
    df: pd.DataFrame,
    feature_names: Sequence[str] = NUMERIC_FEATURE_COLUMNS,
) -> np.ndarray:
    """Extract ordered numeric ML columns from a DataFrame into a validated 2D `float64` matrix."""
    missing = [col for col in feature_names if col not in df.columns]
    if missing:
        preview = ", ".join(missing[:5])
        raise TlsSentinelError(f"DataFrame is missing required numeric features ({preview}).")

    mat = df.loc[:, list(feature_names)].to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(mat).all():
        raise TlsSentinelError("Extracted numeric feature matrix contains NaN or Inf values.")
    return mat


class FlowTensorDataset(Dataset[torch.Tensor]):
    """PyTorch `Dataset` wrapping a preprocessed `(N, D)` `float32` flow feature array."""

    def __init__(self, features: np.ndarray) -> None:
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"FlowTensorDataset requires a 2D array, got shape {arr.shape}.")
        self._tensors = torch.from_numpy(np.ascontiguousarray(arr))

    @property
    def num_features(self) -> int:
        """Return feature vector dimensionality `D`."""
        return int(self._tensors.shape[1])

    def __len__(self) -> int:
        """Return total number of flow samples in the dataset."""
        return int(self._tensors.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return the `float32` feature tensor at `index`."""
        return self._tensors[index]
