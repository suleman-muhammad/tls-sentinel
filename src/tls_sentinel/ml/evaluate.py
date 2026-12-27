from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from tls_sentinel.exceptions import TlsSentinelError
from tls_sentinel.ml.dataset import FlowTensorDataset
from tls_sentinel.ml.train import TrainedDetectorBundle


@dataclass(slots=True, frozen=True)
class EvaluationReport:
    """Quantitative anomaly detection metrics on held-out benign vs. malicious flows."""

    total_samples: int
    benign_samples: int
    anomaly_samples: int
    threshold: float
    precision: float
    recall: float
    f1: float
    auroc: float
    false_positive_rate: float
    mean_benign_score: float
    mean_anomaly_score: float


def score_feature_matrix(
    bundle: TrainedDetectorBundle,
    raw_matrix: np.ndarray,
    *,
    batch_size: int = 512,
) -> np.ndarray:
    """Compute 1D per-flow reconstruction anomaly scores using the frozen preprocessor and model."""
    scaled = bundle.preprocessor.transform(raw_matrix)
    if scaled.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    loader = DataLoader(FlowTensorDataset(scaled), batch_size=batch_size, shuffle=False)
    bundle.model.eval()
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            errs = bundle.model.reconstruction_error(batch, huber_beta=bundle.huber_beta)
            parts.append(errs.cpu().numpy())
    return np.concatenate(parts).astype(np.float64)


def evaluate_detector(
    bundle: TrainedDetectorBundle,
    *,
    benign_matrix: np.ndarray,
    anomaly_matrix: np.ndarray,
) -> EvaluationReport:
    """Evaluate Precision, Recall, F1, AUROC, and Benign FPR on unseen benign vs. malicious matrices."""
    b_arr = np.asarray(benign_matrix, dtype=np.float64)
    a_arr = np.asarray(anomaly_matrix, dtype=np.float64)
    if b_arr.ndim != 2 or a_arr.ndim != 2:
        raise TlsSentinelError("benign_matrix and anomaly_matrix must both be 2D arrays.")
    if b_arr.shape[0] == 0 or a_arr.shape[0] == 0:
        raise TlsSentinelError(
            "Both unseen benign and unseen anomaly evaluation sets must contain at least 1 row."
        )

    b_scores = score_feature_matrix(bundle, b_arr)
    a_scores = score_feature_matrix(bundle, a_arr)

    scores = np.concatenate([b_scores, a_scores])
    y_true = np.concatenate(
        [
            np.zeros(len(b_scores), dtype=np.int64),
            np.ones(len(a_scores), dtype=np.int64),
        ]
    )
    y_pred = (scores > bundle.threshold).astype(np.int64)

    fp_count = int(np.sum(b_scores > bundle.threshold))
    fpr = fp_count / len(b_scores)

    return EvaluationReport(
        total_samples=int(len(scores)),
        benign_samples=int(len(b_scores)),
        anomaly_samples=int(len(a_scores)),
        threshold=float(bundle.threshold),
        precision=float(precision_score(y_true, y_pred, zero_division=0.0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0.0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0.0)),
        auroc=float(roc_auc_score(y_true, scores)),
        false_positive_rate=float(fpr),
        mean_benign_score=float(b_scores.mean()),
        mean_anomaly_score=float(a_scores.mean()),
    )
