from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from tls_sentinel.exceptions import TlsSentinelError
from tls_sentinel.ml.dataset import FlowTensorDataset
from tls_sentinel.ml.model import (
    DEFAULT_BOTTLENECK_DIM,
    DEFAULT_HIDDEN_DIMS,
    DEFAULT_HUBER_BETA,
    FlowAutoencoder,
)
from tls_sentinel.ml.preprocess import FeaturePreprocessor
from tls_sentinel.stages.schema import NUMERIC_FEATURE_COLUMNS

CHECKPOINT_FORMAT_VERSION = 1


@dataclass(slots=True, frozen=True)
class TrainingConfig:
    """Hyperparameters governing zero-leakage autoencoder training and threshold calibration."""

    epochs: int = 40
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    val_fraction: float = 0.2
    val_quantile: float = 0.99
    hidden_dims: tuple[int, ...] = DEFAULT_HIDDEN_DIMS
    bottleneck_dim: int = DEFAULT_BOTTLENECK_DIM
    huber_beta: float = DEFAULT_HUBER_BETA
    seed: int = 42


@dataclass(slots=True, frozen=True)
class TrainedDetectorBundle:
    """Self-contained anomaly detector artifact holding fitted scaler, weights, and threshold."""

    model: FlowAutoencoder
    preprocessor: FeaturePreprocessor
    threshold: float
    val_quantile: float
    huber_beta: float
    train_loss_history: tuple[float, ...]
    val_loss_history: tuple[float, ...]


def _split_benign_train_val(
    matrix: np.ndarray,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically partition benign rows into train and validation subsets prior to scaling."""
    if not (0.0 < val_fraction < 1.0):
        raise TlsSentinelError(f"val_fraction must lie strictly in (0, 1), got {val_fraction}.")
    total = matrix.shape[0]
    if total < 4:
        raise TlsSentinelError(
            f"At least 4 benign rows are required to split train and validation sets, got {total}."
        )

    rng = np.random.default_rng(seed & 0x7FFFFFFFFFFFFFFF)
    perm = rng.permutation(total)
    val_count = max(1, min(total - 1, int(round(total * val_fraction))))
    val_idx = perm[:val_count]
    train_idx = perm[val_count:]
    return (matrix[train_idx], matrix[val_idx])


def _compute_validation_errors(
    model: FlowAutoencoder,
    loader: DataLoader[torch.Tensor],
    *,
    huber_beta: float,
) -> np.ndarray:
    """Compute per-sample reconstruction errors over a DataLoader in evaluation mode."""
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            errs = model.reconstruction_error(batch, huber_beta=huber_beta)
            chunks.append(errs.cpu().numpy())
    if not chunks:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(chunks).astype(np.float64)


def train_autoencoder(
    benign_train_matrix: np.ndarray,
    *,
    benign_val_matrix: np.ndarray | None = None,
    config: TrainingConfig | None = None,
    feature_names: Sequence[str] = NUMERIC_FEATURE_COLUMNS,
) -> TrainedDetectorBundle:
    """Train `FlowAutoencoder` on benign flows with zero data leakage and calibrate threshold on `Benign-Val`."""
    cfg = TrainingConfig() if config is None else config
    if cfg.epochs <= 0 or cfg.batch_size <= 0 or cfg.learning_rate <= 0.0:
        raise TlsSentinelError("epochs, batch_size, and learning_rate must be positive.")
    if not math.isfinite(cfg.huber_beta) or cfg.huber_beta <= 0.0:
        raise TlsSentinelError("huber_beta must be a finite positive float.")
    if not (0.0 < cfg.val_quantile < 1.0):
        raise TlsSentinelError(f"val_quantile must lie strictly in (0, 1), got {cfg.val_quantile}.")

    raw_train = np.asarray(benign_train_matrix, dtype=np.float64)
    if benign_val_matrix is None:
        x_train, x_val = _split_benign_train_val(
            raw_train,
            val_fraction=cfg.val_fraction,
            seed=cfg.seed,
        )
    else:
        x_train = raw_train
        x_val = np.asarray(benign_val_matrix, dtype=np.float64)
        if x_train.shape[0] == 0 or x_val.shape[0] == 0:
            raise TlsSentinelError("Both benign_train_matrix and benign_val_matrix must be non-empty.")

    norm_seed = cfg.seed & 0x7FFFFFFFFFFFFFFF
    torch.manual_seed(norm_seed)
    np.random.seed(norm_seed & 0xFFFFFFFF)

    preprocessor = FeaturePreprocessor(feature_names=feature_names).fit(x_train)
    z_train = preprocessor.transform(x_train)
    z_val = preprocessor.transform(x_val)

    gen = torch.Generator().manual_seed(norm_seed)
    train_loader = DataLoader(
        FlowTensorDataset(z_train),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=gen,
    )
    val_loader = DataLoader(
        FlowTensorDataset(z_val),
        batch_size=max(cfg.batch_size, 256),
        shuffle=False,
    )

    model = FlowAutoencoder(
        input_dim=preprocessor.input_dim,
        hidden_dims=cfg.hidden_dims,
        bottleneck_dim=cfg.bottleneck_dim,
    )
    criterion = nn.SmoothL1Loss(beta=cfg.huber_beta)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    train_history: list[float] = []
    val_history: list[float] = []
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())

    for _epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch_x in train_loader:
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_n = int(batch_x.shape[0])
            running_loss += float(loss.item()) * batch_n
            seen += batch_n

        epoch_train_loss = running_loss / max(1, seen)
        val_errors = _compute_validation_errors(model, val_loader, huber_beta=cfg.huber_beta)
        epoch_val_loss = float(val_errors.mean())

        train_history.append(epoch_train_loss)
        val_history.append(epoch_val_loss)

        if epoch_val_loss <= best_val_loss:
            best_val_loss = epoch_val_loss
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    model.eval()

    final_val_errors = _compute_validation_errors(model, val_loader, huber_beta=cfg.huber_beta)
    threshold = float(np.quantile(final_val_errors, cfg.val_quantile))

    return TrainedDetectorBundle(
        model=model,
        preprocessor=preprocessor,
        threshold=threshold,
        val_quantile=cfg.val_quantile,
        huber_beta=cfg.huber_beta,
        train_loss_history=tuple(train_history),
        val_loss_history=tuple(val_history),
    )


def save_detector_bundle(bundle: TrainedDetectorBundle, path: str | Path) -> None:
    """Persist model weights, fitted preprocessor stats, and calibrated threshold to disk."""
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "input_dim": bundle.model.input_dim,
            "hidden_dims": list(bundle.model.hidden_dims),
            "bottleneck_dim": bundle.model.bottleneck_dim,
            "model_state_dict": bundle.model.state_dict(),
            "preprocessor": bundle.preprocessor.to_state_dict(),
            "threshold": float(bundle.threshold),
            "val_quantile": float(bundle.val_quantile),
            "huber_beta": float(bundle.huber_beta),
            "train_loss_history": list(bundle.train_loss_history),
            "val_loss_history": list(bundle.val_loss_history),
        }
        torch.save(payload, target)
    except OSError as exc:
        raise TlsSentinelError(f"Unable to save model checkpoint '{target}': {exc}") from exc


def load_detector_bundle(path: str | Path) -> TrainedDetectorBundle:
    """Load a `TrainedDetectorBundle` safely using `weights_only=True` deserialization."""
    target = Path(path)
    if not target.exists():
        raise TlsSentinelError(f"Model checkpoint '{target}' does not exist.")

    try:
        payload = torch.load(target, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise TlsSentinelError(f"Failed to load model checkpoint '{target}': {exc}") from exc

    if not isinstance(payload, dict) or payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise TlsSentinelError(f"Unsupported checkpoint format in '{target}'.")

    try:
        preprocessor = FeaturePreprocessor.from_state_dict(payload["preprocessor"])
        input_dim = int(payload["input_dim"])
        if input_dim != preprocessor.input_dim:
            raise TlsSentinelError(
                f"Checkpoint input_dim ({input_dim}) does not match preprocessor ({preprocessor.input_dim})."
            )

        threshold = float(payload["threshold"])
        val_quantile = float(payload["val_quantile"])
        huber_beta = float(payload["huber_beta"])
        if not math.isfinite(threshold) or threshold < 0.0:
            raise TlsSentinelError(f"Invalid checkpoint threshold: {threshold}.")
        if not math.isfinite(huber_beta) or huber_beta <= 0.0:
            raise TlsSentinelError(f"Invalid checkpoint huber_beta: {huber_beta}.")

        model = FlowAutoencoder(
            input_dim=input_dim,
            hidden_dims=tuple(int(d) for d in payload["hidden_dims"]),
            bottleneck_dim=int(payload["bottleneck_dim"]),
        )
        model.load_state_dict(payload["model_state_dict"])
        model.eval()

        return TrainedDetectorBundle(
            model=model,
            preprocessor=preprocessor,
            threshold=threshold,
            val_quantile=val_quantile,
            huber_beta=huber_beta,
            train_loss_history=tuple(float(v) for v in payload.get("train_loss_history", [])),
            val_loss_history=tuple(float(v) for v in payload.get("val_loss_history", [])),
        )
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise TlsSentinelError(f"Corrupted model parameters in '{target}': {exc}") from exc
