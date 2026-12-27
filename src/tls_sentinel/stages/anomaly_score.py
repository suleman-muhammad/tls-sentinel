from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from tls_sentinel.engine.pipeline import Stage
from tls_sentinel.exceptions import TlsSentinelError
from tls_sentinel.stages.feature_extract import FlowFeatureRow

if TYPE_CHECKING:
    from tls_sentinel.ml.train import TrainedDetectorBundle


@dataclass(slots=True, frozen=True)
class ScoredFlow:
    """Flow feature row annotated with its autoencoder reconstruction score and threshold verdict."""

    feature_row: FlowFeatureRow
    anomaly_score: float
    threshold: float
    is_anomalous: bool


@dataclass(slots=True, frozen=True)
class AnomalyAlert:
    """Structured anomaly alert emitted by `ThresholdFilterStage` for cryptographic audit logging."""

    flow_id: int
    ip_version: int
    client_ip: str
    client_port: int
    server_ip: str
    server_port: int
    start_timestamp_ns: int
    end_timestamp_ns: int
    sni: str
    alpn: str
    ja3: str
    ja3s: str
    ja4: str
    ja4s: str
    anomaly_score: float
    threshold: float


class AnomalyScoreStage(Stage[FlowFeatureRow, ScoredFlow]):
    """Streaming PyTorch inference stage scoring each `FlowFeatureRow` without temp files."""

    def __init__(self, detector: TrainedDetectorBundle | str | Path) -> None:
        from tls_sentinel.ml.train import TrainedDetectorBundle, load_detector_bundle

        if isinstance(detector, TrainedDetectorBundle):
            self._bundle = detector
        else:
            self._bundle = load_detector_bundle(detector)
        self._bundle.model.eval()

    @property
    def threshold(self) -> float:
        """Return calibrated anomaly reconstruction threshold."""
        return self._bundle.threshold

    def process(self, item: FlowFeatureRow) -> Iterable[ScoredFlow]:
        """Preprocess and score a single `FlowFeatureRow` under `torch.no_grad()`."""
        try:
            vec = [float(item.values[col]) for col in self._bundle.preprocessor.feature_names]
        except KeyError as exc:
            raise TlsSentinelError(f"FlowFeatureRow is missing required feature {exc}.") from exc
        scaled = self._bundle.preprocessor.transform_single(vec)
        tensor = torch.from_numpy(scaled)
        with torch.no_grad():
            err = self._bundle.model.reconstruction_error(
                tensor,
                huber_beta=self._bundle.huber_beta,
            )
            score = float(err.item())

        is_anom = score > self._bundle.threshold
        return (
            ScoredFlow(
                feature_row=item,
                anomaly_score=score,
                threshold=self._bundle.threshold,
                is_anomalous=is_anom,
            ),
        )


class ThresholdFilterStage(Stage[ScoredFlow, AnomalyAlert]):
    """Filter stage dropping benign flows and emitting `AnomalyAlert` records for anomalous flows."""

    def __init__(self, *, threshold_override: float | None = None) -> None:
        if threshold_override is not None and (
            not math.isfinite(threshold_override) or threshold_override < 0.0
        ):
            raise ValueError("threshold_override must be a finite non-negative float.")
        self._override = threshold_override
        self.benign_count = 0
        self.alert_count = 0

    def process(self, item: ScoredFlow) -> Iterable[AnomalyAlert]:
        """Emit an `AnomalyAlert` when `item.anomaly_score` exceeds the active threshold."""
        cutoff = item.threshold if self._override is None else self._override
        if item.anomaly_score <= cutoff:
            self.benign_count += 1
            return ()

        self.alert_count += 1
        vals = item.feature_row.values
        return (
            AnomalyAlert(
                flow_id=int(vals["flow_id"]),
                ip_version=int(vals["ip_version"]),
                client_ip=str(vals["client_ip"]),
                client_port=int(vals["client_port"]),
                server_ip=str(vals["server_ip"]),
                server_port=int(vals["server_port"]),
                start_timestamp_ns=int(vals["start_timestamp_ns"]),
                end_timestamp_ns=int(vals["end_timestamp_ns"]),
                sni=str(vals["sni"]),
                alpn=str(vals["alpn"]),
                ja3=str(vals["ja3"]),
                ja3s=str(vals["ja3s"]),
                ja4=str(vals["ja4"]),
                ja4s=str(vals["ja4s"]),
                anomaly_score=item.anomaly_score,
                threshold=cutoff,
            ),
        )
