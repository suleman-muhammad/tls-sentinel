from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.helpers import (
    ListSink,
    build_alpn_ext,
    build_client_hello_record,
    build_client_supported_versions_ext,
    build_ipv4_tcp_frame,
    build_pcap_bytes,
    build_server_hello_record,
    build_server_supported_version_ext,
    build_sni_ext,
    build_tls_ext,
    build_u16_list_ext,
)
from tls_sentinel.cli import main as cli_main
from tls_sentinel.exceptions import TlsSentinelError
from tls_sentinel.ml import (
    FeaturePreprocessor,
    TrainingConfig,
    evaluate_detector,
    load_detector_bundle,
    save_detector_bundle,
    score_feature_matrix,
    train_autoencoder,
)
from tls_sentinel.protocols import TCP_ACK, TCP_PSH, TCP_SYN
from tls_sentinel.sources import PcapSource
from tls_sentinel.stages import (
    ALL_COLUMNS,
    FLOAT_COLUMN_SET,
    INT_FEATURE_COLUMNS,
    METADATA_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    STRING_COLUMN_SET,
    AnomalyAlert,
    AnomalyScoreStage,
    FeatureExtractStage,
    FlowAssemblyStage,
    TcpDecodeStage,
    ThresholdFilterStage,
)


def _generate_synthetic_flow_matrices(
    *,
    n_benign_train: int = 240,
    n_benign_test: int = 60,
    n_malware_test: int = 60,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize realistic 64-D benign HTTPS matrices vs. robotic C2 exfiltration anomalies."""
    rng = np.random.default_rng(seed)
    dim = len(NUMERIC_FEATURE_COLUMNS)
    col_idx = {name: i for i, name in enumerate(NUMERIC_FEATURE_COLUMNS)}

    def _sample_benign(n: int) -> np.ndarray:
        mat = np.zeros((n, dim), dtype=np.float64)
        dur = rng.uniform(0.2, 4.0, size=n)
        fwd_p = rng.integers(5, 16, size=n)
        bwd_p = rng.integers(8, 30, size=n)
        fwd_b = rng.integers(600, 2500, size=n)
        bwd_b = rng.integers(4000, 45000, size=n)

        mat[:, col_idx["duration_sec"]] = dur
        mat[:, col_idx["fwd_packets"]] = fwd_p
        mat[:, col_idx["bwd_packets"]] = bwd_p
        mat[:, col_idx["total_packets"]] = fwd_p + bwd_p
        mat[:, col_idx["fwd_payload_bytes"]] = fwd_b
        mat[:, col_idx["bwd_payload_bytes"]] = bwd_b
        mat[:, col_idx["total_payload_bytes"]] = fwd_b + bwd_b
        mat[:, col_idx["pkt_ratio_up_down"]] = fwd_p / (bwd_p + 1.0)
        mat[:, col_idx["byte_ratio_up_down"]] = fwd_b / (bwd_b + 1.0)
        mat[:, col_idx["packets_per_sec"]] = (fwd_p + bwd_p) / dur
        mat[:, col_idx["bytes_per_sec"]] = (fwd_b + bwd_b) / dur

        mat[:, col_idx["pkt_size_mean"]] = rng.normal(750.0, 90.0, size=n).clip(100.0)
        mat[:, col_idx["pkt_size_std"]] = rng.normal(420.0, 50.0, size=n).clip(20.0)
        mat[:, col_idx["iat_mean_sec"]] = rng.uniform(0.01, 0.15, size=n)
        mat[:, col_idx["iat_std_sec"]] = rng.uniform(0.02, 0.20, size=n)

        mat[:, col_idx["early_pkt_0"]] = rng.integers(480, 560, size=n)
        mat[:, col_idx["early_pkt_1"]] = -rng.integers(120, 220, size=n)
        mat[:, col_idx["early_pkt_2"]] = -rng.integers(1200, 1460, size=n)

        mat[:, col_idx["is_tls"]] = 1
        mat[:, col_idx["tls_version_code"]] = 0x0304
        mat[:, col_idx["cipher_count"]] = rng.integers(14, 18, size=n)
        mat[:, col_idx["ext_count"]] = rng.integers(14, 18, size=n)
        mat[:, col_idx["has_sni"]] = 1
        mat[:, col_idx["sni_len"]] = rng.integers(12, 26, size=n)
        mat[:, col_idx["has_alpn"]] = 1
        mat[:, col_idx["grease_count"]] = rng.integers(3, 6, size=n)
        mat[:, col_idx["has_server_hello"]] = 1
        mat[:, col_idx["chosen_cipher_code"]] = 0x1301
        return mat

    def _sample_malware(n: int) -> np.ndarray:
        mat = np.zeros((n, dim), dtype=np.float64)
        dur = rng.uniform(180.0, 600.0, size=n)
        fwd_p = rng.integers(120, 300, size=n)
        bwd_p = rng.integers(10, 25, size=n)
        fwd_b = rng.integers(250_000, 900_000, size=n)
        bwd_b = rng.integers(400, 1200, size=n)

        mat[:, col_idx["duration_sec"]] = dur
        mat[:, col_idx["fwd_packets"]] = fwd_p
        mat[:, col_idx["bwd_packets"]] = bwd_p
        mat[:, col_idx["total_packets"]] = fwd_p + bwd_p
        mat[:, col_idx["fwd_payload_bytes"]] = fwd_b
        mat[:, col_idx["bwd_payload_bytes"]] = bwd_b
        mat[:, col_idx["total_payload_bytes"]] = fwd_b + bwd_b
        mat[:, col_idx["pkt_ratio_up_down"]] = fwd_p / (bwd_p + 1.0)
        mat[:, col_idx["byte_ratio_up_down"]] = fwd_b / (bwd_b + 1.0)
        mat[:, col_idx["packets_per_sec"]] = (fwd_p + bwd_p) / dur
        mat[:, col_idx["bytes_per_sec"]] = (fwd_b + bwd_b) / dur

        mat[:, col_idx["pkt_size_mean"]] = rng.normal(1380.0, 25.0, size=n)
        mat[:, col_idx["pkt_size_std"]] = rng.uniform(1.0, 5.0, size=n)
        mat[:, col_idx["iat_mean_sec"]] = rng.normal(2.5, 0.02, size=n)
        mat[:, col_idx["iat_std_sec"]] = rng.uniform(0.0001, 0.001, size=n)

        mat[:, col_idx["early_pkt_0"]] = rng.integers(90, 130, size=n)
        mat[:, col_idx["early_pkt_1"]] = -rng.integers(60, 85, size=n)
        mat[:, col_idx["early_pkt_2"]] = rng.integers(1400, 1460, size=n)

        mat[:, col_idx["is_tls"]] = 1
        mat[:, col_idx["tls_version_code"]] = 0x0301
        mat[:, col_idx["cipher_count"]] = 2
        mat[:, col_idx["ext_count"]] = 1
        mat[:, col_idx["has_sni"]] = 0
        mat[:, col_idx["sni_len"]] = 0
        mat[:, col_idx["has_alpn"]] = 0
        mat[:, col_idx["grease_count"]] = 0
        mat[:, col_idx["has_server_hello"]] = 1
        mat[:, col_idx["chosen_cipher_code"]] = 0x002F
        mat[:, col_idx["rst_count"]] = 1
        return mat

    return (_sample_benign(n_benign_train), _sample_benign(n_benign_test), _sample_malware(n_malware_test))


def _matrix_to_schema_dataframe(numeric_mat: np.ndarray) -> pd.DataFrame:
    """Embed a `(N, 64)` numeric feature matrix inside a valid 78-column schema DataFrame."""
    n = numeric_mat.shape[0]
    data: dict[str, object] = {}
    for col in METADATA_COLUMNS:
        if col in STRING_COLUMN_SET:
            data[col] = pd.Series(["10.0.0.1" if "ip" in col else ""] * n, dtype="string")
        else:
            data[col] = np.arange(1, n + 1, dtype=np.int64)

    for idx, col in enumerate(NUMERIC_FEATURE_COLUMNS):
        if col in INT_FEATURE_COLUMNS:
            data[col] = np.rint(numeric_mat[:, idx]).astype(np.int64)
        elif col in FLOAT_COLUMN_SET:
            data[col] = numeric_mat[:, idx].astype(np.float64)

    return pd.DataFrame(data).loc[:, list(ALL_COLUMNS)]


def test_preprocessor_zero_leakage_and_constant_feature_guard() -> None:
    """Verify `FeaturePreprocessor` fits strictly on train rows, guards zero-std columns, and handles negatives."""
    x_train = np.array(
        [
            [0.0, 10.0, -200.0],
            [0.0, 20.0, -400.0],
            [0.0, 30.0, -600.0],
        ],
        dtype=np.float64,
    )
    prep = FeaturePreprocessor(feature_names=("const_col", "pos_col", "neg_col")).fit(x_train)
    saved_mean = prep.mean_
    saved_scale = prep.scale_

    assert saved_scale[0] == 1.0
    assert saved_scale[1] > 0.0 and saved_scale[2] > 0.0

    z_train = prep.transform(x_train)
    assert z_train.dtype == np.float32
    assert np.allclose(z_train[:, 0], 0.0)
    assert np.allclose(z_train[:, 1].mean(), 0.0, atol=1e-5)

    extreme_test = np.array([[999_999.0, 1e9, -1e9]], dtype=np.float64)
    z_test = prep.transform(extreme_test)
    assert np.isfinite(z_test).all()
    assert np.array_equal(prep.mean_, saved_mean)
    assert np.array_equal(prep.scale_, saved_scale)


def test_autoencoder_training_separates_c2_beacons_from_benign_https() -> None:
    """Verify unsupervised `FlowAutoencoder` converges and achieves high AUROC/F1 on unseen C2 anomalies."""
    b_train, b_test, m_test = _generate_synthetic_flow_matrices()
    cfg = TrainingConfig(epochs=35, batch_size=32, learning_rate=2e-3, val_quantile=0.95, seed=11)
    bundle = train_autoencoder(b_train, config=cfg)

    assert bundle.train_loss_history[-1] < bundle.train_loss_history[0]
    assert bundle.threshold > 0.0

    report = evaluate_detector(bundle, benign_matrix=b_test, anomaly_matrix=m_test)
    assert report.auroc > 0.98
    assert report.f1 > 0.90
    assert report.mean_anomaly_score > report.mean_benign_score * 3.0


def test_checkpoint_roundtrip_with_weights_only_deserialization(tmp_path: Path) -> None:
    """Verify `save_detector_bundle` and `load_detector_bundle` (`weights_only=True`) preserve exact scores."""
    b_train, b_test, m_test = _generate_synthetic_flow_matrices(n_benign_train=80, n_benign_test=10, n_malware_test=10)
    bundle = train_autoencoder(b_train, config=TrainingConfig(epochs=10, batch_size=16))

    ckpt_path = tmp_path / "models" / "autoencoder.pt"
    save_detector_bundle(bundle, ckpt_path)
    reloaded = load_detector_bundle(ckpt_path)

    sample = np.vstack([b_test[:3], m_test[:3]])
    assert np.allclose(score_feature_matrix(bundle, sample), score_feature_matrix(reloaded, sample))
    assert reloaded.threshold == pytest.approx(bundle.threshold)

    bad_ckpt = tmp_path / "corrupt.pt"
    bad_ckpt.write_bytes(b"NOT_A_TORCH_ARCHIVE")
    with pytest.raises(TlsSentinelError, match="Failed to load model checkpoint"):
        load_detector_bundle(bad_ckpt)


def test_streaming_anomaly_score_and_threshold_filter_stages_from_pcap(tmp_path: Path) -> None:
    """Verify `PcapSource | ... | AnomalyScoreStage | ThresholdFilterStage | ListSink` emits structured alerts."""
    b_train, _, _ = _generate_synthetic_flow_matrices(n_benign_train=80)
    bundle = train_autoencoder(b_train, config=TrainingConfig(epochs=15, batch_size=16))

    ch = build_client_hello_record(
        ciphers=[0x002F],
        extensions_blob=build_sni_ext("c2.implant.bad") + build_alpn_ext([b"h2"]) + build_client_supported_versions_ext([0x0304]),
    )
    sh = build_server_hello_record(
        cipher_suite=0x002F,
        extensions_blob=build_server_supported_version_ext(0x0304),
    )
    frames = [
        (1, 0, build_ipv4_tcp_frame(src_ip="10.9.0.5", dst_ip="198.51.100.7", src_port=52000, dst_port=443, seq_num=1, flags=TCP_SYN), None),
        (1, 1000, build_ipv4_tcp_frame(src_ip="198.51.100.7", dst_ip="10.9.0.5", src_port=443, dst_port=52000, seq_num=50, ack_num=2, flags=TCP_SYN | TCP_ACK), None),
        (1, 2000, build_ipv4_tcp_frame(src_ip="10.9.0.5", dst_ip="198.51.100.7", src_port=52000, dst_port=443, seq_num=2, ack_num=51, flags=TCP_PSH | TCP_ACK, payload=ch), None),
        (1, 3000, build_ipv4_tcp_frame(src_ip="198.51.100.7", dst_ip="10.9.0.5", src_port=443, dst_port=52000, seq_num=51, ack_num=2 + len(ch), flags=TCP_PSH | TCP_ACK, payload=sh), None),
    ]
    pcap_path = tmp_path / "live.pcap"
    pcap_path.write_bytes(build_pcap_bytes(frames))

    gate = ThresholdFilterStage(threshold_override=0.0)
    sink: ListSink[AnomalyAlert] = ListSink()
    (
        PcapSource(pcap_path)
        | TcpDecodeStage()
        | FlowAssemblyStage()
        | FeatureExtractStage()
        | AnomalyScoreStage(bundle)
        | gate
        | sink
    ).run()

    assert gate.alert_count == 1
    assert len(sink.items) == 1
    alert = sink.items[0]
    assert alert.client_ip == "10.9.0.5"
    assert alert.server_ip == "198.51.100.7"
    assert alert.sni == "c2.implant.bad"
    assert alert.ja4.startswith("t13d0103h2_")
    assert alert.anomaly_score > 0.0


def test_cli_train_and_evaluate_end_to_end_on_parquet_tables(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `tls-sentinel train` and `tls-sentinel evaluate` CLI workflow and parameter validation."""
    b_train, b_test, m_test = _generate_synthetic_flow_matrices(
        n_benign_train=120,
        n_benign_test=30,
        n_malware_test=30,
    )
    train_pq = tmp_path / "benign_train.parquet"
    b_test_pq = tmp_path / "benign_test.parquet"
    m_test_pq = tmp_path / "malware_test.parquet"
    model_pt = tmp_path / "detector.pt"

    _matrix_to_schema_dataframe(b_train).to_parquet(train_pq, index=False)
    _matrix_to_schema_dataframe(b_test).to_parquet(b_test_pq, index=False)
    _matrix_to_schema_dataframe(m_test).to_parquet(m_test_pq, index=False)

    code_train = cli_main(
        ["train", str(train_pq), "-o", str(model_pt), "--epochs", "25", "--val-quantile", "0.95"]
    )
    out_train = capsys.readouterr().out
    assert code_train == 0
    assert "Model saved" in out_train
    assert model_pt.exists()

    code_eval = cli_main(
        ["evaluate", "--model", str(model_pt), "--benign", str(b_test_pq), "--anomaly", str(m_test_pq)]
    )
    out_eval = capsys.readouterr().out
    assert code_eval == 0
    assert "AUROC:" in out_eval and "Precision:" in out_eval

    bad_q = cli_main(["train", str(train_pq), "-o", str(model_pt), "--val-quantile", "1.5"])
    assert bad_q == 1


def test_negative_and_64bit_seeds_and_invalid_threshold_overrides() -> None:
    """Verify negative or 64-bit training seeds succeed and invalid `ThresholdFilterStage` overrides fail fast."""
    b_train, _, _ = _generate_synthetic_flow_matrices(n_benign_train=32)
    bundle = train_autoencoder(
        b_train,
        config=TrainingConfig(epochs=3, batch_size=16, seed=-99),
    )
    assert bundle.threshold >= 0.0

    with pytest.raises(TlsSentinelError, match="huber_beta must be a finite positive"):
        train_autoencoder(b_train, config=TrainingConfig(epochs=2, huber_beta=0.0))

    with pytest.raises(ValueError, match="threshold_override"):
        ThresholdFilterStage(threshold_override=-0.1)
