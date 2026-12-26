from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.helpers import (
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
from tls_sentinel.protocols import TCP_ACK, TCP_PSH, TCP_SYN
from tls_sentinel.sinks import CsvSink, ParquetSink, load_feature_dataframe, resolve_tabular_format
from tls_sentinel.sources import PcapSource
from tls_sentinel.stages import (
    ALL_COLUMNS,
    FLOAT_COLUMN_SET,
    INT_FEATURE_COLUMNS,
    METADATA_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    STRING_COLUMN_SET,
    FeatureExtractStage,
    FlowAssemblyStage,
    TcpDecodeStage,
)


def _write_mixed_capture(pcap_path: Path) -> None:
    """Create a synthetic `.pcap` with a TLS 1.3 flow, an HTTP plaintext flow, and a 1-packet SYN scan."""
    ch = build_client_hello_record(
        ciphers=[0x0A0A, 0x1301, 0x1302],
        session_id=b"\x55" * 32,
        extensions_blob=(
            build_tls_ext(0x2A2A, b"")
            + build_sni_ext("telemetry.sentinel.io")
            + build_u16_list_ext(0x000A, [0x001D, 0x0017])
            + build_u16_list_ext(0x000D, [0x0403, 0x0804])
            + build_alpn_ext([b"h2"])
            + build_client_supported_versions_ext([0x0304])
        ),
    )
    sh = build_server_hello_record(
        cipher_suite=0x1301,
        extensions_blob=build_server_supported_version_ext(0x0304) + build_alpn_ext([b"h2"]),
    )

    records = [
        (10, 0, build_ipv4_tcp_frame(src_ip="10.1.0.2", dst_ip="1.1.1.1", src_port=50100, dst_port=443, seq_num=10, flags=TCP_SYN), None),
        (10, 5_000, build_ipv4_tcp_frame(src_ip="1.1.1.1", dst_ip="10.1.0.2", src_port=443, dst_port=50100, seq_num=90, ack_num=11, flags=TCP_SYN | TCP_ACK), None),
        (10, 10_000, build_ipv4_tcp_frame(src_ip="10.1.0.2", dst_ip="1.1.1.1", src_port=50100, dst_port=443, seq_num=11, ack_num=91, flags=TCP_PSH | TCP_ACK, payload=ch), None),
        (10, 20_000, build_ipv4_tcp_frame(src_ip="1.1.1.1", dst_ip="10.1.0.2", src_port=443, dst_port=50100, seq_num=91, ack_num=11 + len(ch), flags=TCP_PSH | TCP_ACK, payload=sh), None),
        (10, 50_000, build_ipv4_tcp_frame(src_ip="10.1.0.2", dst_ip="1.1.1.1", src_port=50100, dst_port=443, seq_num=11 + len(ch), ack_num=91 + len(sh), flags=TCP_PSH | TCP_ACK, payload=b"\x17\x03\x03\x00\x20" + b"X" * 32), None),
        (11, 0, build_ipv4_tcp_frame(src_ip="10.1.0.3", dst_ip="93.184.216.34", src_port=50200, dst_port=80, seq_num=500, flags=TCP_SYN), None),
        (11, 10_000, build_ipv4_tcp_frame(src_ip="10.1.0.3", dst_ip="93.184.216.34", src_port=50200, dst_port=80, seq_num=501, flags=TCP_PSH | TCP_ACK, payload=b"GET / HTTP/1.1\r\n\r\n"), None),
        (12, 0, build_ipv4_tcp_frame(src_ip="10.1.0.9", dst_ip="8.8.8.8", src_port=50300, dst_port=443, seq_num=777, flags=TCP_SYN), None),
    ]
    pcap_path.write_bytes(build_pcap_bytes(records))


def test_schema_column_sets_are_complete_and_disjoint() -> None:
    """Verify schema metadata, numeric, string, int, and float column sets partition `ALL_COLUMNS` cleanly."""
    assert len(METADATA_COLUMNS) == 14
    assert len(NUMERIC_FEATURE_COLUMNS) == 64
    assert len(ALL_COLUMNS) == 78
    assert len(set(ALL_COLUMNS)) == 78

    assert STRING_COLUMN_SET.isdisjoint(INT_FEATURE_COLUMNS)
    assert STRING_COLUMN_SET.isdisjoint(FLOAT_COLUMN_SET)
    assert INT_FEATURE_COLUMNS.isdisjoint(FLOAT_COLUMN_SET)
    assert (STRING_COLUMN_SET | INT_FEATURE_COLUMNS | FLOAT_COLUMN_SET) == set(ALL_COLUMNS)


def test_extract_tls_and_plaintext_flows_to_csv_and_parquet_with_exact_parity(
    tmp_path: Path,
) -> None:
    """Verify `tls-sentinel extract` writes identical, NaN-free CSV and Parquet feature tables."""
    pcap_path = tmp_path / "traffic.pcap"
    csv_path = tmp_path / "out" / "features.csv"
    pq_path = tmp_path / "out" / "features.parquet"
    _write_mixed_capture(pcap_path)

    assert cli_main(["extract", str(pcap_path), "-o", str(csv_path), "--quiet"]) == 0
    assert cli_main(["extract", str(pcap_path), "-o", str(pq_path), "--quiet"]) == 0

    df_csv = load_feature_dataframe(csv_path)
    df_pq = load_feature_dataframe(pq_path)

    pd.testing.assert_frame_equal(df_csv, df_pq)
    assert len(df_pq) == 3
    assert not df_pq.isna().any().any()

    numeric_mat = df_pq.loc[:, list(NUMERIC_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    assert numeric_mat.shape == (3, 64)
    assert np.isfinite(numeric_mat).all()

    tls_row = df_pq.iloc[0]
    assert tls_row["is_tls"] == 1
    assert tls_row["sni"] == "telemetry.sentinel.io"
    assert tls_row["alpn"] == "h2"
    assert str(tls_row["ja4"]).startswith("t13d0205h2_")
    assert str(tls_row["ja4s"]).startswith("t1302h2_1301_")
    assert tls_row["ext_count"] == 5
    assert tls_row["grease_count"] == 2
    assert tls_row["has_server_hello"] == 1

    http_row = df_pq.iloc[1]
    assert http_row["is_tls"] == 0
    assert http_row["sni"] == ""
    assert http_row["ja4"] == ""

    syn_scan_row = df_pq.iloc[2]
    assert syn_scan_row["duration_sec"] == 0.0
    assert syn_scan_row["packets_per_sec"] == 0.0
    assert syn_scan_row["bytes_per_sec"] == 0.0


def test_parquet_chunked_batch_flushing_and_empty_capture_tables(tmp_path: Path) -> None:
    """Verify multi-batch Parquet flushing (`batch_size=2`) and empty 0-flow CSV/Parquet files."""
    frames = [
        (idx, 0, build_ipv4_tcp_frame(src_port=51000 + idx, dst_port=443, flags=TCP_SYN), None)
        for idx in range(5)
    ]
    five_pcap = tmp_path / "five.pcap"
    five_pcap.write_bytes(build_pcap_bytes(frames))

    pq_chunked = tmp_path / "chunked.parquet"
    sink = ParquetSink(pq_chunked, batch_size=2)
    (PcapSource(five_pcap) | TcpDecodeStage() | FlowAssemblyStage() | FeatureExtractStage() | sink).run()

    loaded = load_feature_dataframe(pq_chunked)
    assert len(loaded) == 5
    assert list(loaded["client_port"]) == [51000, 51001, 51002, 51003, 51004]

    empty_pcap = tmp_path / "empty.pcap"
    empty_pcap.write_bytes(build_pcap_bytes([]))
    empty_csv = tmp_path / "empty.csv"
    empty_pq = tmp_path / "empty.parquet"

    (PcapSource(empty_pcap) | TcpDecodeStage() | FlowAssemblyStage() | FeatureExtractStage() | CsvSink(empty_csv)).run()
    (PcapSource(empty_pcap) | TcpDecodeStage() | FlowAssemblyStage() | FeatureExtractStage() | ParquetSink(empty_pq)).run()

    df_empty_csv = load_feature_dataframe(empty_csv)
    df_empty_pq = load_feature_dataframe(empty_pq)
    assert len(df_empty_csv) == 0 and len(df_empty_pq) == 0
    pd.testing.assert_frame_equal(df_empty_csv, df_empty_pq)


def test_cli_extract_format_override_report_and_error_handling(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--format`, stage report output, and exit code 1 on invalid paths or extensions."""
    pcap_path = tmp_path / "sample.pcap"
    _write_mixed_capture(pcap_path)
    custom_out = tmp_path / "table.custom"

    code = cli_main(["extract", str(pcap_path), "-o", str(custom_out), "--format", "parquet"])
    out_text = capsys.readouterr().out
    assert code == 0
    assert "Extraction complete" in out_text
    assert "FlowAssemblyStage" in out_text

    df = load_feature_dataframe(custom_out, fmt="parquet")
    assert len(df) == 3

    bad_ext_code = cli_main(["extract", str(pcap_path), "-o", str(custom_out)])
    err_text = capsys.readouterr().err
    assert bad_ext_code == 1
    assert "Cannot infer output format" in err_text

    missing_code = cli_main(["extract", str(tmp_path / "nope.pcap"), "-o", str(tmp_path / "x.csv")])
    assert missing_code == 1

    with pytest.raises(TlsSentinelError):
        resolve_tabular_format("out.csv", fmt="xml")


def test_load_feature_dataframe_rejects_missing_columns_and_corrupt_files(tmp_path: Path) -> None:
    """Verify malformed Parquet files or CSVs missing required schema columns raise `TlsSentinelError`."""
    incomplete_csv = tmp_path / "incomplete.csv"
    incomplete_csv.write_text("flow_id,client_ip\n1,10.0.0.1\n", encoding="utf-8")
    with pytest.raises(TlsSentinelError, match="missing .* required schema columns"):
        load_feature_dataframe(incomplete_csv)

    bad_types_csv = tmp_path / "bad_types.csv"
    header = ",".join(ALL_COLUMNS)
    row = ",".join(["not_an_int"] * len(ALL_COLUMNS))
    bad_types_csv.write_text(f"{header}\n{row}\n", encoding="utf-8")
    with pytest.raises(TlsSentinelError, match="Invalid column data types"):
        load_feature_dataframe(bad_types_csv)

    corrupt_pq = tmp_path / "corrupt.parquet"
    corrupt_pq.write_bytes(b"NOT_PARQUET_MAGIC")
    with pytest.raises(TlsSentinelError, match="Failed to read feature table"):
        load_feature_dataframe(corrupt_pq)
