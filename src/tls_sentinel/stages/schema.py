from __future__ import annotations

STRING_METADATA_COLUMNS: tuple[str, ...] = (
    "client_ip",
    "server_ip",
    "sni",
    "alpn",
    "ja3",
    "ja3s",
    "ja4",
    "ja4s",
)

INT_METADATA_COLUMNS: tuple[str, ...] = (
    "flow_id",
    "ip_version",
    "client_port",
    "server_port",
    "start_timestamp_ns",
    "end_timestamp_ns",
)

METADATA_COLUMNS: tuple[str, ...] = (
    "flow_id",
    "ip_version",
    "client_ip",
    "client_port",
    "server_ip",
    "server_port",
    "start_timestamp_ns",
    "end_timestamp_ns",
    "sni",
    "alpn",
    "ja3",
    "ja3s",
    "ja4",
    "ja4s",
)

VOLUME_FEATURE_COLUMNS: tuple[str, ...] = (
    "duration_sec",
    "fwd_packets",
    "bwd_packets",
    "total_packets",
    "fwd_payload_bytes",
    "bwd_payload_bytes",
    "total_payload_bytes",
    "pkt_ratio_up_down",
    "byte_ratio_up_down",
    "packets_per_sec",
    "bytes_per_sec",
)

PACKET_SIZE_FEATURE_COLUMNS: tuple[str, ...] = (
    "pkt_size_min",
    "pkt_size_max",
    "pkt_size_mean",
    "pkt_size_std",
    "fwd_pkt_size_min",
    "fwd_pkt_size_max",
    "fwd_pkt_size_mean",
    "fwd_pkt_size_std",
    "bwd_pkt_size_min",
    "bwd_pkt_size_max",
    "bwd_pkt_size_mean",
    "bwd_pkt_size_std",
)

IAT_FEATURE_COLUMNS: tuple[str, ...] = (
    "iat_min_sec",
    "iat_max_sec",
    "iat_mean_sec",
    "iat_std_sec",
    "fwd_iat_min_sec",
    "fwd_iat_max_sec",
    "fwd_iat_mean_sec",
    "fwd_iat_std_sec",
    "bwd_iat_min_sec",
    "bwd_iat_max_sec",
    "bwd_iat_mean_sec",
    "bwd_iat_std_sec",
)

FLAG_FEATURE_COLUMNS: tuple[str, ...] = (
    "syn_count",
    "ack_count",
    "psh_count",
    "rst_count",
    "fin_count",
    "urg_count",
)

EARLY_PACKET_FEATURE_COLUMNS: tuple[str, ...] = tuple(f"early_pkt_{idx}" for idx in range(10))

HANDSHAKE_FEATURE_COLUMNS: tuple[str, ...] = (
    "is_tls",
    "tls_version_code",
    "cipher_count",
    "ext_count",
    "groups_count",
    "sig_algs_count",
    "has_sni",
    "sni_len",
    "has_alpn",
    "grease_count",
    "session_id_len",
    "has_server_hello",
    "chosen_cipher_code",
)

NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    *VOLUME_FEATURE_COLUMNS,
    *PACKET_SIZE_FEATURE_COLUMNS,
    *IAT_FEATURE_COLUMNS,
    *FLAG_FEATURE_COLUMNS,
    *EARLY_PACKET_FEATURE_COLUMNS,
    *HANDSHAKE_FEATURE_COLUMNS,
)

ALL_COLUMNS: tuple[str, ...] = (*METADATA_COLUMNS, *NUMERIC_FEATURE_COLUMNS)

INT_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        *INT_METADATA_COLUMNS,
        "fwd_packets",
        "bwd_packets",
        "total_packets",
        "fwd_payload_bytes",
        "bwd_payload_bytes",
        "total_payload_bytes",
        *FLAG_FEATURE_COLUMNS,
        *EARLY_PACKET_FEATURE_COLUMNS,
        *HANDSHAKE_FEATURE_COLUMNS,
    }
)

STRING_COLUMN_SET: frozenset[str] = frozenset(STRING_METADATA_COLUMNS)

FLOAT_COLUMN_SET: frozenset[str] = frozenset(
    col for col in ALL_COLUMNS if col not in INT_FEATURE_COLUMNS and col not in STRING_COLUMN_SET
)
