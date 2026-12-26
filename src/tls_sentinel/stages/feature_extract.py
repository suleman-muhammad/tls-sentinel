from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from tls_sentinel.engine.pipeline import Stage
from tls_sentinel.protocols.ja import count_grease_values
from tls_sentinel.protocols.tls import is_grease
from tls_sentinel.stages.flow_assemble import CompletedFlow
from tls_sentinel.stages.schema import ALL_COLUMNS, NUMERIC_FEATURE_COLUMNS

FeatureValue = str | int | float


def _safe_float(val: float) -> float:
    """Return `val` if finite, otherwise fall back to `0.0`."""
    if math.isfinite(val):
        return float(val)
    return 0.0


@dataclass(slots=True, frozen=True)
class FlowFeatureRow:
    """Immutable flat feature row containing flow metadata and numeric Hybrid ML features."""

    values: dict[str, FeatureValue]

    @property
    def flow_id(self) -> int:
        """Return integer flow identifier."""
        return int(self.values["flow_id"])

    @property
    def client_ip(self) -> str:
        """Return formatted client IP address string."""
        return str(self.values["client_ip"])

    @property
    def server_ip(self) -> str:
        """Return formatted server IP address string."""
        return str(self.values["server_ip"])

    @property
    def sni(self) -> str:
        """Return extracted TLS SNI hostname, or empty string if absent."""
        return str(self.values["sni"])

    @property
    def ja4(self) -> str:
        """Return extracted JA4 client fingerprint, or empty string if absent."""
        return str(self.values["ja4"])

    def numeric_vector(self) -> list[float]:
        """Extract ordered float values corresponding to `NUMERIC_FEATURE_COLUMNS`."""
        return [float(self.values[col]) for col in NUMERIC_FEATURE_COLUMNS]


def _extract_metadata(flow: CompletedFlow, out: dict[str, FeatureValue]) -> None:
    """Populate non-ML flow identity and TLS fingerprint string fields."""
    ch = flow.client_hello
    sh = flow.server_hello
    alpn_val = ""
    if ch is not None and ch.first_alpn_str is not None:
        alpn_val = ch.first_alpn_str
    elif sh is not None and sh.selected_alpn_str is not None:
        alpn_val = sh.selected_alpn_str

    fps = flow.fingerprints
    out["flow_id"] = flow.flow_id
    out["ip_version"] = flow.ip_version
    out["client_ip"] = flow.client_ip_str
    out["client_port"] = flow.client_port
    out["server_ip"] = flow.server_ip_str
    out["server_port"] = flow.server_port
    out["start_timestamp_ns"] = flow.start_timestamp_ns
    out["end_timestamp_ns"] = flow.end_timestamp_ns
    out["sni"] = ch.sni if (ch is not None and ch.sni is not None) else ""
    out["alpn"] = alpn_val
    out["ja3"] = fps.ja3 or ""
    out["ja3s"] = fps.ja3s or ""
    out["ja4"] = fps.ja4 or ""
    out["ja4s"] = fps.ja4s or ""


def _extract_volume_and_rates(flow: CompletedFlow, out: dict[str, FeatureValue]) -> None:
    """Populate directional packet/byte volumes, up/down ratios, and throughput rates."""
    dur = _safe_float(flow.duration_sec)
    total_pkts = flow.total_packets
    total_bytes = flow.total_payload_bytes

    out["duration_sec"] = dur
    out["fwd_packets"] = flow.fwd_packets
    out["bwd_packets"] = flow.bwd_packets
    out["total_packets"] = total_pkts
    out["fwd_payload_bytes"] = flow.fwd_payload_bytes
    out["bwd_payload_bytes"] = flow.bwd_payload_bytes
    out["total_payload_bytes"] = total_bytes
    out["pkt_ratio_up_down"] = _safe_float(flow.fwd_packets / (flow.bwd_packets + 1.0))
    out["byte_ratio_up_down"] = _safe_float(
        flow.fwd_payload_bytes / (flow.bwd_payload_bytes + 1.0)
    )
    out["packets_per_sec"] = _safe_float(total_pkts / dur) if dur > 0.0 else 0.0
    out["bytes_per_sec"] = _safe_float(total_bytes / dur) if dur > 0.0 else 0.0


def _extract_distributions(flow: CompletedFlow, out: dict[str, FeatureValue]) -> None:
    """Populate Welford size and inter-arrival time distribution statistics."""
    t_sz, f_sz, b_sz = flow.total_pkt_size, flow.fwd_pkt_size, flow.bwd_pkt_size
    out["pkt_size_min"] = _safe_float(t_sz.min_val)
    out["pkt_size_max"] = _safe_float(t_sz.max_val)
    out["pkt_size_mean"] = _safe_float(t_sz.mean)
    out["pkt_size_std"] = _safe_float(t_sz.std)

    out["fwd_pkt_size_min"] = _safe_float(f_sz.min_val)
    out["fwd_pkt_size_max"] = _safe_float(f_sz.max_val)
    out["fwd_pkt_size_mean"] = _safe_float(f_sz.mean)
    out["fwd_pkt_size_std"] = _safe_float(f_sz.std)

    out["bwd_pkt_size_min"] = _safe_float(b_sz.min_val)
    out["bwd_pkt_size_max"] = _safe_float(b_sz.max_val)
    out["bwd_pkt_size_mean"] = _safe_float(b_sz.mean)
    out["bwd_pkt_size_std"] = _safe_float(b_sz.std)

    t_iat, f_iat, b_iat = flow.total_iat_sec, flow.fwd_iat_sec, flow.bwd_iat_sec
    out["iat_min_sec"] = _safe_float(t_iat.min_val)
    out["iat_max_sec"] = _safe_float(t_iat.max_val)
    out["iat_mean_sec"] = _safe_float(t_iat.mean)
    out["iat_std_sec"] = _safe_float(t_iat.std)

    out["fwd_iat_min_sec"] = _safe_float(f_iat.min_val)
    out["fwd_iat_max_sec"] = _safe_float(f_iat.max_val)
    out["fwd_iat_mean_sec"] = _safe_float(f_iat.mean)
    out["fwd_iat_std_sec"] = _safe_float(f_iat.std)

    out["bwd_iat_min_sec"] = _safe_float(b_iat.min_val)
    out["bwd_iat_max_sec"] = _safe_float(b_iat.max_val)
    out["bwd_iat_mean_sec"] = _safe_float(b_iat.mean)
    out["bwd_iat_std_sec"] = _safe_float(b_iat.std)


def _extract_flags_and_early_packets(flow: CompletedFlow, out: dict[str, FeatureValue]) -> None:
    """Populate TCP control flag counts and the first 10 signed payload lengths."""
    out["syn_count"] = flow.syn_count
    out["ack_count"] = flow.ack_count
    out["psh_count"] = flow.psh_count
    out["rst_count"] = flow.rst_count
    out["fin_count"] = flow.fin_count
    out["urg_count"] = flow.urg_count

    padded = list(flow.early_pkt_lengths[:10])
    if len(padded) < 10:
        padded.extend([0] * (10 - len(padded)))
    for idx, val in enumerate(padded):
        out[f"early_pkt_{idx}"] = int(val)


def _extract_handshake_numerics(flow: CompletedFlow, out: dict[str, FeatureValue]) -> None:
    """Populate numeric TLS handshake structural counts for ML ingestion."""
    ch = flow.client_hello
    sh = flow.server_hello

    is_tls = 1 if (ch is not None or sh is not None) else 0
    if sh is not None:
        ver_code = sh.effective_version
    elif ch is not None:
        ver_code = ch.effective_version
    else:
        ver_code = 0

    if ch is not None:
        cipher_cnt = sum(1 for c in ch.cipher_suites if not is_grease(c))
        ext_cnt = sum(1 for e in ch.extensions if not is_grease(e))
        groups_cnt = sum(1 for g in ch.supported_groups if not is_grease(g))
        sigs_cnt = sum(1 for s in ch.signature_algorithms if not is_grease(s))
        sni_str = ch.sni or ""
        has_sni = 1 if sni_str else 0
        sni_len = len(sni_str)
        has_alpn = 1 if ch.alpn_protocols else 0
        grease_cnt = count_grease_values(ch)
        sid_len = ch.session_id_len
    else:
        cipher_cnt = 0
        ext_cnt = 0
        groups_cnt = 0
        sigs_cnt = 0
        has_sni = 0
        sni_len = 0
        has_alpn = 0
        grease_cnt = 0
        sid_len = 0

    out["is_tls"] = is_tls
    out["tls_version_code"] = ver_code
    out["cipher_count"] = cipher_cnt
    out["ext_count"] = ext_cnt
    out["groups_count"] = groups_cnt
    out["sig_algs_count"] = sigs_cnt
    out["has_sni"] = has_sni
    out["sni_len"] = sni_len
    out["has_alpn"] = has_alpn
    out["grease_count"] = grease_cnt
    out["session_id_len"] = sid_len
    out["has_server_hello"] = 1 if sh is not None else 0
    out["chosen_cipher_code"] = sh.cipher_suite if sh is not None else 0


def extract_flow_features(flow: CompletedFlow) -> FlowFeatureRow:
    """Convert a `CompletedFlow` into a schema-validated `FlowFeatureRow`."""
    row: dict[str, FeatureValue] = {}
    _extract_metadata(flow, row)
    _extract_volume_and_rates(flow, row)
    _extract_distributions(flow, row)
    _extract_flags_and_early_packets(flow, row)
    _extract_handshake_numerics(flow, row)

    if len(row) != len(ALL_COLUMNS):
        missing = [c for c in ALL_COLUMNS if c not in row]
        raise RuntimeError(f"Feature row mismatch against schema; missing: {missing}")

    return FlowFeatureRow(values=row)


class FeatureExtractStage(Stage[CompletedFlow, FlowFeatureRow]):
    """Stateless pipeline filter transforming each `CompletedFlow` into a `FlowFeatureRow`."""

    def process(self, item: CompletedFlow) -> Iterable[FlowFeatureRow]:
        """Extract one schema-ordered `FlowFeatureRow` from `item`."""
        return (extract_flow_features(item),)
