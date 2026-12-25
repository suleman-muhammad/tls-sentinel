from __future__ import annotations

import socket
from collections.abc import Iterable
from dataclasses import dataclass

from tls_sentinel.engine.pipeline import Stage
from tls_sentinel.protocols.ja import TlsFingerprints, build_tls_fingerprints
from tls_sentinel.protocols.tcp import TcpSegment
from tls_sentinel.protocols.tls import ClientHelloInfo, ServerHelloInfo
from tls_sentinel.stages.reassembler import HandshakeReassembler
from tls_sentinel.stages.welford import SummaryStats, WelfordAccumulator

DEFAULT_IDLE_TIMEOUT_SEC = 120.0
DEFAULT_EARLY_PACKET_COUNT = 10

WELL_KNOWN_TLS_PORTS: frozenset[int] = frozenset({443, 465, 636, 853, 993, 995, 8443})

Endpoint = tuple[bytes, int]
FlowKey = tuple[Endpoint, Endpoint]


def _make_flow_key(ep_a: Endpoint, ep_b: Endpoint) -> FlowKey:
    """Construct a canonical direction-agnostic 5-tuple dictionary key."""
    if ep_a <= ep_b:
        return (ep_a, ep_b)
    return (ep_b, ep_a)


def _orient_client_server(seg: TcpSegment) -> tuple[Endpoint, Endpoint]:
    """Determine `(client_endpoint, server_endpoint)` from SYN flags or well-known TLS ports."""
    src = (seg.src_ip, seg.src_port)
    dst = (seg.dst_ip, seg.dst_port)

    if seg.is_syn and not seg.is_ack:
        return (src, dst)
    if seg.is_syn and seg.is_ack:
        return (dst, src)

    if seg.dst_port in WELL_KNOWN_TLS_PORTS and seg.src_port not in WELL_KNOWN_TLS_PORTS:
        return (src, dst)
    if seg.src_port in WELL_KNOWN_TLS_PORTS and seg.dst_port not in WELL_KNOWN_TLS_PORTS:
        return (dst, src)

    return (src, dst)


@dataclass(slots=True, frozen=True)
class CompletedFlow:
    """Immutable bidirectional TCP flow summary with online statistics and TLS fingerprints."""

    flow_id: int
    ip_version: int
    client_ip: bytes
    client_port: int
    server_ip: bytes
    server_port: int
    start_timestamp_ns: int
    end_timestamp_ns: int
    fwd_packets: int
    bwd_packets: int
    fwd_payload_bytes: int
    bwd_payload_bytes: int
    fwd_wire_bytes: int
    bwd_wire_bytes: int
    total_pkt_size: SummaryStats
    fwd_pkt_size: SummaryStats
    bwd_pkt_size: SummaryStats
    total_iat_sec: SummaryStats
    fwd_iat_sec: SummaryStats
    bwd_iat_sec: SummaryStats
    syn_count: int
    ack_count: int
    psh_count: int
    rst_count: int
    fin_count: int
    urg_count: int
    early_pkt_lengths: tuple[int, ...]
    client_hello: ClientHelloInfo | None
    server_hello: ServerHelloInfo | None
    fingerprints: TlsFingerprints

    @property
    def client_ip_str(self) -> str:
        """Format `client_ip` into standard IPv4 or IPv6 text."""
        family = socket.AF_INET if self.ip_version == 4 else socket.AF_INET6
        return socket.inet_ntop(family, self.client_ip)

    @property
    def server_ip_str(self) -> str:
        """Format `server_ip` into standard IPv4 or IPv6 text."""
        family = socket.AF_INET if self.ip_version == 4 else socket.AF_INET6
        return socket.inet_ntop(family, self.server_ip)

    @property
    def duration_sec(self) -> float:
        """Return total flow duration in non-negative seconds."""
        return max(0, self.end_timestamp_ns - self.start_timestamp_ns) / 1_000_000_000.0

    @property
    def total_packets(self) -> int:
        """Return combined forward and backward packet count."""
        return self.fwd_packets + self.bwd_packets

    @property
    def total_payload_bytes(self) -> int:
        """Return combined forward and backward TCP payload byte count."""
        return self.fwd_payload_bytes + self.bwd_payload_bytes


class _ActiveFlow:
    """Mutable in-flight state for a single bidirectional TCP connection."""

    __slots__ = (
        "_bwd_iat",
        "_bwd_reasm",
        "_bwd_size",
        "_early_cap",
        "_early_pkts",
        "_fwd_iat",
        "_fwd_reasm",
        "_fwd_size",
        "_last_bwd_ts_ns",
        "_last_fwd_ts_ns",
        "_total_iat",
        "_total_size",
        "_use_wire_frame_len",
        "ack_count",
        "bwd_packets",
        "bwd_payload_bytes",
        "bwd_wire_bytes",
        "client_ep",
        "client_hello",
        "end_timestamp_ns",
        "fin_count",
        "flow_id",
        "fwd_packets",
        "fwd_payload_bytes",
        "fwd_wire_bytes",
        "initial_client_syn_seq",
        "ip_version",
        "last_timestamp_ns",
        "psh_count",
        "rst_count",
        "seen_fin",
        "seen_rst",
        "server_ep",
        "server_hello",
        "start_timestamp_ns",
        "syn_count",
        "urg_count",
    )

    def __init__(
        self,
        flow_id: int,
        seg: TcpSegment,
        *,
        early_packet_count: int,
        use_wire_frame_len: bool,
    ) -> None:
        client_ep, server_ep = _orient_client_server(seg)
        self.flow_id = flow_id
        self.ip_version = seg.ip_version
        self.client_ep = client_ep
        self.server_ep = server_ep

        self.start_timestamp_ns = seg.timestamp_ns
        self.end_timestamp_ns = seg.timestamp_ns
        self.last_timestamp_ns = seg.timestamp_ns
        self._last_fwd_ts_ns: int | None = None
        self._last_bwd_ts_ns: int | None = None

        self.fwd_packets = 0
        self.bwd_packets = 0
        self.fwd_payload_bytes = 0
        self.bwd_payload_bytes = 0
        self.fwd_wire_bytes = 0
        self.bwd_wire_bytes = 0

        self._total_size = WelfordAccumulator()
        self._fwd_size = WelfordAccumulator()
        self._bwd_size = WelfordAccumulator()

        self._total_iat = WelfordAccumulator()
        self._fwd_iat = WelfordAccumulator()
        self._bwd_iat = WelfordAccumulator()

        self.syn_count = 0
        self.ack_count = 0
        self.psh_count = 0
        self.rst_count = 0
        self.fin_count = 0
        self.urg_count = 0

        self.seen_fin = False
        self.seen_rst = False
        self.initial_client_syn_seq: int | None = None

        self._early_cap = early_packet_count
        self._use_wire_frame_len = use_wire_frame_len
        self._early_pkts: list[int] = []

        self._fwd_reasm = HandshakeReassembler(is_client=True)
        self._bwd_reasm = HandshakeReassembler(is_client=False)
        self.client_hello: ClientHelloInfo | None = None
        self.server_hello: ServerHelloInfo | None = None

        self.update(seg)

    def should_split_on_new_syn(self, seg: TcpSegment) -> bool:
        """Return True if `seg` is a new connection's pure SYN arriving after FIN or RST teardown."""
        if not (self.seen_fin or self.seen_rst):
            return False
        if not (seg.is_syn and not seg.is_ack):
            return False
        if self.initial_client_syn_seq is not None and seg.seq_num == self.initial_client_syn_seq:
            return False
        return True

    def _update_flags(self, seg: TcpSegment) -> None:
        """Increment TCP flag counters and mark FIN/RST teardown flags."""
        if seg.is_syn:
            self.syn_count += 1
        if seg.is_ack:
            self.ack_count += 1
        if seg.is_psh:
            self.psh_count += 1
        if seg.is_rst:
            self.rst_count += 1
            self.seen_rst = True
        if seg.is_fin:
            self.fin_count += 1
            self.seen_fin = True
        if seg.is_urg:
            self.urg_count += 1

    def _update_handshake(self, seg: TcpSegment, *, is_forward: bool) -> None:
        """Feed SYN sequence anchors and payload slices into the directional TLS reassembler."""
        if is_forward:
            if seg.is_syn:
                if self.initial_client_syn_seq is None:
                    self.initial_client_syn_seq = seg.seq_num
                self._fwd_reasm.observe_syn(seg.seq_num)
            if self.client_hello is None and seg.payload:
                payload_seq = ((seg.seq_num + 1) & 0xFFFFFFFF) if seg.is_syn else seg.seq_num
                res = self._fwd_reasm.feed(payload_seq, seg.payload)
                if isinstance(res, ClientHelloInfo):
                    self.client_hello = res
        else:
            if seg.is_syn:
                self._bwd_reasm.observe_syn(seg.seq_num)
            if self.server_hello is None and seg.payload:
                payload_seq = ((seg.seq_num + 1) & 0xFFFFFFFF) if seg.is_syn else seg.seq_num
                res = self._bwd_reasm.feed(payload_seq, seg.payload)
                if isinstance(res, ServerHelloInfo):
                    self.server_hello = res

    def update(self, seg: TcpSegment) -> None:
        """Incorporate a single `TcpSegment` into directional counters, IATs, sizes, and TLS state."""
        is_first = (self.fwd_packets + self.bwd_packets) == 0
        ts = seg.timestamp_ns

        if not is_first:
            iat_sec = max(0, ts - self.last_timestamp_ns) / 1_000_000_000.0
            self._total_iat.update(iat_sec)

        if ts < self.start_timestamp_ns:
            self.start_timestamp_ns = ts
        if ts > self.end_timestamp_ns:
            self.end_timestamp_ns = ts
        if ts > self.last_timestamp_ns:
            self.last_timestamp_ns = ts

        is_forward = (seg.src_ip, seg.src_port) == self.client_ep
        size_val = float(seg.wire_frame_len if self._use_wire_frame_len else seg.wire_payload_len)
        self._total_size.update(size_val)

        if is_forward:
            if self._last_fwd_ts_ns is not None:
                self._fwd_iat.update(max(0, ts - self._last_fwd_ts_ns) / 1_000_000_000.0)
            self._last_fwd_ts_ns = ts
            self.fwd_packets += 1
            self.fwd_payload_bytes += seg.wire_payload_len
            self.fwd_wire_bytes += seg.wire_frame_len
            self._fwd_size.update(size_val)
        else:
            if self._last_bwd_ts_ns is not None:
                self._bwd_iat.update(max(0, ts - self._last_bwd_ts_ns) / 1_000_000_000.0)
            self._last_bwd_ts_ns = ts
            self.bwd_packets += 1
            self.bwd_payload_bytes += seg.wire_payload_len
            self.bwd_wire_bytes += seg.wire_frame_len
            self._bwd_size.update(size_val)

        if seg.wire_payload_len > 0 and len(self._early_pkts) < self._early_cap:
            signed_len = seg.wire_payload_len if is_forward else -seg.wire_payload_len
            self._early_pkts.append(signed_len)

        self._update_flags(seg)
        self._update_handshake(seg, is_forward=is_forward)

    def freeze(self) -> CompletedFlow:
        """Finalize mutable accumulators, pad early-packet slots, and compute JA3/JA4 fingerprints."""
        pad_needed = self._early_cap - len(self._early_pkts)
        early_tuple = tuple(self._early_pkts) + (0,) * max(0, pad_needed)
        fps = build_tls_fingerprints(self.client_hello, self.server_hello)

        return CompletedFlow(
            flow_id=self.flow_id,
            ip_version=self.ip_version,
            client_ip=self.client_ep[0],
            client_port=self.client_ep[1],
            server_ip=self.server_ep[0],
            server_port=self.server_ep[1],
            start_timestamp_ns=self.start_timestamp_ns,
            end_timestamp_ns=self.end_timestamp_ns,
            fwd_packets=self.fwd_packets,
            bwd_packets=self.bwd_packets,
            fwd_payload_bytes=self.fwd_payload_bytes,
            bwd_payload_bytes=self.bwd_payload_bytes,
            fwd_wire_bytes=self.fwd_wire_bytes,
            bwd_wire_bytes=self.bwd_wire_bytes,
            total_pkt_size=self._total_size.snapshot(),
            fwd_pkt_size=self._fwd_size.snapshot(),
            bwd_pkt_size=self._bwd_size.snapshot(),
            total_iat_sec=self._total_iat.snapshot(),
            fwd_iat_sec=self._fwd_iat.snapshot(),
            bwd_iat_sec=self._bwd_iat.snapshot(),
            syn_count=self.syn_count,
            ack_count=self.ack_count,
            psh_count=self.psh_count,
            rst_count=self.rst_count,
            fin_count=self.fin_count,
            urg_count=self.urg_count,
            early_pkt_lengths=early_tuple,
            client_hello=self.client_hello,
            server_hello=self.server_hello,
            fingerprints=fps,
        )


class FlowAssemblyStage(Stage[TcpSegment, CompletedFlow]):
    """Stateful 5-tuple TCP flow tracker performing O(1) idle eviction, FIN/RST splitting, and TLS handshake reassembly."""

    def __init__(
        self,
        *,
        idle_timeout_sec: float = DEFAULT_IDLE_TIMEOUT_SEC,
        early_packet_count: int = DEFAULT_EARLY_PACKET_COUNT,
        use_wire_frame_len: bool = False,
    ) -> None:
        if idle_timeout_sec <= 0:
            raise ValueError("idle_timeout_sec must be positive.")
        if early_packet_count < 0:
            raise ValueError("early_packet_count must be non-negative.")

        self._idle_timeout_ns = int(idle_timeout_sec * 1_000_000_000)
        self._early_packet_count = early_packet_count
        self._use_wire_frame_len = use_wire_frame_len

        self._active: dict[FlowKey, _ActiveFlow] = {}
        self._next_flow_id = 1
        self._watermark_ts_ns = 0

    @property
    def active_flow_count(self) -> int:
        """Return number of currently open flows tracked in memory."""
        return len(self._active)

    def _open_flow(self, key: FlowKey, seg: TcpSegment) -> None:
        """Allocate and register a new `_ActiveFlow` at the newest end of `_active`."""
        flow = _ActiveFlow(
            self._next_flow_id,
            seg,
            early_packet_count=self._early_packet_count,
            use_wire_frame_len=self._use_wire_frame_len,
        )
        self._next_flow_id += 1
        self._active[key] = flow

    def _sweep_expired(self, current_ts_ns: int) -> list[CompletedFlow]:
        """Evict least-recently-updated flows from the front of `_active` that exceed `_idle_timeout_ns`."""
        if current_ts_ns > self._watermark_ts_ns:
            self._watermark_ts_ns = current_ts_ns

        evicted: list[CompletedFlow] = []
        while self._active:
            oldest_key, oldest_flow = next(iter(self._active.items()))
            if self._watermark_ts_ns - oldest_flow.last_timestamp_ns <= self._idle_timeout_ns:
                break
            self._active.pop(oldest_key)
            evicted.append(oldest_flow.freeze())
        return evicted

    def process(self, item: TcpSegment) -> Iterable[CompletedFlow]:
        """Update or open the 5-tuple flow for `item`, yielding any idle-expired or teardown-split flows."""
        key = _make_flow_key((item.src_ip, item.src_port), (item.dst_ip, item.dst_port))
        emitted: list[CompletedFlow] = []

        existing = self._active.get(key)
        if existing is not None:
            if item.timestamp_ns - existing.last_timestamp_ns > self._idle_timeout_ns:
                self._active.pop(key)
                emitted.append(existing.freeze())
                self._open_flow(key, item)
            elif existing.should_split_on_new_syn(item):
                self._active.pop(key)
                emitted.append(existing.freeze())
                self._open_flow(key, item)
            else:
                self._active.pop(key)
                existing.update(item)
                self._active[key] = existing
        else:
            self._open_flow(key, item)

        emitted.extend(self._sweep_expired(item.timestamp_ns))
        return emitted

    def flush(self) -> Iterable[CompletedFlow]:
        """Emit all remaining active flows ordered by flow ID when the capture stream ends."""
        if not self._active:
            return ()

        remaining = sorted(self._active.values(), key=lambda f: f.flow_id)
        self._active.clear()
        return [flow.freeze() for flow in remaining]
