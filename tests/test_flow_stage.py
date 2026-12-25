from __future__ import annotations

import statistics
from pathlib import Path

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
    build_u16_list_ext,
)
from tls_sentinel.protocols import (
    HELLO_RETRY_REQUEST_RANDOM,
    TCP_ACK,
    TCP_FIN,
    TCP_PSH,
    TCP_SYN,
    decode_tcp_segment,
)
from tls_sentinel.sources import PcapSource, RawPacket
from tls_sentinel.stages import (
    MAX_STAGED_SEGMENTS,
    CompletedFlow,
    FlowAssemblyStage,
    HandshakeReassembler,
    TcpDecodeStage,
    WelfordAccumulator,
)


def _make_seg(
    *,
    ts_sec: float,
    src_ip: str = "10.0.0.5",
    dst_ip: str = "93.184.216.34",
    src_port: int = 51000,
    dst_port: int = 443,
    seq_num: int = 1000,
    ack_num: int = 0,
    flags: int = TCP_ACK,
    payload: bytes = b"",
):
    """Build a decoded `TcpSegment` directly for fast flow-stage unit tests."""
    frame = build_ipv4_tcp_frame(
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        seq_num=seq_num,
        ack_num=ack_num,
        flags=flags,
        payload=payload,
    )
    raw = RawPacket(
        timestamp_ns=int(ts_sec * 1_000_000_000),
        link_type=1,
        orig_len=len(frame),
        data=frame,
    )
    seg = decode_tcp_segment(raw)
    assert seg is not None
    return seg


def test_welford_online_mean_and_population_std() -> None:
    """Verify WelfordAccumulator matches exact population statistics and handles 0/1 items safely."""
    empty = WelfordAccumulator().snapshot()
    assert empty.count == 0 and empty.mean == 0.0 and empty.std == 0.0

    single = WelfordAccumulator()
    single.update(42.0)
    snap_1 = single.snapshot()
    assert snap_1.count == 1 and snap_1.min_val == 42.0 and snap_1.max_val == 42.0 and snap_1.std == 0.0

    values = [12.0, 55.0, 140.0, 8.0, 517.0, 1460.0]
    acc = WelfordAccumulator()
    for v in values:
        acc.update(v)
    snap = acc.snapshot()

    assert snap.count == len(values)
    assert snap.min_val == min(values)
    assert snap.max_val == max(values)
    assert snap.mean == pytest.approx(statistics.fmean(values))
    assert snap.std == pytest.approx(statistics.pstdev(values))


def test_full_tls13_connection_through_pcap_tcp_and_flow_stages(tmp_path: Path) -> None:
    """Verify end-to-end `PcapSource | TcpDecodeStage | FlowAssemblyStage | ListSink` flow telemetry."""
    ch_bytes = build_client_hello_record(
        ciphers=[0x1301, 0x1302],
        extensions_blob=(
            build_sni_ext("sentinel.example.org")
            + build_u16_list_ext(0x000A, [0x001D])
            + build_alpn_ext([b"h2"])
            + build_client_supported_versions_ext([0x0304])
        ),
    )
    sh_bytes = build_server_hello_record(
        cipher_suite=0x1301,
        extensions_blob=build_server_supported_version_ext(0x0304) + build_alpn_ext([b"h2"]),
    )

    c_ip, s_ip = "192.168.1.20", "1.1.1.1"
    c_port, s_port = 55111, 443

    frames = [
        (100, 0, build_ipv4_tcp_frame(src_ip=c_ip, dst_ip=s_ip, src_port=c_port, dst_port=s_port, seq_num=100, flags=TCP_SYN), None),
        (100, 10_000, build_ipv4_tcp_frame(src_ip=s_ip, dst_ip=c_ip, src_port=s_port, dst_port=c_port, seq_num=500, ack_num=101, flags=TCP_SYN | TCP_ACK), None),
        (100, 20_000, build_ipv4_tcp_frame(src_ip=c_ip, dst_ip=s_ip, src_port=c_port, dst_port=s_port, seq_num=101, ack_num=501, flags=TCP_ACK), None),
        (100, 30_000, build_ipv4_tcp_frame(src_ip=c_ip, dst_ip=s_ip, src_port=c_port, dst_port=s_port, seq_num=101, ack_num=501, flags=TCP_PSH | TCP_ACK, payload=ch_bytes), None),
        (100, 50_000, build_ipv4_tcp_frame(src_ip=s_ip, dst_ip=c_ip, src_port=s_port, dst_port=c_port, seq_num=501, ack_num=101 + len(ch_bytes), flags=TCP_PSH | TCP_ACK, payload=sh_bytes), None),
        (101, 0, build_ipv4_tcp_frame(src_ip=c_ip, dst_ip=s_ip, src_port=c_port, dst_port=s_port, seq_num=101 + len(ch_bytes), ack_num=501 + len(sh_bytes), flags=TCP_PSH | TCP_ACK, payload=b"A" * 250), None),
        (101, 500_000, build_ipv4_tcp_frame(src_ip=s_ip, dst_ip=c_ip, src_port=s_port, dst_port=c_port, seq_num=501 + len(sh_bytes), ack_num=101 + len(ch_bytes) + 250, flags=TCP_PSH | TCP_ACK, payload=b"B" * 800), None),
    ]

    pcap_path = tmp_path / "tls13_flow.pcap"
    pcap_path.write_bytes(build_pcap_bytes(frames))

    sink: ListSink[CompletedFlow] = ListSink()
    (PcapSource(pcap_path) | TcpDecodeStage() | FlowAssemblyStage() | sink).run()

    assert len(sink.items) == 1
    flow = sink.items[0]
    assert flow.client_ip_str == c_ip and flow.client_port == c_port
    assert flow.server_ip_str == s_ip and flow.server_port == s_port
    assert flow.fwd_packets == 4 and flow.bwd_packets == 3
    assert flow.fwd_payload_bytes == len(ch_bytes) + 250
    assert flow.bwd_payload_bytes == len(sh_bytes) + 800
    assert flow.duration_sec == pytest.approx(1.5)
    assert len(flow.early_pkt_lengths) == 10
    assert flow.early_pkt_lengths[:4] == (len(ch_bytes), -len(sh_bytes), 250, -800)
    assert flow.early_pkt_lengths[4:] == (0, 0, 0, 0, 0, 0)
    assert flow.client_hello is not None and flow.client_hello.sni == "sentinel.example.org"
    assert flow.fingerprints.ja4 is not None and flow.fingerprints.ja4.startswith("t13d0204h2_")
    assert flow.fingerprints.ja4s is not None and flow.fingerprints.ja4s.startswith("t1302h2_1301_")


def test_out_of_order_and_overlapping_retransmitted_client_hello_reassembly() -> None:
    """Verify out-of-order TCP segments and overlapping retransmissions stitch into an intact ClientHello."""
    ch = build_client_hello_record(
        extensions_blob=build_sni_ext("fragmented.bank.com") + build_client_supported_versions_ext([0x0304])
    )
    part_1 = ch[:30]
    part_2 = ch[20:65]
    part_3 = ch[65:]

    segs = [
        _make_seg(ts_sec=1.0, seq_num=1000, flags=TCP_SYN),
        _make_seg(ts_sec=1.1, seq_num=1001 + 65, flags=TCP_PSH | TCP_ACK, payload=part_3),
        _make_seg(ts_sec=1.2, seq_num=1001 + 20, flags=TCP_PSH | TCP_ACK, payload=part_2),
        _make_seg(ts_sec=1.3, seq_num=1001, flags=TCP_PSH | TCP_ACK, payload=part_1),
        _make_seg(ts_sec=1.4, seq_num=1001, flags=TCP_PSH | TCP_ACK, payload=part_1),
    ]

    stage = FlowAssemblyStage()
    out: list[CompletedFlow] = []
    for s in segs:
        out.extend(stage.process(s))
    out.extend(stage.flush())

    assert len(out) == 1
    assert out[0].client_hello is not None
    assert out[0].client_hello.sni == "fragmented.bank.com"
    assert out[0].fingerprints.ja4 is not None


def test_32bit_tcp_sequence_number_wraparound_during_handshake() -> None:
    """Verify 32-bit TCP sequence wrap-around (`0xFFFFFFF0 -> 0x00000000`) reassembles without corruption."""
    ch = build_client_hello_record(extensions_blob=build_sni_ext("wraparound.tls.test"))
    syn_seq = 0xFFFFFFF0
    first_payload_seq = (syn_seq + 1) & 0xFFFFFFFF
    second_payload_seq = (first_payload_seq + 25) & 0xFFFFFFFF

    reasm = HandshakeReassembler(is_client=True)
    reasm.observe_syn(syn_seq)
    assert reasm.feed(first_payload_seq, ch[:25]) is None
    parsed = reasm.feed(second_payload_seq, ch[25:])

    assert parsed is not None
    assert parsed.sni == "wraparound.tls.test"
    assert reasm.is_done


def test_fin_teardown_keeps_closing_acks_together_and_splits_on_reused_syn() -> None:
    """Verify 4-way FIN teardown packets stay in one flow while a port-reused SYN opens a second flow."""
    stage = FlowAssemblyStage()
    emitted: list[CompletedFlow] = []

    pkts = [
        _make_seg(ts_sec=10.0, src_ip="10.0.0.1", dst_ip="10.0.0.2", src_port=60000, dst_port=443, seq_num=100, flags=TCP_SYN),
        _make_seg(ts_sec=10.1, src_ip="10.0.0.1", dst_ip="10.0.0.2", src_port=60000, dst_port=443, seq_num=101, flags=TCP_FIN | TCP_ACK),
        _make_seg(ts_sec=10.2, src_ip="10.0.0.2", dst_ip="10.0.0.1", src_port=443, dst_port=60000, seq_num=900, ack_num=102, flags=TCP_FIN | TCP_ACK),
        _make_seg(ts_sec=10.3, src_ip="10.0.0.1", dst_ip="10.0.0.2", src_port=60000, dst_port=443, seq_num=102, ack_num=901, flags=TCP_ACK),
        _make_seg(ts_sec=11.0, src_ip="10.0.0.1", dst_ip="10.0.0.2", src_port=60000, dst_port=443, seq_num=77777, flags=TCP_SYN),
    ]

    for p in pkts:
        emitted.extend(stage.process(p))

    assert len(emitted) == 1
    assert emitted[0].flow_id == 1
    assert emitted[0].total_packets == 4
    assert emitted[0].fin_count == 2

    flushed = list(stage.flush())
    assert len(flushed) == 1
    assert flushed[0].flow_id == 2
    assert flushed[0].total_packets == 1


def test_idle_timeout_sweeps_abandoned_flows_before_eof() -> None:
    """Verify O(1) LRU front-sweeping evicts idle flows when unrelated later packets advance time."""
    stage = FlowAssemblyStage(idle_timeout_sec=120.0)

    assert list(stage.process(_make_seg(ts_sec=0.0, src_port=50001, flags=TCP_SYN))) == []
    assert stage.active_flow_count == 1

    evicted = list(stage.process(_make_seg(ts_sec=125.0, src_port=50002, flags=TCP_SYN)))
    assert len(evicted) == 1
    assert evicted[0].client_port == 50001
    assert stage.active_flow_count == 1


def test_mid_stream_orientation_via_syn_ack_and_well_known_tls_port() -> None:
    """Verify mid-handshake SYN-ACK and mid-stream port-443 server packets orient client/server properly."""
    stage = FlowAssemblyStage()

    syn_ack = _make_seg(
        ts_sec=1.0,
        src_ip="1.1.1.1",
        dst_ip="10.0.0.9",
        src_port=443,
        dst_port=52222,
        flags=TCP_SYN | TCP_ACK,
    )
    mid_stream_srv = _make_seg(
        ts_sec=2.0,
        src_ip="8.8.8.8",
        dst_ip="10.0.0.9",
        src_port=8443,
        dst_port=53333,
        flags=TCP_PSH | TCP_ACK,
        payload=b"\x17\x03\x03\x00\x04abcd",
    )

    stage.process(syn_ack)
    stage.process(mid_stream_srv)
    flows = list(stage.flush())

    assert flows[0].client_port == 52222 and flows[0].server_port == 443
    assert flows[1].client_port == 53333 and flows[1].server_port == 8443
    assert flows[1].bwd_packets == 1 and flows[1].fwd_packets == 0


def test_hello_retry_request_and_non_tls_flood_safety() -> None:
    """Verify HelloRetryRequest preserves ServerHello metadata and out-of-order floods bail out safely."""
    hrr_bytes = build_server_hello_record(
        random_bytes=HELLO_RETRY_REQUEST_RANDOM,
        cipher_suite=0x1302,
        extensions_blob=build_server_supported_version_ext(0x0304),
    )
    stage = FlowAssemblyStage()
    stage.process(_make_seg(ts_sec=1.0, src_port=54000, dst_port=443, seq_num=10, flags=TCP_SYN))
    stage.process(
        _make_seg(
            ts_sec=1.1,
            src_ip="93.184.216.34",
            dst_ip="10.0.0.5",
            src_port=443,
            dst_port=54000,
            seq_num=200,
            flags=TCP_PSH | TCP_ACK,
            payload=hrr_bytes,
        )
    )
    hrr_flow = list(stage.flush())[0]
    assert hrr_flow.server_hello is not None
    assert hrr_flow.server_hello.is_hello_retry_request
    assert hrr_flow.fingerprints.ja4s is not None

    reasm = HandshakeReassembler(is_client=True)
    reasm.observe_syn(0)
    for idx in range(MAX_STAGED_SEGMENTS + 5):
        reasm.feed(100 + idx * 10, b"xx")
    assert reasm.is_done


def test_tcp_fast_open_syn_carrying_client_hello_payload() -> None:
    """Verify RFC 7413 TCP Fast Open packets carrying `SYN` + `ClientHello` preserve byte 0 (`0x16`)."""
    ch = build_client_hello_record(extensions_blob=build_sni_ext("tfo.cloudflare.com"))
    tfo_syn = _make_seg(ts_sec=1.0, seq_num=5000, flags=TCP_SYN, payload=ch)

    stage = FlowAssemblyStage()
    stage.process(tfo_syn)
    flows = list(stage.flush())

    assert len(flows) == 1
    assert flows[0].client_hello is not None
    assert flows[0].client_hello.sni == "tfo.cloudflare.com"
    assert flows[0].fingerprints.ja4 is not None
