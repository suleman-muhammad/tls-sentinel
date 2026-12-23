from __future__ import annotations

import struct
from pathlib import Path

import pytest

from tests.helpers import (
    ListSink,
    MemorySource,
    build_ethernet_header,
    build_ipv4_header,
    build_ipv4_tcp_frame,
    build_ipv6_header,
    build_pcap_bytes,
    build_tcp_header,
)
from tls_sentinel.exceptions import PacketDecodeError
from tls_sentinel.protocols import (
    LINKTYPE_ETHERNET,
    LINKTYPE_LINUX_SLL,
    LINKTYPE_LINUX_SLL2,
    LINKTYPE_NULL,
    LINKTYPE_RAW,
    TCP_ACK,
    TCP_FIN,
    TCP_PSH,
    TCP_RST,
    TCP_SYN,
    TCP_URG,
    TcpSegment,
    decode_tcp_segment,
)
from tls_sentinel.sources import PcapSource, RawPacket
from tls_sentinel.stages import TcpDecodeStage


def _wrap_raw(
    frame: bytes,
    *,
    link_type: int = LINKTYPE_ETHERNET,
    timestamp_ns: int = 1_000_000,
    orig_len: int | None = None,
) -> RawPacket:
    """Wrap raw frame bytes inside a `RawPacket` test fixture."""
    wire_len = len(frame) if orig_len is None else orig_len
    return RawPacket(
        timestamp_ns=timestamp_ns,
        link_type=link_type,
        orig_len=wire_len,
        data=frame,
    )


def test_decode_standard_ipv4_tcp_segment() -> None:
    """Verify standard Ethernet + IPv4 + TCP decoding and convenience flag properties."""
    frame = build_ipv4_tcp_frame(
        src_ip="192.168.10.5",
        dst_ip="8.8.4.4",
        src_port=54321,
        dst_port=443,
        seq_num=400,
        ack_num=900,
        flags=TCP_SYN | TCP_ACK,
        payload=b"hello",
    )
    seg = decode_tcp_segment(_wrap_raw(frame, timestamp_ns=999))

    assert seg is not None
    assert seg.timestamp_ns == 999
    assert seg.ip_version == 4
    assert seg.src_ip_str == "192.168.10.5"
    assert seg.dst_ip_str == "8.8.4.4"
    assert seg.src_port == 54321
    assert seg.dst_port == 443
    assert seg.seq_num == 400
    assert seg.ack_num == 900
    assert seg.is_syn and seg.is_ack
    assert not seg.is_fin and not seg.is_rst and not seg.is_psh and not seg.is_urg
    assert seg.payload == b"hello"
    assert seg.wire_payload_len == 5


def test_ethernet_trailer_padding_is_stripped_from_tcp_payload() -> None:
    """Verify 60-byte Ethernet zero-padding on a pure TCP ACK never leaks into `payload`."""
    frame = build_ipv4_tcp_frame(
        flags=TCP_ACK,
        payload=b"",
        eth_trailer_pad=b"\x00" * 6,
    )
    assert len(frame) == 60

    seg = decode_tcp_segment(_wrap_raw(frame))
    assert seg is not None
    assert seg.payload == b""
    assert seg.wire_payload_len == 0
    assert seg.wire_frame_len == 60


def test_ipv4_tso_zero_total_length_fallback() -> None:
    """Verify NIC TSO captures with `total_length == 0` preserve the full captured TCP payload."""
    tcp_hdr = build_tcp_header(flags=TCP_PSH | TCP_ACK, options=b"\x01\x01\x08\x0a\x00\x00\x00\x01\x00\x00\x00\x02")
    payload = b"tls-record-bytes"
    ip_hdr = build_ipv4_header(payload_len=0, total_len_override=0, options=b"\x01\x01\x01\x00")
    eth_hdr = build_ethernet_header(ethertype=0x0800)
    frame = eth_hdr + ip_hdr + tcp_hdr + payload

    seg = decode_tcp_segment(_wrap_raw(frame))
    assert seg is not None
    assert seg.payload == payload
    assert seg.wire_payload_len == len(payload)


def test_single_and_qinq_vlan_tagged_frames() -> None:
    """Verify single 802.1Q and double QinQ VLAN tags unwrap cleanly to the inner IPv4 TCP header."""
    frame = build_ipv4_tcp_frame(
        payload=b"vlan-data",
        vlan_tags=[(0x88A8, 100), (0x8100, 200)],
    )
    seg = decode_tcp_segment(_wrap_raw(frame))

    assert seg is not None
    assert seg.payload == b"vlan-data"
    assert seg.dst_port == 443


def test_alternative_link_types_raw_sll_sll2_and_loopback() -> None:
    """Verify `LINKTYPE_RAW`, `LINUX_SLL`, `LINUX_SLL2`, and `LINKTYPE_NULL` framing offsets."""
    tcp_hdr = build_tcp_header(src_port=1234, dst_port=8443, flags=TCP_PSH)
    ip_pkt = build_ipv4_header(payload_len=len(tcp_hdr) + 3) + tcp_hdr + b"abc"

    raw_seg = decode_tcp_segment(_wrap_raw(ip_pkt, link_type=LINKTYPE_RAW))
    assert raw_seg is not None and raw_seg.payload == b"abc"

    sll_hdr = b"\x00" * 14 + struct.pack("!H", 0x0800)
    sll_seg = decode_tcp_segment(_wrap_raw(sll_hdr + ip_pkt, link_type=LINKTYPE_LINUX_SLL))
    assert sll_seg is not None and sll_seg.dst_port == 8443

    sll2_hdr = struct.pack("!H", 0x0800) + b"\x00" * 18
    sll2_seg = decode_tcp_segment(_wrap_raw(sll2_hdr + ip_pkt, link_type=LINKTYPE_LINUX_SLL2))
    assert sll2_seg is not None and sll2_seg.src_port == 1234

    null_hdr = struct.pack("<I", 2)
    null_seg = decode_tcp_segment(_wrap_raw(null_hdr + ip_pkt, link_type=LINKTYPE_NULL))
    assert null_seg is not None and null_seg.payload == b"abc"


def test_ipv6_with_extension_headers() -> None:
    """Verify IPv6 Hop-by-Hop and Routing extension headers advance cleanly to the TCP header."""
    tcp_hdr = build_tcp_header(src_port=44444, dst_port=443, flags=TCP_FIN | TCP_URG)
    payload = b"v6-payload"
    hop_by_hop = struct.pack("!BB", 43, 0) + (b"\x00" * 6)
    routing_ext = struct.pack("!BB", 6, 1) + (b"\x00" * 14)
    ext_chain = hop_by_hop + routing_ext

    ip6_hdr = build_ipv6_header(
        src_ip="2001:db8::a",
        dst_ip="2001:db8::b",
        payload_len=len(ext_chain) + len(tcp_hdr) + len(payload),
        next_header=0,
    )
    frame = build_ethernet_header(ethertype=0x86DD) + ip6_hdr + ext_chain + tcp_hdr + payload

    seg = decode_tcp_segment(_wrap_raw(frame))
    assert seg is not None
    assert seg.ip_version == 6
    assert seg.src_ip_str == "2001:db8::a"
    assert seg.dst_ip_str == "2001:db8::b"
    assert seg.is_fin and seg.is_urg
    assert seg.payload == b"v6-payload"
    assert seg.wire_payload_len == len(payload)


def test_non_tcp_and_non_initial_fragments_return_none() -> None:
    """Verify ARP, UDP, and non-initial IPv4/IPv6 fragments return None without raising errors."""
    arp_frame = build_ethernet_header(ethertype=0x0806) + (b"\x00" * 28)
    assert decode_tcp_segment(_wrap_raw(arp_frame)) is None

    udp_pkt = build_ethernet_header(ethertype=0x0800) + build_ipv4_header(protocol=17, payload_len=8) + (b"\x00" * 8)
    assert decode_tcp_segment(_wrap_raw(udp_pkt)) is None

    frag_ipv4 = (
        build_ethernet_header(ethertype=0x0800)
        + build_ipv4_header(protocol=6, payload_len=20, flags_frag=0x0001)
        + (b"\xaa" * 20)
    )
    assert decode_tcp_segment(_wrap_raw(frag_ipv4)) is None

    frag_ext_v6 = struct.pack("!BBHI", 6, 0, 0x0008, 12345)
    ip6_frag = (
        build_ethernet_header(ethertype=0x86DD)
        + build_ipv6_header(payload_len=8 + 20, next_header=44)
        + frag_ext_v6
        + (b"\xbb" * 20)
    )
    assert decode_tcp_segment(_wrap_raw(ip6_frag)) is None


def test_snaplen_truncated_payload_preserves_true_wire_payload_len() -> None:
    """Verify snaplen-cut packets expose captured slice in `payload` and full size in `wire_payload_len`."""
    full_frame = build_ipv4_tcp_frame(payload=b"A" * 500)
    captured_slice = full_frame[:74]

    seg = decode_tcp_segment(_wrap_raw(captured_slice, orig_len=len(full_frame)))
    assert seg is not None
    assert len(seg.payload) == 20
    assert seg.wire_payload_len == 500
    assert seg.wire_frame_len == len(full_frame)


def test_hostile_malformed_headers_raise_packet_decode_error() -> None:
    """Verify undersized IHL, total_len < IHL, bad TCP data_offset, and excessive VLAN/ext chains fail safely."""
    with pytest.raises(PacketDecodeError, match="Ethernet header requires 14 bytes"):
        decode_tcp_segment(_wrap_raw(b"\x00" * 10))

    bad_ihl = (
        build_ethernet_header()
        + build_ipv4_header(ihl_words_override=3, payload_len=20)
        + build_tcp_header()
    )
    with pytest.raises(PacketDecodeError, match="Invalid IPv4 IHL"):
        decode_tcp_segment(_wrap_raw(bad_ihl))

    bad_total_len = (
        build_ethernet_header()
        + build_ipv4_header(total_len_override=12, payload_len=20)
        + build_tcp_header()
    )
    with pytest.raises(PacketDecodeError, match="smaller than IHL"):
        decode_tcp_segment(_wrap_raw(bad_total_len))

    bad_tcp_off = (
        build_ethernet_header()
        + build_ipv4_header(payload_len=20)
        + build_tcp_header(data_off_words_override=3)
    )
    with pytest.raises(PacketDecodeError, match="Invalid TCP header length"):
        decode_tcp_segment(_wrap_raw(bad_tcp_off))

    overread_tcp_off = (
        build_ethernet_header()
        + build_ipv4_header(payload_len=20)
        + build_tcp_header(data_off_words_override=12)
        + (b"\x00" * 40)
    )
    with pytest.raises(PacketDecodeError, match="Invalid TCP header length"):
        decode_tcp_segment(_wrap_raw(overread_tcp_off))

    vlan_bomb = build_ipv4_tcp_frame(vlan_tags=[(0x8100, i) for i in range(6)])
    with pytest.raises(PacketDecodeError, match="VLAN tag depth exceeds limit"):
        decode_tcp_segment(_wrap_raw(vlan_bomb))

    ext_bomb = b"".join(struct.pack("!BB", 60, 0) + (b"\x00" * 6) for _ in range(10))
    v6_bomb = (
        build_ethernet_header(ethertype=0x86DD)
        + build_ipv6_header(payload_len=len(ext_bomb) + 20, next_header=60)
        + ext_bomb
        + build_tcp_header()
    )
    with pytest.raises(PacketDecodeError, match="extension header chain exceeds limit"):
        decode_tcp_segment(_wrap_raw(v6_bomb))


def test_pcap_to_tcp_decode_stage_end_to_end_isolation(tmp_path: Path) -> None:
    """Verify `PcapSource | TcpDecodeStage | ListSink` isolates malformed and non-TCP packets without aborting."""
    valid_1 = build_ipv4_tcp_frame(src_port=50001, payload=b"pkt-1")
    arp_pkt = build_ethernet_header(ethertype=0x0806) + (b"\x00" * 28)
    corrupt_pkt = build_ethernet_header(ethertype=0x0800) + b"\x45\x00"
    valid_2 = build_ipv4_tcp_frame(src_port=50002, flags=TCP_RST, payload=b"pkt-2")

    pcap_bytes = build_pcap_bytes(
        [
            (10, 0, valid_1, None),
            (11, 0, arp_pkt, None),
            (12, 0, corrupt_pkt, None),
            (13, 0, valid_2, None),
        ]
    )
    pcap_path = tmp_path / "mixed.pcap"
    pcap_path.write_bytes(pcap_bytes)

    stage = TcpDecodeStage(strict=False)
    sink: ListSink[TcpSegment] = ListSink()
    report = (PcapSource(pcap_path) | stage | sink).run()

    assert report.items_emitted_by_source == 4
    assert report.items_consumed_by_sink == 2
    assert stage.non_tcp_packets == 1
    assert stage.malformed_packets == 1
    assert [s.payload for s in sink.items] == [b"pkt-1", b"pkt-2"]
    assert sink.items[1].is_rst

    strict_stage = TcpDecodeStage(strict=True)
    with pytest.raises(PacketDecodeError):
        (MemorySource([_wrap_raw(corrupt_pkt)]) | strict_stage | ListSink()).run()
