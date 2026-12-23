from __future__ import annotations

import socket
import struct
from dataclasses import dataclass

from tls_sentinel.exceptions import PacketDecodeError
from tls_sentinel.sources.pcap import RawPacket

LINKTYPE_NULL = 0
LINKTYPE_ETHERNET = 1
LINKTYPE_RAW = 101
LINKTYPE_LINUX_SLL = 113
LINKTYPE_LINUX_SLL2 = 276

ETHERTYPE_IPV4 = 0x0800
ETHERTYPE_IPV6 = 0x86DD
VLAN_ETHERTYPES = (0x8100, 0x88A8, 0x9100)

IPPROTO_TCP = 6
IPV6_EXT_HEADERS = (0, 43, 60)
IPV6_EXT_FRAGMENT = 44

MAX_VLAN_TAGS = 4
MAX_IPV6_EXT_HEADERS = 8

TCP_FIN = 0x01
TCP_SYN = 0x02
TCP_RST = 0x04
TCP_PSH = 0x08
TCP_ACK = 0x10
TCP_URG = 0x20
TCP_ECE = 0x40
TCP_CWR = 0x80


@dataclass(slots=True, frozen=True)
class TcpSegment:
    """Decoded IPv4 or IPv6 TCP segment extracted from a raw link-layer packet."""

    timestamp_ns: int
    src_ip: bytes
    dst_ip: bytes
    ip_version: int
    src_port: int
    dst_port: int
    seq_num: int
    ack_num: int
    flags: int
    window: int
    payload: bytes
    wire_payload_len: int
    wire_frame_len: int

    @property
    def src_ip_str(self) -> str:
        """Format `src_ip` bytes into standard dotted-quad IPv4 or compressed IPv6 text."""
        family = socket.AF_INET if self.ip_version == 4 else socket.AF_INET6
        return socket.inet_ntop(family, self.src_ip)

    @property
    def dst_ip_str(self) -> str:
        """Format `dst_ip` bytes into standard dotted-quad IPv4 or compressed IPv6 text."""
        family = socket.AF_INET if self.ip_version == 4 else socket.AF_INET6
        return socket.inet_ntop(family, self.dst_ip)

    @property
    def is_fin(self) -> bool:
        """Return True if the TCP FIN flag is set."""
        return (self.flags & TCP_FIN) != 0

    @property
    def is_syn(self) -> bool:
        """Return True if the TCP SYN flag is set."""
        return (self.flags & TCP_SYN) != 0

    @property
    def is_rst(self) -> bool:
        """Return True if the TCP RST flag is set."""
        return (self.flags & TCP_RST) != 0

    @property
    def is_psh(self) -> bool:
        """Return True if the TCP PSH flag is set."""
        return (self.flags & TCP_PSH) != 0

    @property
    def is_ack(self) -> bool:
        """Return True if the TCP ACK flag is set."""
        return (self.flags & TCP_ACK) != 0

    @property
    def is_urg(self) -> bool:
        """Return True if the TCP URG flag is set."""
        return (self.flags & TCP_URG) != 0


def _ethertype_to_ip_version(ethertype: int) -> int | None:
    """Map an EtherType integer to IP version 4 or 6, or None for non-IP frames."""
    if ethertype == ETHERTYPE_IPV4:
        return 4
    if ethertype == ETHERTYPE_IPV6:
        return 6
    return None


def _handle_ethernet(data: bytes) -> tuple[int, int] | None:
    """Locate the L3 offset and IP version inside an Ethernet or VLAN-tagged frame."""
    if len(data) < 14:
        raise PacketDecodeError(f"Ethernet header requires 14 bytes, got {len(data)}.")

    ethertype = struct.unpack_from("!H", data, 12)[0]
    pos = 14
    tags = 0

    while ethertype in VLAN_ETHERTYPES:
        tags += 1
        if tags > MAX_VLAN_TAGS:
            raise PacketDecodeError(f"VLAN tag depth exceeds limit of {MAX_VLAN_TAGS}.")
        if pos + 4 > len(data):
            raise PacketDecodeError("Truncated 802.1Q VLAN tag inside Ethernet frame.")
        ethertype = struct.unpack_from("!H", data, pos + 2)[0]
        pos += 4

    ver = _ethertype_to_ip_version(ethertype)
    if ver is None:
        return None
    return (pos, ver)


def _handle_raw_ip(data: bytes) -> tuple[int, int]:
    """Inspect the top nibble of a `LINKTYPE_RAW` frame to identify IPv4 or IPv6."""
    if len(data) < 1:
        raise PacketDecodeError("Empty raw IP frame.")

    ver = data[0] >> 4
    if ver == 4 or ver == 6:
        return (0, ver)
    raise PacketDecodeError(f"Unsupported IP version {ver} in raw IP frame.")


def _handle_linux_sll(data: bytes) -> tuple[int, int] | None:
    """Locate the L3 offset and IP version inside a 16-byte Linux cooked v1 frame."""
    if len(data) < 16:
        raise PacketDecodeError(f"Linux SLL header requires 16 bytes, got {len(data)}.")

    ethertype = struct.unpack_from("!H", data, 14)[0]
    ver = _ethertype_to_ip_version(ethertype)
    if ver is None:
        return None
    return (16, ver)


def _handle_linux_sll2(data: bytes) -> tuple[int, int] | None:
    """Locate the L3 offset and IP version inside a 20-byte Linux cooked v2 frame."""
    if len(data) < 20:
        raise PacketDecodeError(f"Linux SLL2 header requires 20 bytes, got {len(data)}.")

    ethertype = struct.unpack_from("!H", data, 0)[0]
    ver = _ethertype_to_ip_version(ethertype)
    if ver is None:
        return None
    return (20, ver)


def _handle_bsd_loopback(data: bytes) -> tuple[int, int] | None:
    """Locate the L3 offset and IP version inside a 4-byte BSD loopback frame."""
    if len(data) < 5:
        raise PacketDecodeError(f"BSD loopback frame too short: {len(data)} bytes.")

    ver = data[4] >> 4
    if ver == 4 or ver == 6:
        return (4, ver)
    return None


def _parse_link_layer(data: bytes, link_type: int) -> tuple[int, int] | None:
    """Dispatch link-layer framing by `link_type` and return `(l3_offset, ip_version)`."""
    if link_type == LINKTYPE_ETHERNET:
        return _handle_ethernet(data)
    if link_type == LINKTYPE_RAW:
        return _handle_raw_ip(data)
    if link_type == LINKTYPE_LINUX_SLL:
        return _handle_linux_sll(data)
    if link_type == LINKTYPE_LINUX_SLL2:
        return _handle_linux_sll2(data)
    if link_type == LINKTYPE_NULL:
        return _handle_bsd_loopback(data)
    return None


def _handle_ipv4(
    data: bytes,
    l3_offset: int,
    orig_len: int,
) -> tuple[bytes, bytes, int, int, int] | None:
    """Parse an IPv4 header and return `(src_ip, dst_ip, l4_offset, ip_end, wire_ip_len)` for TCP."""
    if l3_offset + 20 > len(data):
        raise PacketDecodeError("Truncated IPv4 fixed header.")

    ver_ihl, _tos, total_len, _ident, flags_frag, _ttl, proto, _csum, src_ip, dst_ip = (
        struct.unpack_from("!BBHHHBBH4s4s", data, l3_offset)
    )

    ver = ver_ihl >> 4
    if ver != 4:
        raise PacketDecodeError(f"Invalid IPv4 version nibble: {ver}.")

    ihl = (ver_ihl & 0x0F) * 4
    if ihl < 20 or l3_offset + ihl > len(data):
        raise PacketDecodeError(f"Invalid IPv4 IHL byte length: {ihl}.")

    if total_len == 0:
        wire_ip_len = max(orig_len - l3_offset, len(data) - l3_offset)
        ip_end = len(data)
    else:
        if total_len < ihl:
            raise PacketDecodeError(f"IPv4 total_length {total_len} is smaller than IHL {ihl}.")
        wire_ip_len = total_len
        ip_end = min(len(data), l3_offset + total_len)

    frag_offset = (flags_frag & 0x1FFF) * 8
    if frag_offset > 0:
        return None

    if proto != IPPROTO_TCP:
        return None

    return (src_ip, dst_ip, l3_offset + ihl, ip_end, wire_ip_len)


def _handle_ipv6(
    data: bytes,
    l3_offset: int,
    orig_len: int,
) -> tuple[bytes, bytes, int, int, int] | None:
    """Parse an IPv6 header plus extension headers and return L4 bounds for TCP."""
    if l3_offset + 40 > len(data):
        raise PacketDecodeError("Truncated IPv6 fixed header.")

    ver_tc_fl, payload_len, next_hdr, _hop_limit, src_ip, dst_ip = struct.unpack_from(
        "!IHBB16s16s", data, l3_offset
    )

    ver = ver_tc_fl >> 28
    if ver != 6:
        raise PacketDecodeError(f"Invalid IPv6 version nibble: {ver}.")

    if payload_len == 0:
        wire_ip_len = max(orig_len - l3_offset, len(data) - l3_offset)
        ip_end = len(data)
    else:
        wire_ip_len = 40 + payload_len
        ip_end = min(len(data), l3_offset + 40 + payload_len)

    pos = l3_offset + 40
    steps = 0

    while next_hdr in IPV6_EXT_HEADERS or next_hdr == IPV6_EXT_FRAGMENT:
        steps += 1
        if steps > MAX_IPV6_EXT_HEADERS:
            raise PacketDecodeError(
                f"IPv6 extension header chain exceeds limit of {MAX_IPV6_EXT_HEADERS}."
            )

        if next_hdr == IPV6_EXT_FRAGMENT:
            if pos + 8 > ip_end:
                raise PacketDecodeError("Truncated IPv6 fragment extension header.")
            next_hdr = data[pos]
            frag_off_m = struct.unpack_from("!H", data, pos + 2)[0]
            if (frag_off_m & 0xFFF8) != 0:
                return None
            pos += 8
        else:
            if pos + 2 > ip_end:
                raise PacketDecodeError("Truncated IPv6 extension header.")
            hdr_next = data[pos]
            ext_len = (data[pos + 1] + 1) * 8
            if pos + ext_len > ip_end:
                raise PacketDecodeError("IPv6 extension header length exceeds packet boundary.")
            next_hdr = hdr_next
            pos += ext_len

    if next_hdr != IPPROTO_TCP:
        return None

    return (src_ip, dst_ip, pos, ip_end, wire_ip_len)


def decode_tcp_segment(pkt: RawPacket) -> TcpSegment | None:
    """Decode a `RawPacket` into a `TcpSegment`, or return None for non-TCP / fragmented frames."""
    data = pkt.data
    l2_res = _parse_link_layer(data, pkt.link_type)
    if l2_res is None:
        return None

    l3_offset, ip_ver = l2_res
    if ip_ver == 4:
        l3_res = _handle_ipv4(data, l3_offset, pkt.orig_len)
    else:
        l3_res = _handle_ipv6(data, l3_offset, pkt.orig_len)

    if l3_res is None:
        return None

    src_ip, dst_ip, l4_offset, ip_end, wire_ip_len = l3_res
    if l4_offset + 20 > ip_end:
        raise PacketDecodeError("Truncated TCP fixed header.")

    src_port, dst_port, seq_num, ack_num, data_off, flags, window, _csum, _urg = (
        struct.unpack_from("!HHIIBBHHH", data, l4_offset)
    )

    tcp_hdr_len = (data_off >> 4) * 4
    if tcp_hdr_len < 20 or l4_offset + tcp_hdr_len > ip_end:
        raise PacketDecodeError(f"Invalid TCP header length: {tcp_hdr_len}.")

    ip_hdr_total = l4_offset - l3_offset
    wire_tcp_total = wire_ip_len - ip_hdr_total
    if wire_tcp_total < tcp_hdr_len:
        raise PacketDecodeError("IP total length is smaller than TCP header length.")

    payload = data[l4_offset + tcp_hdr_len : ip_end]
    wire_payload_len = wire_tcp_total - tcp_hdr_len

    return TcpSegment(
        timestamp_ns=pkt.timestamp_ns,
        src_ip=src_ip,
        dst_ip=dst_ip,
        ip_version=ip_ver,
        src_port=src_port,
        dst_port=dst_port,
        seq_num=seq_num,
        ack_num=ack_num,
        flags=flags,
        window=window,
        payload=payload,
        wire_payload_len=wire_payload_len,
        wire_frame_len=pkt.orig_len,
    )
