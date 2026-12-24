from __future__ import annotations

import socket
import struct
from collections.abc import Iterable, Iterator, Sequence
from typing import Generic, TypeVar

from tls_sentinel.engine.pipeline import Sink, Source

T = TypeVar("T")


class MemorySource(Source[T], Generic[T]):
    """In-memory test source yielding a fixed sequence of items."""

    def __init__(self, items: Iterable[T]) -> None:
        self._items = list(items)
        self.closed = False

    def read(self) -> Iterator[T]:
        """Yield stored items in insertion order."""
        yield from self._items

    def close(self) -> None:
        """Record that the source lifecycle was closed."""
        self.closed = True


class ListSink(Sink[T], Generic[T]):
    """In-memory test sink collecting consumed items into a list."""

    def __init__(self) -> None:
        self.items: list[T] = []
        self.opened = False
        self.closed = False

    def open(self) -> None:
        """Mark the sink open for consumption."""
        self.opened = True

    def consume(self, item: T) -> None:
        """Append an item while verifying active open/close lifecycle bounds."""
        if not self.opened or self.closed:
            raise RuntimeError("ListSink.consume() called outside active open/close lifecycle.")
        self.items.append(item)

    def close(self) -> None:
        """Mark the sink closed."""
        self.closed = True


def _pad4_bytes(payload: bytes) -> bytes:
    """Append zero-padding bytes so `payload` aligns to a 4-byte boundary."""
    rem = len(payload) % 4
    if rem == 0:
        return payload
    return payload + (b"\x00" * (4 - rem))


def build_pcap_bytes(
    packets: Sequence[tuple[int, int, bytes, int | None]],
    *,
    endian: str = "<",
    nanosecond: bool = False,
    link_type: int = 1,
    snaplen: int = 65535,
) -> bytes:
    """Build a synthetic classic `.pcap` binary buffer from `(ts_sec, ts_subsec, data, orig_len)` tuples."""
    magic = 0xA1B23C4D if nanosecond else 0xA1B2C3D4
    chunks = [struct.pack(f"{endian}IHHiIII", magic, 2, 4, 0, 0, snaplen, link_type)]
    rec_pack = struct.Struct(f"{endian}IIII").pack
    for ts_sec, ts_subsec, data, orig_len in packets:
        wire_len = len(data) if orig_len is None else orig_len
        chunks.append(rec_pack(ts_sec, ts_subsec, len(data), wire_len))
        chunks.append(data)
    return b"".join(chunks)


def build_pcapng_block(block_type: int, body: bytes, *, endian: str = "<") -> bytes:
    """Wrap a 4-byte-aligned body in a standard PCAPNG block envelope."""
    padded_body = _pad4_bytes(body)
    total_len = 12 + len(padded_body)
    return (
        struct.pack(f"{endian}II", block_type, total_len)
        + padded_body
        + struct.pack(f"{endian}I", total_len)
    )


def build_pcapng_option(opt_code: int, value: bytes, *, endian: str = "<") -> bytes:
    """Encode a single PCAPNG TLV option padded to a 4-byte boundary."""
    return struct.pack(f"{endian}HH", opt_code, len(value)) + _pad4_bytes(value)


def build_pcapng_shb(*, endian: str = "<", options: bytes = b"") -> bytes:
    """Construct a PCAPNG Section Header Block (`0x0A0D0D0A`)."""
    body = struct.pack(f"{endian}IHHq", 0x1A2B3C4D, 1, 0, -1) + options
    return build_pcapng_block(0x0A0D0D0A, body, endian=endian)


def build_pcapng_idb(
    *,
    link_type: int = 1,
    snap_len: int = 65535,
    ts_resol_byte: int | None = None,
    ts_offset_sec: int | None = None,
    endian: str = "<",
) -> bytes:
    """Construct a PCAPNG Interface Description Block (`0x00000001`) with optional timestamp options."""
    opts: list[bytes] = []
    if ts_resol_byte is not None:
        opts.append(build_pcapng_option(9, bytes([ts_resol_byte]), endian=endian))
    if ts_offset_sec is not None:
        opts.append(build_pcapng_option(14, struct.pack(f"{endian}q", ts_offset_sec), endian=endian))
    if opts:
        opts.append(build_pcapng_option(0, b"", endian=endian))
    body = struct.pack(f"{endian}HHI", link_type, 0, snap_len) + b"".join(opts)
    return build_pcapng_block(0x00000001, body, endian=endian)


def build_pcapng_epb(
    *,
    interface_id: int,
    ts_ticks: int,
    data: bytes,
    orig_len: int | None = None,
    options: bytes = b"",
    endian: str = "<",
) -> bytes:
    """Construct a PCAPNG Enhanced Packet Block (`0x00000006`) splitting 64-bit ticks into `(ts_high, ts_low)`."""
    ts_high = (ts_ticks >> 32) & 0xFFFFFFFF
    ts_low = ts_ticks & 0xFFFFFFFF
    wire_len = len(data) if orig_len is None else orig_len
    body = (
        struct.pack(f"{endian}IIIII", interface_id, ts_high, ts_low, len(data), wire_len)
        + _pad4_bytes(data)
        + options
    )
    return build_pcapng_block(0x00000006, body, endian=endian)


def build_pcapng_spb(
    *,
    data: bytes,
    orig_len: int | None = None,
    endian: str = "<",
) -> bytes:
    """Construct a legacy PCAPNG Simple Packet Block (`0x00000003`)."""
    wire_len = len(data) if orig_len is None else orig_len
    body = struct.pack(f"{endian}I", wire_len) + _pad4_bytes(data)
    return build_pcapng_block(0x00000003, body, endian=endian)


def build_ethernet_header(
    *,
    ethertype: int = 0x0800,
    vlan_tags: Sequence[tuple[int, int]] = (),
) -> bytes:
    """Build an Ethernet II header with zero or more `(vlan_ethertype, tci)` 802.1Q tags."""
    dst_mac = b"\x00\x11\x22\x33\x44\x55"
    src_mac = b"\x66\x77\x88\x99\xaa\xbb"
    if not vlan_tags:
        return dst_mac + src_mac + struct.pack("!H", ethertype)

    parts = [dst_mac, src_mac]
    for idx, (tag_type, tci) in enumerate(vlan_tags):
        parts.append(struct.pack("!HH", tag_type, tci))
        if idx == len(vlan_tags) - 1:
            parts.append(struct.pack("!H", ethertype))
    return b"".join(parts)


def build_ipv4_header(
    *,
    src_ip: str = "192.168.1.10",
    dst_ip: str = "93.184.216.34",
    payload_len: int = 20,
    protocol: int = 6,
    options: bytes = b"",
    flags_frag: int = 0,
    total_len_override: int | None = None,
    ihl_words_override: int | None = None,
    ver_override: int = 4,
) -> bytes:
    """Build an IPv4 header supporting custom options, fragmentation offsets, and fault injection."""
    padded_opts = _pad4_bytes(options)
    ihl_words = (20 + len(padded_opts)) // 4 if ihl_words_override is None else ihl_words_override
    ver_ihl = ((ver_override & 0x0F) << 4) | (ihl_words & 0x0F)
    total_len = (20 + len(padded_opts) + payload_len) if total_len_override is None else total_len_override
    src_raw = socket.inet_pton(socket.AF_INET, src_ip)
    dst_raw = socket.inet_pton(socket.AF_INET, dst_ip)
    fixed = struct.pack(
        "!BBHHHBBH4s4s",
        ver_ihl,
        0,
        total_len,
        0x1234,
        flags_frag,
        64,
        protocol,
        0,
        src_raw,
        dst_raw,
    )
    return fixed + padded_opts


def build_ipv6_header(
    *,
    src_ip: str = "2001:db8::1",
    dst_ip: str = "2001:db8::2",
    payload_len: int = 20,
    next_header: int = 6,
    ver_override: int = 6,
) -> bytes:
    """Build a fixed 40-byte IPv6 header."""
    ver_tc_fl = (ver_override & 0x0F) << 28
    src_raw = socket.inet_pton(socket.AF_INET6, src_ip)
    dst_raw = socket.inet_pton(socket.AF_INET6, dst_ip)
    return struct.pack("!IHBB16s16s", ver_tc_fl, payload_len, next_header, 64, src_raw, dst_raw)


def build_tcp_header(
    *,
    src_port: int = 51234,
    dst_port: int = 443,
    seq_num: int = 1000,
    ack_num: int = 0,
    flags: int = 0x02,
    window: int = 65535,
    options: bytes = b"",
    data_off_words_override: int | None = None,
) -> bytes:
    """Build a TCP header with optional padded options and fault-injection overrides."""
    padded_opts = _pad4_bytes(options)
    words = (20 + len(padded_opts)) // 4 if data_off_words_override is None else data_off_words_override
    data_off = (words & 0x0F) << 4
    fixed = struct.pack(
        "!HHIIBBHHH",
        src_port,
        dst_port,
        seq_num,
        ack_num,
        data_off,
        flags,
        window,
        0,
        0,
    )
    return fixed + padded_opts


def build_ipv4_tcp_frame(
    *,
    src_ip: str = "10.0.0.2",
    dst_ip: str = "1.1.1.1",
    src_port: int = 50000,
    dst_port: int = 443,
    seq_num: int = 1,
    ack_num: int = 0,
    flags: int = 0x18,
    payload: bytes = b"",
    eth_trailer_pad: bytes = b"",
    vlan_tags: Sequence[tuple[int, int]] = (),
) -> bytes:
    """Assemble a complete Ethernet + IPv4 + TCP + payload frame with optional Ethernet trailer padding."""
    tcp_hdr = build_tcp_header(
        src_port=src_port,
        dst_port=dst_port,
        seq_num=seq_num,
        ack_num=ack_num,
        flags=flags,
    )
    ip_hdr = build_ipv4_header(
        src_ip=src_ip,
        dst_ip=dst_ip,
        payload_len=len(tcp_hdr) + len(payload),
    )
    eth_hdr = build_ethernet_header(ethertype=0x0800, vlan_tags=vlan_tags)
    return eth_hdr + ip_hdr + tcp_hdr + payload + eth_trailer_pad


def build_tls_ext(ext_type: int, ext_data: bytes) -> bytes:
    """Encode a single 4-byte-header TLS TLV extension."""
    return struct.pack("!HH", ext_type, len(ext_data)) + ext_data


def build_sni_ext(hostname: str) -> bytes:
    """Build a TLS Server Name Indication (`0x0000`) extension for a DNS hostname."""
    raw = hostname.encode("utf-8")
    entry = struct.pack("!BH", 0x00, len(raw)) + raw
    return build_tls_ext(0x0000, struct.pack("!H", len(entry)) + entry)


def build_u16_list_ext(ext_type: int, values: Sequence[int]) -> bytes:
    """Build a TLS extension containing a 2-byte byte-length prefix and 2-byte items."""
    body = struct.pack(f"!{len(values)}H", *values) if values else b""
    return build_tls_ext(ext_type, struct.pack("!H", len(body)) + body)


def build_ec_point_formats_ext(formats: Sequence[int]) -> bytes:
    """Build a TLS `ec_point_formats` (`0x000B`) extension with a 1-byte length prefix."""
    raw = bytes(formats)
    return build_tls_ext(0x000B, bytes([len(raw)]) + raw)


def build_alpn_ext(protocols: Sequence[bytes]) -> bytes:
    """Build a TLS ALPN (`0x0010`) extension from raw protocol byte strings."""
    entries = b"".join(bytes([len(p)]) + p for p in protocols)
    return build_tls_ext(0x0010, struct.pack("!H", len(entries)) + entries)


def build_client_supported_versions_ext(versions: Sequence[int]) -> bytes:
    """Build a ClientHello `supported_versions` (`0x002B`) extension (1-byte list length)."""
    packed = struct.pack(f"!{len(versions)}H", *versions)
    return build_tls_ext(0x002B, bytes([len(packed)]) + packed)


def build_server_supported_version_ext(version: int) -> bytes:
    """Build a ServerHello `supported_versions` (`0x002B`) extension (bare 2-byte value)."""
    return build_tls_ext(0x002B, struct.pack("!H", version))


def wrap_tls_handshake(
    msg_type: int,
    body: bytes,
    *,
    record_chunk_size: int | None = None,
    legacy_ver: int = 0x0301,
) -> bytes:
    """Wrap a handshake body in a 4-byte handshake header and one or more `0x16` TLS records."""
    msg_len = len(body)
    hs_msg = bytes([msg_type, (msg_len >> 16) & 0xFF, (msg_len >> 8) & 0xFF, msg_len & 0xFF]) + body

    step = len(hs_msg) if record_chunk_size is None else record_chunk_size
    if step <= 0:
        raise ValueError("record_chunk_size must be positive.")

    records: list[bytes] = []
    for offset in range(0, len(hs_msg), step):
        chunk = hs_msg[offset : offset + step]
        records.append(struct.pack("!BHH", 0x16, legacy_ver, len(chunk)) + chunk)
    return b"".join(records)


def build_client_hello_record(
    *,
    client_version: int = 0x0303,
    random_bytes: bytes | None = None,
    session_id: bytes = b"",
    ciphers: Sequence[int] = (0x1301, 0x1302, 0x1303),
    comp_methods: Sequence[int] = (0x00,),
    extensions_blob: bytes | None = b"",
    record_chunk_size: int | None = None,
) -> bytes:
    """Construct a complete `ClientHello` wrapped in one or more `0x16` TLS records."""
    rnd = (b"\x11" * 32) if random_bytes is None else random_bytes
    cs_bytes = struct.pack(f"!{len(ciphers)}H", *ciphers)
    comp_bytes = bytes(comp_methods)

    parts = [
        struct.pack("!H", client_version),
        rnd,
        bytes([len(session_id)]) + session_id,
        struct.pack("!H", len(cs_bytes)) + cs_bytes,
        bytes([len(comp_bytes)]) + comp_bytes,
    ]
    if extensions_blob is not None:
        parts.append(struct.pack("!H", len(extensions_blob)) + extensions_blob)

    return wrap_tls_handshake(0x01, b"".join(parts), record_chunk_size=record_chunk_size)


def build_server_hello_record(
    *,
    server_version: int = 0x0303,
    random_bytes: bytes | None = None,
    session_id: bytes = b"",
    cipher_suite: int = 0x1301,
    comp_method: int = 0x00,
    extensions_blob: bytes | None = b"",
) -> bytes:
    """Construct a complete `ServerHello` wrapped in a `0x16` TLS record."""
    rnd = (b"\x22" * 32) if random_bytes is None else random_bytes
    parts = [
        struct.pack("!H", server_version),
        rnd,
        bytes([len(session_id)]) + session_id,
        struct.pack("!HB", cipher_suite, comp_method),
    ]
    if extensions_blob is not None:
        parts.append(struct.pack("!H", len(extensions_blob)) + extensions_blob)

    return wrap_tls_handshake(0x02, b"".join(parts), legacy_ver=0x0303)
