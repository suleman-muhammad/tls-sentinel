from __future__ import annotations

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
