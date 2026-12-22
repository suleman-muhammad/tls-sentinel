from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from tls_sentinel.engine.pipeline import Source
from tls_sentinel.exceptions import CaptureFormatError

PCAP_GLOBAL_HEADER_LEN = 24
PCAP_RECORD_HEADER_LEN = 16
PCAP_LINKTYPE_MASK = 0x0FFFFFFF

MAX_PCAP_PACKET_LEN = 16 * 1024 * 1024
MAX_PCAPNG_BLOCK_LEN = 32 * 1024 * 1024

PCAP_MAGICS: dict[bytes, tuple[str, int]] = {
    b"\xd4\xc3\xb2\xa1": ("<", 1_000),
    b"\xa1\xb2\xc3\xd4": (">", 1_000),
    b"\x4d\x3c\xb2\xa1": ("<", 1),
    b"\xa1\xb2\x3c\x4d": (">", 1),
}

PCAPNG_SHB_MAGIC = b"\x0a\x0d\x0d\x0a"
PCAPNG_BOM_LE = b"\x4d\x3c\x2b\x1a"
PCAPNG_BOM_BE = b"\x1a\x2b\x3c\x4d"

BLOCK_TYPE_IDB = 0x00000001
BLOCK_TYPE_SPB = 0x00000003
BLOCK_TYPE_EPB = 0x00000006

OPT_ENDOFOPT = 0
OPT_IF_TSRESOL = 9
OPT_IF_TSOFFSET = 14


def _pad4(length: int) -> int:
    """Round a byte length up to the next 32-bit (4-byte) boundary."""
    return (length + 3) & ~3


@dataclass(slots=True, frozen=True)
class RawPacket:
    """Immutable link-layer packet record yielded by a capture source."""

    timestamp_ns: int
    link_type: int
    orig_len: int
    data: bytes


@dataclass(slots=True, frozen=True)
class _InterfaceConfig:
    """Per-interface metadata registered from a PCAPNG Interface Description Block."""

    link_type: int
    snap_len: int
    is_binary_ts: bool
    ts_exp: int
    ts_offset_ns: int


def _convert_pcapng_timestamp_ns(ts_raw: int, iface: _InterfaceConfig) -> int:
    """Convert a 64-bit PCAPNG interface tick counter into exact integer nanoseconds."""
    if not iface.is_binary_ts:
        if iface.ts_exp <= 9:
            scaled = ts_raw * (10 ** (9 - iface.ts_exp))
        else:
            scaled = ts_raw // (10 ** (iface.ts_exp - 9))
    else:
        scaled = (ts_raw * 1_000_000_000) >> iface.ts_exp
    return scaled + iface.ts_offset_ns


def _parse_idb_body(body: memoryview, endian: str) -> _InterfaceConfig:
    """Decode an Interface Description Block body and its TLV timestamp options."""
    body_len = len(body)
    if body_len < 8:
        raise CaptureFormatError(f"PCAPNG IDB body too short: {body_len} bytes (expected >= 8).")

    link_type, _reserved, snap_len = struct.unpack_from(f"{endian}HHI", body, 0)
    is_binary_ts = False
    ts_exp = 6
    ts_offset_ns = 0

    pos = 8
    opt_hdr_fmt = f"{endian}HH"
    ts_offset_fmt = f"{endian}q"

    while pos < body_len:
        if pos + 4 > body_len:
            raise CaptureFormatError("Truncated TLV option header inside PCAPNG IDB.")
        opt_code, opt_len = struct.unpack_from(opt_hdr_fmt, body, pos)
        pos += 4

        if opt_code == OPT_ENDOFOPT:
            if opt_len != 0:
                raise CaptureFormatError(f"PCAPNG opt_endofopt must have length 0, got {opt_len}.")
            break

        padded_len = _pad4(opt_len)
        if pos + opt_len > body_len or pos + padded_len > body_len:
            raise CaptureFormatError(
                f"PCAPNG IDB option {opt_code} length {opt_len} exceeds block boundary."
            )

        if opt_code == OPT_IF_TSRESOL:
            if opt_len != 1:
                raise CaptureFormatError(
                    f"PCAPNG if_tsresol option must be 1 byte, got {opt_len}."
                )
            resol_byte = body[pos]
            is_binary_ts = (resol_byte & 0x80) != 0
            ts_exp = resol_byte & 0x7F
        elif opt_code == OPT_IF_TSOFFSET:
            if opt_len != 8:
                raise CaptureFormatError(
                    f"PCAPNG if_tsoffset option must be 8 bytes, got {opt_len}."
                )
            offset_sec = struct.unpack_from(ts_offset_fmt, body, pos)[0]
            ts_offset_ns = offset_sec * 1_000_000_000

        pos += padded_len

    return _InterfaceConfig(
        link_type=link_type & PCAP_LINKTYPE_MASK,
        snap_len=snap_len,
        is_binary_ts=is_binary_ts,
        ts_exp=ts_exp,
        ts_offset_ns=ts_offset_ns,
    )


class PcapSource(Source[RawPacket]):
    """Buffered binary stream source supporting classic `.pcap` and multi-section `.pcapng` files."""

    def __init__(self, path: str | Path, *, allow_truncated_tail: bool = True) -> None:
        self._path = Path(path)
        self._allow_truncated_tail = allow_truncated_tail
        self._handle: BinaryIO | None = None

    @property
    def path(self) -> Path:
        """Return the filesystem path of the capture file."""
        return self._path

    def close(self) -> None:
        """Close the active binary file handle if open."""
        if self._handle is not None:
            try:
                self._handle.close()
            finally:
                self._handle = None

    def read(self) -> Iterator[RawPacket]:
        """Auto-detect `.pcap` vs `.pcapng` magic bytes and lazily yield `RawPacket` records."""
        try:
            handle = open(self._path, "rb")
        except OSError as exc:
            raise CaptureFormatError(f"Unable to open capture file '{self._path}': {exc}") from exc

        self._handle = handle
        try:
            magic = handle.read(4)
            if len(magic) < 4:
                raise CaptureFormatError(
                    f"Capture file '{self._path}' is shorter than 4-byte magic header ({len(magic)} bytes)."
                )

            if magic in PCAP_MAGICS:
                endian, subsec_scale_ns = PCAP_MAGICS[magic]
                yield from self._read_classic_pcap(handle, endian, subsec_scale_ns)
            elif magic == PCAPNG_SHB_MAGIC:
                yield from self._read_pcapng(handle, magic)
            else:
                raise CaptureFormatError(
                    f"Unsupported capture magic bytes 0x{magic.hex()} in '{self._path}'."
                )
        finally:
            self.close()

    def _read_classic_pcap(
        self,
        handle: BinaryIO,
        endian: str,
        subsec_scale_ns: int,
    ) -> Iterator[RawPacket]:
        """Stream packets from a classic libpcap file after magic-byte detection."""
        rest_hdr = handle.read(PCAP_GLOBAL_HEADER_LEN - 4)
        if len(rest_hdr) < PCAP_GLOBAL_HEADER_LEN - 4:
            raise CaptureFormatError(
                f"Truncated PCAP global header: expected 24 bytes, got {4 + len(rest_hdr)}."
            )

        _ver_maj, _ver_min, _thiszone, _sigfigs, _snaplen, network = struct.unpack(
            f"{endian}HHiIII", rest_hdr
        )
        link_type = network & PCAP_LINKTYPE_MASK
        rec_unpack = struct.Struct(f"{endian}IIII").unpack

        while True:
            rec_hdr = handle.read(PCAP_RECORD_HEADER_LEN)
            if not rec_hdr:
                break
            if len(rec_hdr) < PCAP_RECORD_HEADER_LEN:
                if self._allow_truncated_tail:
                    break
                raise CaptureFormatError(
                    f"Truncated PCAP packet record header at EOF ({len(rec_hdr)} of 16 bytes)."
                )

            ts_sec, ts_subsec, incl_len, orig_len = rec_unpack(rec_hdr)
            if incl_len > MAX_PCAP_PACKET_LEN:
                raise CaptureFormatError(
                    f"PCAP packet incl_len {incl_len} exceeds safety limit {MAX_PCAP_PACKET_LEN}."
                )

            payload = handle.read(incl_len)
            if len(payload) < incl_len:
                if self._allow_truncated_tail:
                    break
                raise CaptureFormatError(
                    f"Truncated PCAP packet payload at EOF ({len(payload)} of {incl_len} bytes)."
                )

            timestamp_ns = ts_sec * 1_000_000_000 + ts_subsec * subsec_scale_ns
            yield RawPacket(
                timestamp_ns=timestamp_ns,
                link_type=link_type,
                orig_len=orig_len,
                data=payload,
            )

    def _read_pcapng(self, handle: BinaryIO, initial_block_type: bytes) -> Iterator[RawPacket]:
        """Stream packets across one or more PCAPNG sections."""
        endian: str | None = None
        interfaces: list[_InterfaceConfig] = []
        section_count = 0
        next_type_raw: bytes | None = initial_block_type

        while True:
            if next_type_raw is not None:
                block_type_raw = next_type_raw
                next_type_raw = None
            else:
                block_type_raw = handle.read(4)
                if not block_type_raw:
                    break
                if len(block_type_raw) < 4:
                    if self._allow_truncated_tail:
                        break
                    raise CaptureFormatError(
                        f"Truncated PCAPNG block type header at EOF ({len(block_type_raw)} bytes)."
                    )

            if block_type_raw == PCAPNG_SHB_MAGIC:
                len_and_bom = handle.read(8)
                if len(len_and_bom) < 8:
                    if section_count > 0 and self._allow_truncated_tail:
                        break
                    raise CaptureFormatError("Truncated PCAPNG Section Header Block.")

                bom = len_and_bom[4:8]
                if bom == PCAPNG_BOM_LE:
                    endian = "<"
                elif bom == PCAPNG_BOM_BE:
                    endian = ">"
                else:
                    raise CaptureFormatError(
                        f"Invalid PCAPNG Section Header byte-order magic: 0x{bom.hex()}."
                    )

                total_len = struct.unpack_from(f"{endian}I", len_and_bom, 0)[0]
                if total_len < 28 or (total_len % 4) != 0 or total_len > MAX_PCAPNG_BLOCK_LEN:
                    raise CaptureFormatError(
                        f"Invalid PCAPNG Section Header total length: {total_len}."
                    )

                rem_len = total_len - 12
                rem = handle.read(rem_len)
                if len(rem) < rem_len:
                    if section_count > 0 and self._allow_truncated_tail:
                        break
                    raise CaptureFormatError(
                        f"Truncated PCAPNG Section Header body ({len(rem)} of {rem_len} bytes)."
                    )

                trailing_len = struct.unpack_from(f"{endian}I", rem, rem_len - 4)[0]
                if trailing_len != total_len:
                    raise CaptureFormatError(
                        f"PCAPNG SHB trailing length mismatch ({trailing_len} != {total_len})."
                    )

                interfaces.clear()
                section_count += 1
                continue

            if endian is None:
                raise CaptureFormatError("PCAPNG file must begin with a Section Header Block.")

            block_type = struct.unpack(f"{endian}I", block_type_raw)[0]
            total_len_raw = handle.read(4)
            if len(total_len_raw) < 4:
                if self._allow_truncated_tail:
                    break
                raise CaptureFormatError("Truncated PCAPNG block length field at EOF.")

            total_len = struct.unpack(f"{endian}I", total_len_raw)[0]
            if total_len < 12 or (total_len % 4) != 0 or total_len > MAX_PCAPNG_BLOCK_LEN:
                raise CaptureFormatError(
                    f"Invalid PCAPNG block total length {total_len} for block type 0x{block_type:08x}."
                )

            rest_len = total_len - 8
            body_and_tail = handle.read(rest_len)
            if len(body_and_tail) < rest_len:
                if self._allow_truncated_tail:
                    break
                raise CaptureFormatError(
                    f"Truncated PCAPNG block 0x{block_type:08x} at EOF ({len(body_and_tail)} of {rest_len} bytes)."
                )

            body_len = total_len - 12
            trailing_len = struct.unpack_from(f"{endian}I", body_and_tail, body_len)[0]
            if trailing_len != total_len:
                raise CaptureFormatError(
                    f"PCAPNG block 0x{block_type:08x} trailing length mismatch ({trailing_len} != {total_len})."
                )

            body_view = memoryview(body_and_tail)[:body_len]

            if block_type == BLOCK_TYPE_IDB:
                interfaces.append(_parse_idb_body(body_view, endian))
            elif block_type == BLOCK_TYPE_EPB:
                yield self._decode_epb(body_view, endian, interfaces)
            elif block_type == BLOCK_TYPE_SPB:
                yield self._decode_spb(body_view, endian, interfaces)

    @staticmethod
    def _decode_epb(
        body: memoryview,
        endian: str,
        interfaces: list[_InterfaceConfig],
    ) -> RawPacket:
        """Unpack an Enhanced Packet Block body into a `RawPacket`."""
        body_len = len(body)
        if body_len < 20:
            raise CaptureFormatError(f"PCAPNG EPB body too short: {body_len} bytes (expected >= 20).")

        interface_id, ts_high, ts_low, cap_len, orig_len = struct.unpack_from(
            f"{endian}IIIII", body, 0
        )
        if interface_id >= len(interfaces):
            raise CaptureFormatError(
                f"PCAPNG EPB references undefined interface_id {interface_id} ({len(interfaces)} registered)."
            )
        if cap_len > MAX_PCAP_PACKET_LEN:
            raise CaptureFormatError(
                f"PCAPNG EPB cap_len {cap_len} exceeds safety limit {MAX_PCAP_PACKET_LEN}."
            )
        if 20 + _pad4(cap_len) > body_len:
            raise CaptureFormatError(
                f"PCAPNG EPB cap_len {cap_len} exceeds block body length {body_len}."
            )

        iface = interfaces[interface_id]
        ts_raw = (ts_high << 32) | ts_low
        timestamp_ns = _convert_pcapng_timestamp_ns(ts_raw, iface)
        packet_bytes = bytes(body[20 : 20 + cap_len])

        return RawPacket(
            timestamp_ns=timestamp_ns,
            link_type=iface.link_type,
            orig_len=orig_len,
            data=packet_bytes,
        )

    @staticmethod
    def _decode_spb(
        body: memoryview,
        endian: str,
        interfaces: list[_InterfaceConfig],
    ) -> RawPacket:
        """Unpack a legacy Simple Packet Block body into a `RawPacket`."""
        body_len = len(body)
        if body_len < 4:
            raise CaptureFormatError(f"PCAPNG SPB body too short: {body_len} bytes (expected >= 4).")
        if not interfaces:
            raise CaptureFormatError("PCAPNG SPB encountered before any Interface Description Block.")

        orig_len = struct.unpack_from(f"{endian}I", body, 0)[0]
        iface0 = interfaces[0]
        cap_len = orig_len if iface0.snap_len == 0 else min(orig_len, iface0.snap_len)

        if cap_len > MAX_PCAP_PACKET_LEN:
            raise CaptureFormatError(
                f"PCAPNG SPB cap_len {cap_len} exceeds safety limit {MAX_PCAP_PACKET_LEN}."
            )
        if 4 + _pad4(cap_len) > body_len:
            raise CaptureFormatError(
                f"PCAPNG SPB cap_len {cap_len} exceeds block body length {body_len}."
            )

        return RawPacket(
            timestamp_ns=iface0.ts_offset_ns,
            link_type=iface0.link_type,
            orig_len=orig_len,
            data=bytes(body[4 : 4 + cap_len]),
        )
