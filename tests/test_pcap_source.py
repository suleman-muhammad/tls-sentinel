from __future__ import annotations

import struct
from pathlib import Path

import pytest

from tests.helpers import (
    ListSink,
    build_pcap_bytes,
    build_pcapng_block,
    build_pcapng_epb,
    build_pcapng_idb,
    build_pcapng_option,
    build_pcapng_shb,
    build_pcapng_spb,
)
from tls_sentinel.exceptions import CaptureFormatError
from tls_sentinel.sources import MAX_PCAP_PACKET_LEN, PcapSource, RawPacket


@pytest.mark.parametrize("endian", ["<", ">"])
@pytest.mark.parametrize("nanosecond", [False, True])
def test_classic_pcap_all_magic_variants_and_pipeline_integration(
    tmp_path: Path,
    endian: str,
    nanosecond: bool,
) -> None:
    """Verify little/big-endian and microsecond/nanosecond `.pcap` files stream through `PcapSource | ListSink`."""
    subsec_1 = 500_000 if not nanosecond else 500_000_123
    subsec_2 = 25 if not nanosecond else 999_999_999
    expected_ts_1 = 1_700_000_000 * 1_000_000_000 + (subsec_1 * 1_000 if not nanosecond else subsec_1)
    expected_ts_2 = 1_700_000_001 * 1_000_000_000 + (subsec_2 * 1_000 if not nanosecond else subsec_2)

    raw_bytes = build_pcap_bytes(
        [
            (1_700_000_000, subsec_1, b"\xaa\xbb\xcc\xdd\xee", 64),
            (1_700_000_001, subsec_2, b"\x11\x22\x33", None),
        ],
        endian=endian,
        nanosecond=nanosecond,
        link_type=0xF0000001,
    )
    pcap_file = tmp_path / "sample.pcap"
    pcap_file.write_bytes(raw_bytes)

    src = PcapSource(pcap_file)
    sink: ListSink[RawPacket] = ListSink()
    report = (src | sink).run()

    assert report.items_emitted_by_source == 2
    assert report.items_consumed_by_sink == 2
    assert sink.items == [
        RawPacket(
            timestamp_ns=expected_ts_1,
            link_type=1,
            orig_len=64,
            data=b"\xaa\xbb\xcc\xdd\xee",
        ),
        RawPacket(
            timestamp_ns=expected_ts_2,
            link_type=1,
            orig_len=3,
            data=b"\x11\x22\x33",
        ),
    ]


def test_pcapng_multi_interface_timestamp_resolutions_and_unknown_blocks(tmp_path: Path) -> None:
    """Verify PCAPNG IDB timestamp resolutions (default us, decimal ns, binary 2^-10 s, offset) and unaligned payloads."""
    shb = build_pcapng_shb(
        endian="<",
        options=build_pcapng_option(1, b"test-section", endian="<")
        + build_pcapng_option(0, b"", endian="<"),
    )
    idb_default_us = build_pcapng_idb(link_type=1, endian="<")
    idb_ns_with_offset = build_pcapng_idb(
        link_type=101,
        ts_resol_byte=9,
        ts_offset_sec=1_700_000_000,
        endian="<",
    )
    idb_binary_2_pow_10 = build_pcapng_idb(
        link_type=113,
        ts_resol_byte=0x80 | 10,
        endian="<",
    )
    unknown_custom_block = build_pcapng_block(0x00000BAD, b"ignored-metadata-payload!", endian="<")

    epb_0 = build_pcapng_epb(
        interface_id=0,
        ts_ticks=1_700_000_000_250_000,
        data=b"\x01\x02\x03\x04\x05",
        orig_len=60,
        endian="<",
    )
    epb_1 = build_pcapng_epb(
        interface_id=1,
        ts_ticks=123_456_789,
        data=b"\xde\xad\xbe\xef",
        endian="<",
    )
    epb_2 = build_pcapng_epb(
        interface_id=2,
        ts_ticks=1536,
        data=b"\xff",
        endian="<",
    )
    spb_0 = build_pcapng_spb(data=b"\xca\xfe\xba", orig_len=3, endian="<")

    capture_path = tmp_path / "multi_iface.pcapng"
    capture_path.write_bytes(
        b"".join(
            [
                shb,
                idb_default_us,
                idb_ns_with_offset,
                idb_binary_2_pow_10,
                unknown_custom_block,
                epb_0,
                epb_1,
                epb_2,
                spb_0,
            ]
        )
    )

    sink: ListSink[RawPacket] = ListSink()
    (PcapSource(capture_path) | sink).run()

    assert sink.items == [
        RawPacket(
            timestamp_ns=1_700_000_000_250_000_000,
            link_type=1,
            orig_len=60,
            data=b"\x01\x02\x03\x04\x05",
        ),
        RawPacket(
            timestamp_ns=1_700_000_000_123_456_789,
            link_type=101,
            orig_len=4,
            data=b"\xde\xad\xbe\xef",
        ),
        RawPacket(
            timestamp_ns=1_500_000_000,
            link_type=113,
            orig_len=1,
            data=b"\xff",
        ),
        RawPacket(
            timestamp_ns=0,
            link_type=1,
            orig_len=3,
            data=b"\xca\xfe\xba",
        ),
    ]


def test_pcapng_multiple_sections_switching_endianness(tmp_path: Path) -> None:
    """Verify multi-section PCAPNG resets interface tables and switches endianness cleanly across SHBs."""
    sec1 = b"".join(
        [
            build_pcapng_shb(endian="<"),
            build_pcapng_idb(link_type=1, endian="<"),
            build_pcapng_epb(interface_id=0, ts_ticks=1_000_000, data=b"sec1", endian="<"),
        ]
    )
    sec2 = b"".join(
        [
            build_pcapng_shb(endian=">"),
            build_pcapng_idb(link_type=276, ts_resol_byte=9, endian=">"),
            build_pcapng_epb(interface_id=0, ts_ticks=42, data=b"sec2!", endian=">"),
        ]
    )

    path = tmp_path / "two_sections.pcapng"
    path.write_bytes(sec1 + sec2)

    packets = list(PcapSource(path).read())
    assert packets == [
        RawPacket(timestamp_ns=1_000_000_000, link_type=1, orig_len=4, data=b"sec1"),
        RawPacket(timestamp_ns=42, link_type=276, orig_len=5, data=b"sec2!"),
    ]


def test_truncated_tail_recovery_versus_strict_mode(tmp_path: Path) -> None:
    """Verify interrupted trailing packets stop cleanly by default and raise in strict mode."""
    valid_two = build_pcap_bytes(
        [
            (100, 0, b"first-pkt", None),
            (101, 0, b"second-pkt", None),
        ]
    )
    cut_mid_second = valid_two[:-4]
    pcap_path = tmp_path / "interrupted.pcap"
    pcap_path.write_bytes(cut_mid_second)

    recovered = list(PcapSource(pcap_path, allow_truncated_tail=True).read())
    assert len(recovered) == 1
    assert recovered[0].data == b"first-pkt"

    with pytest.raises(CaptureFormatError, match="Truncated PCAP packet payload"):
        list(PcapSource(pcap_path, allow_truncated_tail=False).read())


def test_corrupt_headers_and_hostile_bounds_raise_capture_format_error(tmp_path: Path) -> None:
    """Verify invalid magic numbers, oversized lengths, bad interface IDs, and mismatched block lengths fail fast."""
    missing = tmp_path / "does_not_exist.pcap"
    with pytest.raises(CaptureFormatError, match="Unable to open"):
        list(PcapSource(missing).read())

    short_file = tmp_path / "short.pcap"
    short_file.write_bytes(b"\xd4\xc3")
    with pytest.raises(CaptureFormatError, match="shorter than 4-byte magic"):
        list(PcapSource(short_file).read())

    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"NOT_A_PCAP_FILE_AT_ALL!!")
    with pytest.raises(CaptureFormatError, match="Unsupported capture magic"):
        list(PcapSource(bad_magic).read())

    oversized_rec = (
        struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
        + struct.pack("<IIII", 1, 0, MAX_PCAP_PACKET_LEN + 1, MAX_PCAP_PACKET_LEN + 1)
    )
    oversized_path = tmp_path / "oversized.pcap"
    oversized_path.write_bytes(oversized_rec)
    with pytest.raises(CaptureFormatError, match="exceeds safety limit"):
        list(PcapSource(oversized_path).read())

    undef_iface_ng = b"".join(
        [
            build_pcapng_shb(endian="<"),
            build_pcapng_epb(interface_id=0, ts_ticks=1, data=b"abcd", endian="<"),
        ]
    )
    undef_iface_path = tmp_path / "undef_iface.pcapng"
    undef_iface_path.write_bytes(undef_iface_ng)
    with pytest.raises(CaptureFormatError, match="undefined interface_id"):
        list(PcapSource(undef_iface_path).read())

    valid_shb = build_pcapng_shb(endian="<")
    corrupt_tail_idb = build_pcapng_idb(link_type=1, endian="<")[:-4] + struct.pack("<I", 9999)
    bad_tail_path = tmp_path / "bad_tail.pcapng"
    bad_tail_path.write_bytes(valid_shb + corrupt_tail_idb)
    with pytest.raises(CaptureFormatError, match="trailing length mismatch"):
        list(PcapSource(bad_tail_path).read())
