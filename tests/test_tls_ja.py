from __future__ import annotations

import hashlib
import struct

import pytest

from tests.helpers import (
    build_alpn_ext,
    build_client_hello_record,
    build_client_supported_versions_ext,
    build_ec_point_formats_ext,
    build_server_hello_record,
    build_server_supported_version_ext,
    build_sni_ext,
    build_tls_ext,
    build_u16_list_ext,
    wrap_tls_handshake,
)
from tls_sentinel.exceptions import TlsParseError
from tls_sentinel.protocols import (
    HELLO_RETRY_REQUEST_RANDOM,
    JA4_EMPTY_HASH,
    MAX_HANDSHAKE_LEN,
    MAX_TLS_RECORD_LEN,
    build_tls_fingerprints,
    compute_ja3,
    compute_ja3_raw,
    compute_ja3s,
    compute_ja3s_raw,
    compute_ja4,
    compute_ja4s,
    count_grease_values,
    is_grease,
    parse_client_hello,
    parse_server_hello,
)


def test_rfc8701_grease_detection_exact_16_values() -> None:
    """Verify all 16 RFC 8701 GREASE codes match and asymmetric lookalikes return False."""
    grease_codes = [((n << 4) | 0x0A) << 8 | ((n << 4) | 0x0A) for n in range(16)]
    for code in grease_codes:
        assert is_grease(code)

    assert not is_grease(0x1A2A)
    assert not is_grease(0x0A0B)
    assert not is_grease(0x1301)
    assert not is_grease(0x0000)


def test_tls13_xargs_client_hello_and_exact_ja3_ja4() -> None:
    """Verify TLS 1.3 ClientHello decoding (`example.ulfheim.net`) and exact JA3/JA4 math."""
    exts = b"".join(
        [
            build_tls_ext(0x0A0A, b""),
            build_sni_ext("example.ulfheim.net"),
            build_ec_point_formats_ext([0]),
            build_u16_list_ext(0x000A, [0x2A2A, 0x001D, 0x0017]),
            build_alpn_ext([b"h2", b"http/1.1"]),
            build_u16_list_ext(0x000D, [0x0403, 0x0804, 0x0401]),
            build_client_supported_versions_ext([0xFAFA, 0x0304, 0x0303]),
        ]
    )
    record = build_client_hello_record(
        client_version=0x0303,
        session_id=b"\xaa" * 32,
        ciphers=[0x1A1A, 0x1302, 0x1301, 0x1303],
        extensions_blob=exts,
    )

    ch = parse_client_hello(record)
    assert ch is not None
    assert ch.client_version == 0x0303
    assert ch.effective_version == 0x0304
    assert ch.session_id_len == 32
    assert ch.sni == "example.ulfheim.net"
    assert ch.first_alpn_str == "h2"
    assert count_grease_values(ch) == 4

    expected_ja3_raw = "771,4866-4865-4867,0-11-10-16-13-43,29-23,0"
    assert compute_ja3_raw(ch) == expected_ja3_raw
    assert compute_ja3(ch) == hashlib.md5(expected_ja3_raw.encode("ascii")).hexdigest()

    expected_b = hashlib.sha256(b"1301,1302,1303").hexdigest()[:12]
    expected_c = hashlib.sha256(b"000a,000b,000d,002b_0403,0804,0401").hexdigest()[:12]
    assert compute_ja4(ch) == f"t13d0306h2_{expected_b}_{expected_c}"


def test_chrome_extension_and_grease_shuffling_breaks_ja3_but_preserves_ja4() -> None:
    """Verify extension and cipher order randomization breaks JA3 while keeping JA4 invariant."""
    ext_sni = build_sni_ext("api.service.org")
    ext_groups = build_u16_list_ext(0x000A, [0x001D, 0x0017])
    ext_alpn = build_alpn_ext([b"http/1.1"])
    ext_sigs = build_u16_list_ext(0x000D, [0x0804, 0x0403])
    ext_vers = build_client_supported_versions_ext([0x0304])

    rec_1 = build_client_hello_record(
        ciphers=[0x0A0A, 0x1303, 0x1301, 0xC02F],
        extensions_blob=build_tls_ext(0x1A1A, b"") + ext_sni + ext_groups + ext_alpn + ext_sigs + ext_vers,
    )
    rec_2 = build_client_hello_record(
        ciphers=[0xC02F, 0xDADA, 0x1301, 0x1303],
        extensions_blob=ext_vers + ext_sigs + build_tls_ext(0xBABA, b"x") + ext_alpn + ext_groups + ext_sni,
    )

    ch_1 = parse_client_hello(rec_1)
    ch_2 = parse_client_hello(rec_2)
    assert ch_1 is not None and ch_2 is not None

    assert compute_ja3(ch_1) != compute_ja3(ch_2)
    assert compute_ja4(ch_1) == compute_ja4(ch_2)
    assert compute_ja4(ch_1).startswith("t13d0305h1_")


def test_tls13_server_hello_ja3s_ja4s_and_wire_order_sensitivity() -> None:
    """Verify ServerHello parsing, JA3S/JA4S values, and JA4S wire-order preservation."""
    ext_ver = build_server_supported_version_ext(0x0304)
    ext_key_share = build_tls_ext(0x0033, b"\x00\x1d\x00\x02\xaa\xbb")
    ext_alpn = build_alpn_ext([b"h2"])

    sh_rec_1 = build_server_hello_record(
        cipher_suite=0x1301,
        extensions_blob=ext_ver + ext_key_share + ext_alpn,
    )
    sh_rec_2 = build_server_hello_record(
        cipher_suite=0x1301,
        extensions_blob=ext_key_share + ext_ver + ext_alpn,
    )

    sh_1 = parse_server_hello(sh_rec_1)
    sh_2 = parse_server_hello(sh_rec_2)
    assert sh_1 is not None and sh_2 is not None
    assert sh_1.effective_version == 0x0304
    assert sh_1.selected_alpn_str == "h2"
    assert not sh_1.is_hello_retry_request

    assert compute_ja3s_raw(sh_1) == "771,4865,43-51-16"
    assert compute_ja3s(sh_1) == hashlib.md5(b"771,4865,43-51-16").hexdigest()

    expected_c1 = hashlib.sha256(b"002b,0033").hexdigest()[:12]
    assert compute_ja4s(sh_1) == f"t1303h2_1301_{expected_c1}"
    assert compute_ja4s(sh_1) != compute_ja4s(sh_2)

    bundle = build_tls_fingerprints(None, sh_1)
    assert bundle.ja3 is None and bundle.ja4 is None
    assert bundle.ja4s == f"t1303h2_1301_{expected_c1}"


def test_hello_retry_request_magic_random_detection() -> None:
    """Verify RFC 8446 HelloRetryRequest magic random sets `is_hello_retry_request`."""
    rec = build_server_hello_record(
        random_bytes=HELLO_RETRY_REQUEST_RANDOM,
        extensions_blob=build_server_supported_version_ext(0x0304),
    )
    sh = parse_server_hello(rec)
    assert sh is not None
    assert sh.is_hello_retry_request


def test_multi_record_tls_defragmentation_and_incomplete_tcp_prefix() -> None:
    """Verify large ClientHello split across 3 `0x16` records waits for full bytes before parsing."""
    big_padding_ext = build_tls_ext(0x0015, b"\x00" * 300)
    exts = build_sni_ext("pq.cloudflare.com") + big_padding_ext + build_client_supported_versions_ext([0x0304])
    split_records = build_client_hello_record(extensions_blob=exts, record_chunk_size=120)

    assert parse_client_hello(b"") is None
    assert parse_client_hello(split_records[:3]) is None
    assert parse_client_hello(split_records[:100]) is None
    assert parse_client_hello(split_records[:-1]) is None

    ch = parse_client_hello(split_records)
    assert ch is not None
    assert ch.sni == "pq.cloudflare.com"
    assert ch.effective_version == 0x0304


def test_coalesced_tls12_server_hello_extracts_before_trailing_certificate_bytes() -> None:
    """Verify a coalesced TLS 1.2 record (`ServerHello + Certificate`) parses `ServerHello` from the first TCP segment."""
    sh_body = (
        struct.pack("!H", 0x0303)
        + (b"\x33" * 32)
        + b"\x00"
        + struct.pack("!HB", 0xC02F, 0x00)
        + struct.pack("!H", 0)
    )
    sh_msg = bytes([0x02, 0x00, 0x00, len(sh_body)]) + sh_body
    cert_msg_stub = bytes([0x0B, 0x00, 0x10, 0x00]) + (b"\x99" * 4096)
    coalesced_payload = sh_msg + cert_msg_stub
    coalesced_record = struct.pack("!BHH", 0x16, 0x0303, len(coalesced_payload)) + coalesced_payload

    first_tcp_segment = coalesced_record[:200]
    sh = parse_server_hello(first_tcp_segment)
    assert sh is not None
    assert sh.cipher_suite == 0xC02F
    assert compute_ja4s(sh) == f"t120000_c02f_{JA4_EMPTY_HASH}"


def test_ja4_edge_cases_ip_literal_sni_missing_extensions_and_binary_alpn() -> None:
    """Verify IP-literal SNI (`'i'`), zero-extension fallback hashes, and non-alphanumeric ALPN hex fallback."""
    ip_sni_rec = build_client_hello_record(
        client_version=0x0303,
        ciphers=[0x002F],
        extensions_blob=build_sni_ext("192.168.1.50") + build_alpn_ext([b"\xab\xcd"]),
    )
    ch_ip = parse_client_hello(ip_sni_rec)
    assert ch_ip is not None
    ja4_ip = compute_ja4(ch_ip)
    assert ja4_ip.startswith("t12i0102ad_")
    assert ja4_ip.endswith(f"_{JA4_EMPTY_HASH}")

    bare_rec = build_client_hello_record(
        client_version=0x0301,
        ciphers=[0x0A0A],
        extensions_blob=None,
    )
    ch_bare = parse_client_hello(bare_rec)
    assert ch_bare is not None
    assert compute_ja4(ch_bare) == f"t10i000000_{JA4_EMPTY_HASH}_{JA4_EMPTY_HASH}"


def test_hostile_non_handshake_and_empty_record_rejected() -> None:
    """Verify HTTP plaintext, zero-length `0x16` records, and oversized lengths raise `TlsParseError`."""
    with pytest.raises(TlsParseError, match="Expected TLS Handshake content type 0x16"):
        parse_client_hello(b"GET / HTTP/1.1\r\nHost: example.com\r\n\r\n")

    empty_frag = struct.pack("!BHH", 0x16, 0x0301, 0)
    with pytest.raises(TlsParseError, match="Invalid TLS record length: 0"):
        parse_client_hello(empty_frag)

    oversized_rec = struct.pack("!BHH", 0x16, 0x0303, MAX_TLS_RECORD_LEN + 1)
    with pytest.raises(TlsParseError, match="Invalid TLS record length"):
        parse_client_hello(oversized_rec)

    bad_ver_rec = struct.pack("!BHH", 0x16, 0x0501, 10) + (b"\x00" * 10)
    with pytest.raises(TlsParseError, match="Invalid TLS record legacy version"):
        parse_client_hello(bad_ver_rec)

    huge_len = MAX_HANDSHAKE_LEN + 10
    hs_hdr = bytes([0x01, (huge_len >> 16) & 0xFF, (huge_len >> 8) & 0xFF, huge_len & 0xFF])
    huge_rec = struct.pack("!BHH", 0x16, 0x0301, len(hs_hdr)) + hs_hdr
    with pytest.raises(TlsParseError, match="exceeds limit"):
        parse_client_hello(huge_rec)


def test_hostile_malformed_client_and_server_hello_bounds_rejected() -> None:
    """Verify corrupt inner lengths, odd cipher arrays, and wrong message types raise `TlsParseError`."""
    sh_rec = build_server_hello_record()
    with pytest.raises(TlsParseError, match="Expected ClientHello"):
        parse_client_hello(sh_rec)

    ch_rec = build_client_hello_record()
    with pytest.raises(TlsParseError, match="Expected ServerHello"):
        parse_server_hello(ch_rec)

    odd_ciphers_body = (
        struct.pack("!H", 0x0303)
        + (b"\x00" * 32)
        + b"\x00"
        + struct.pack("!H", 3)
        + b"\x13\x01\x13"
        + b"\x01\x00"
    )
    with pytest.raises(TlsParseError, match="Invalid ClientHello cipher_suites"):
        parse_client_hello(wrap_tls_handshake(0x01, odd_ciphers_body))

    overread_ext = struct.pack("!HH", 0x0000, 50) + b"short"
    with pytest.raises(TlsParseError, match="exceeds block bounds"):
        parse_client_hello(build_client_hello_record(extensions_blob=overread_ext))

    bad_sh_ver_ext = build_tls_ext(0x002B, b"\x02\x03\x04")
    with pytest.raises(TlsParseError, match="must be 2 bytes"):
        parse_server_hello(build_server_hello_record(extensions_blob=bad_sh_ver_ext))
