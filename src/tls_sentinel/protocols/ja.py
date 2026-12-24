from __future__ import annotations

import hashlib
import ipaddress
from dataclasses import dataclass

from tls_sentinel.protocols.tls import (
    EXT_ALPN,
    EXT_SERVER_NAME,
    ClientHelloInfo,
    ServerHelloInfo,
    is_grease,
)

JA4_EMPTY_HASH = "000000000000"

JA4_VERSION_MAP: dict[int, str] = {
    0x0304: "13",
    0x0303: "12",
    0x0302: "11",
    0x0301: "10",
    0x0300: "s3",
    0x0002: "s2",
}


@dataclass(slots=True, frozen=True)
class TlsFingerprints:
    """Combined client and server JA3/JA3S and JA4/JA4S fingerprints for a TLS flow."""

    ja3: str | None = None
    ja3_raw: str | None = None
    ja4: str | None = None
    ja3s: str | None = None
    ja3s_raw: str | None = None
    ja4s: str | None = None


def count_grease_values(hello: ClientHelloInfo) -> int:
    """Count total RFC 8701 GREASE placeholders across 2-byte ClientHello lists."""
    fields = (
        hello.cipher_suites,
        hello.extensions,
        hello.supported_groups,
        hello.signature_algorithms,
        hello.supported_versions,
    )
    total = 0
    for seq in fields:
        for val in seq:
            if is_grease(val):
                total += 1
    return total


def _is_ascii_alnum(byte_val: int) -> bool:
    """Return True if a single byte value is an ASCII digit or ASCII letter."""
    return (48 <= byte_val <= 57) or (65 <= byte_val <= 90) or (97 <= byte_val <= 122)


def _is_ip_literal(host: str) -> bool:
    """Return True if `host` parses as an IPv4 or IPv6 literal rather than a DNS domain."""
    cleaned = host.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        return False


def _format_ja4_version(ver: int) -> str:
    """Map a 16-bit TLS protocol version integer to its 2-character JA4 version code."""
    return JA4_VERSION_MAP.get(ver, "00")


def _format_ja4_alpn(proto: bytes | None) -> str:
    """Derive the 2-character JA4 ALPN label using ASCII endpoints or hex nibbles."""
    if not proto:
        return "00"

    first_b = proto[0]
    last_b = proto[-1]
    if _is_ascii_alnum(first_b) and _is_ascii_alnum(last_b):
        return chr(first_b) + chr(last_b)

    hex_str = proto.hex()
    return hex_str[0] + hex_str[-1]


def _truncated_sha256(text: str) -> str:
    """Compute the first 12 lowercase hex characters of SHA-256 over an ASCII string."""
    if not text:
        return JA4_EMPTY_HASH
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:12]


def compute_ja3_raw(hello: ClientHelloInfo) -> str:
    """Build the canonical unhashed JA3 decimal string from a `ClientHelloInfo`."""
    ciphers = "-".join(str(c) for c in hello.cipher_suites if not is_grease(c))
    exts = "-".join(str(e) for e in hello.extensions if not is_grease(e))
    groups = "-".join(str(g) for g in hello.supported_groups if not is_grease(g))
    formats = "-".join(str(p) for p in hello.ec_point_formats)
    return f"{hello.client_version},{ciphers},{exts},{groups},{formats}"


def compute_ja3(hello: ClientHelloInfo) -> str:
    """Compute the 32-character lowercase MD5 JA3 fingerprint for a `ClientHelloInfo`."""
    raw = compute_ja3_raw(hello)
    return hashlib.md5(raw.encode("ascii")).hexdigest()


def compute_ja3s_raw(hello: ServerHelloInfo) -> str:
    """Build the canonical unhashed JA3S decimal string from a `ServerHelloInfo`."""
    exts = "-".join(str(e) for e in hello.extensions if not is_grease(e))
    return f"{hello.server_version},{hello.cipher_suite},{exts}"


def compute_ja3s(hello: ServerHelloInfo) -> str:
    """Compute the 32-character lowercase MD5 JA3S fingerprint for a `ServerHelloInfo`."""
    raw = compute_ja3s_raw(hello)
    return hashlib.md5(raw.encode("ascii")).hexdigest()


def compute_ja4(hello: ClientHelloInfo) -> str:
    """Compute the FoxIO `ja4_a_ja4_b_ja4_c` fingerprint for a TCP TLS `ClientHelloInfo`."""
    ver_code = _format_ja4_version(hello.effective_version)
    sni_flag = "d" if (hello.sni and not _is_ip_literal(hello.sni)) else "i"

    ciphers = [c for c in hello.cipher_suites if not is_grease(c)]
    all_exts = [e for e in hello.extensions if not is_grease(e)]

    cipher_cnt = f"{min(len(ciphers), 99):02d}"
    ext_cnt = f"{min(len(all_exts), 99):02d}"
    first_alpn = hello.alpn_protocols[0] if hello.alpn_protocols else None
    alpn_code = _format_ja4_alpn(first_alpn)

    ja4_a = f"t{ver_code}{sni_flag}{cipher_cnt}{ext_cnt}{alpn_code}"

    if not ciphers:
        ja4_b = JA4_EMPTY_HASH
    else:
        cipher_csv = ",".join(f"{c:04x}" for c in sorted(ciphers))
        ja4_b = _truncated_sha256(cipher_csv)

    hashed_exts = sorted(e for e in all_exts if e not in (EXT_SERVER_NAME, EXT_ALPN))
    sig_algs = [s for s in hello.signature_algorithms if not is_grease(s)]

    if not hashed_exts and not sig_algs:
        ja4_c = JA4_EMPTY_HASH
    else:
        ext_csv = ",".join(f"{e:04x}" for e in hashed_exts)
        if sig_algs:
            sig_csv = ",".join(f"{s:04x}" for s in sig_algs)
            raw_c = f"{ext_csv}_{sig_csv}" if ext_csv else sig_csv
        else:
            raw_c = ext_csv
        ja4_c = _truncated_sha256(raw_c)

    return f"{ja4_a}_{ja4_b}_{ja4_c}"


def compute_ja4s(hello: ServerHelloInfo) -> str:
    """Compute the FoxIO `ja4s_a_ja4s_b_ja4s_c` fingerprint for a TCP TLS `ServerHelloInfo`."""
    ver_code = _format_ja4_version(hello.effective_version)
    all_exts = [e for e in hello.extensions if not is_grease(e)]
    ext_cnt = f"{min(len(all_exts), 99):02d}"
    alpn_code = _format_ja4_alpn(hello.selected_alpn)

    ja4s_a = f"t{ver_code}{ext_cnt}{alpn_code}"
    ja4s_b = f"{hello.cipher_suite:04x}"

    wire_exts = [e for e in all_exts if e not in (EXT_SERVER_NAME, EXT_ALPN)]
    if not wire_exts:
        ja4s_c = JA4_EMPTY_HASH
    else:
        ext_csv = ",".join(f"{e:04x}" for e in wire_exts)
        ja4s_c = _truncated_sha256(ext_csv)

    return f"{ja4s_a}_{ja4s_b}_{ja4s_c}"


def build_tls_fingerprints(
    client_hello: ClientHelloInfo | None,
    server_hello: ServerHelloInfo | None = None,
) -> TlsFingerprints:
    """Compute all available client and server fingerprints from parsed handshake records."""
    ja3: str | None = None
    ja3_raw: str | None = None
    ja4: str | None = None
    ja3s: str | None = None
    ja3s_raw: str | None = None
    ja4s: str | None = None

    if client_hello is not None:
        ja3_raw = compute_ja3_raw(client_hello)
        ja3 = hashlib.md5(ja3_raw.encode("ascii")).hexdigest()
        ja4 = compute_ja4(client_hello)

    if server_hello is not None:
        ja3s_raw = compute_ja3s_raw(server_hello)
        ja3s = hashlib.md5(ja3s_raw.encode("ascii")).hexdigest()
        ja4s = compute_ja4s(server_hello)

    return TlsFingerprints(
        ja3=ja3,
        ja3_raw=ja3_raw,
        ja4=ja4,
        ja3s=ja3s,
        ja3s_raw=ja3s_raw,
        ja4s=ja4s,
    )
