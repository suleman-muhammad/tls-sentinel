from __future__ import annotations

import struct
from dataclasses import dataclass

from tls_sentinel.exceptions import TlsParseError

TLS_CONTENT_HANDSHAKE = 0x16

TLS_HANDSHAKE_CLIENT_HELLO = 0x01
TLS_HANDSHAKE_SERVER_HELLO = 0x02

EXT_SERVER_NAME = 0x0000
EXT_SUPPORTED_GROUPS = 0x000A
EXT_EC_POINT_FORMATS = 0x000B
EXT_SIGNATURE_ALGORITHMS = 0x000D
EXT_ALPN = 0x0010
EXT_SUPPORTED_VERSIONS = 0x002B

MAX_TLS_RECORD_LEN = 16384 + 2048
MAX_HANDSHAKE_LEN = 65536

HELLO_RETRY_REQUEST_RANDOM = bytes.fromhex(
    "cf21ad74e59a6111be1d8c021e65b891c2a211167abb8c5e079e09e2c8a8339c"
)


def is_grease(val: int) -> bool:
    """Return True if a 16-bit integer matches one of the 16 RFC 8701 GREASE values."""
    return ((val & 0x0F0F) == 0x0A0A) and ((val >> 8) == (val & 0xFF))


@dataclass(slots=True, frozen=True)
class ClientHelloInfo:
    """Parsed fields extracted from a TLS `ClientHello` handshake message."""

    client_version: int
    session_id_len: int
    cipher_suites: tuple[int, ...]
    compression_methods: tuple[int, ...]
    extensions: tuple[int, ...]
    supported_groups: tuple[int, ...]
    ec_point_formats: tuple[int, ...]
    signature_algorithms: tuple[int, ...]
    supported_versions: tuple[int, ...]
    alpn_protocols: tuple[bytes, ...]
    sni: str | None

    @property
    def effective_version(self) -> int:
        """Return the highest non-GREASE version from `supported_versions`, or `client_version`."""
        vers = [v for v in self.supported_versions if not is_grease(v)]
        if vers:
            return max(vers)
        return self.client_version

    @property
    def first_alpn_str(self) -> str | None:
        """Return the first offered ALPN protocol decoded as ASCII/UTF-8, or None."""
        if not self.alpn_protocols:
            return None
        return self.alpn_protocols[0].decode("utf-8", errors="replace")


@dataclass(slots=True, frozen=True)
class ServerHelloInfo:
    """Parsed fields extracted from a TLS `ServerHello` handshake message."""

    server_version: int
    session_id_len: int
    cipher_suite: int
    compression_method: int
    extensions: tuple[int, ...]
    selected_version: int | None
    selected_alpn: bytes | None
    is_hello_retry_request: bool

    @property
    def effective_version(self) -> int:
        """Return `selected_version` from extension `0x002B` if present, otherwise `server_version`."""
        if self.selected_version is not None:
            return self.selected_version
        return self.server_version

    @property
    def selected_alpn_str(self) -> str | None:
        """Return the selected ALPN protocol decoded as UTF-8, or None."""
        if self.selected_alpn is None:
            return None
        return self.selected_alpn.decode("utf-8", errors="replace")


def extract_handshake_message(buf: bytes) -> tuple[int, bytes] | None:
    """Defragment consecutive `0x16` TLS records and return `(msg_type, body)` once complete, or None if waiting for more TCP bytes."""
    if not buf:
        return None

    if buf[0] != TLS_CONTENT_HANDSHAKE:
        raise TlsParseError(f"Expected TLS Handshake content type 0x16, got 0x{buf[0]:02x}.")

    pos = 0
    hs_chunks = bytearray()
    target_len: int | None = None

    while pos < len(buf):
        if pos + 5 > len(buf):
            return None

        content_type, legacy_ver, rec_len = struct.unpack_from("!BHH", buf, pos)
        if content_type != TLS_CONTENT_HANDSHAKE:
            raise TlsParseError(
                f"Non-handshake TLS record 0x{content_type:02x} interrupted incomplete handshake."
            )
        if (legacy_ver >> 8) != 0x03:
            raise TlsParseError(f"Invalid TLS record legacy version: 0x{legacy_ver:04x}.")
        if rec_len == 0 or rec_len > MAX_TLS_RECORD_LEN:
            raise TlsParseError(f"Invalid TLS record length: {rec_len}.")

        if pos + 5 + rec_len > len(buf):
            hs_chunks.extend(buf[pos + 5 :])
            if target_len is None and len(hs_chunks) >= 4:
                msg_len = (hs_chunks[1] << 16) | (hs_chunks[2] << 8) | hs_chunks[3]
                if msg_len > MAX_HANDSHAKE_LEN:
                    raise TlsParseError(
                        f"TLS handshake length {msg_len} exceeds limit {MAX_HANDSHAKE_LEN}."
                    )
                target_len = 4 + msg_len
            if target_len is not None and len(hs_chunks) >= target_len:
                return (hs_chunks[0], bytes(hs_chunks[4:target_len]))
            return None

        hs_chunks.extend(buf[pos + 5 : pos + 5 + rec_len])
        pos += 5 + rec_len

        if target_len is None and len(hs_chunks) >= 4:
            msg_len = (hs_chunks[1] << 16) | (hs_chunks[2] << 8) | hs_chunks[3]
            if msg_len > MAX_HANDSHAKE_LEN:
                raise TlsParseError(f"TLS handshake length {msg_len} exceeds limit {MAX_HANDSHAKE_LEN}.")
            target_len = 4 + msg_len

        if target_len is not None and len(hs_chunks) >= target_len:
            msg_type = hs_chunks[0]
            return (msg_type, bytes(hs_chunks[4:target_len]))

    return None


def _read_u16_list(ext_data: bytes, *, ext_name: str) -> tuple[int, ...]:
    """Parse an extension containing a 2-byte byte-length prefix followed by 2-byte integers."""
    if len(ext_data) < 2:
        raise TlsParseError(f"Truncated {ext_name} extension list header.")

    list_len = struct.unpack_from("!H", ext_data, 0)[0]
    if list_len % 2 != 0 or 2 + list_len > len(ext_data):
        raise TlsParseError(f"Invalid {ext_name} list byte length: {list_len}.")

    count = list_len // 2
    if count == 0:
        return ()
    return struct.unpack_from(f"!{count}H", ext_data, 2)


def _read_u8_list(ext_data: bytes, *, ext_name: str) -> tuple[int, ...]:
    """Parse an extension containing a 1-byte length prefix followed by 1-byte integers."""
    if len(ext_data) < 1:
        raise TlsParseError(f"Truncated {ext_name} extension list header.")

    list_len = ext_data[0]
    if 1 + list_len > len(ext_data):
        raise TlsParseError(f"Invalid {ext_name} list length: {list_len}.")

    return tuple(ext_data[1 : 1 + list_len])


def _parse_sni_extension(ext_data: bytes) -> str | None:
    """Extract the DNS host name (`name_type == 0x00`) from a TLS SNI extension."""
    if len(ext_data) == 0:
        return None
    if len(ext_data) < 2:
        raise TlsParseError("Truncated SNI server_name_list length.")

    list_len = struct.unpack_from("!H", ext_data, 0)[0]
    if 2 + list_len > len(ext_data):
        raise TlsParseError("SNI server_name_list exceeds extension boundary.")

    pos = 2
    end = 2 + list_len
    while pos < end:
        if pos + 3 > end:
            raise TlsParseError("Truncated SNI entry header.")
        name_type = ext_data[pos]
        name_len = struct.unpack_from("!H", ext_data, pos + 1)[0]
        pos += 3
        if pos + name_len > end:
            raise TlsParseError("SNI host_name exceeds server_name_list boundary.")
        raw_name = ext_data[pos : pos + name_len]
        pos += name_len
        if name_type == 0x00 and raw_name:
            return raw_name.decode("utf-8", errors="replace").strip()

    return None


def _parse_alpn_extension(ext_data: bytes) -> tuple[bytes, ...]:
    """Parse protocol byte strings from an ALPN extension (`0x0010`)."""
    if len(ext_data) < 2:
        raise TlsParseError("Truncated ALPN protocol_name_list header.")

    list_len = struct.unpack_from("!H", ext_data, 0)[0]
    if list_len == 0 or 2 + list_len > len(ext_data):
        raise TlsParseError(f"Invalid ALPN list length: {list_len}.")

    protos: list[bytes] = []
    pos = 2
    end = 2 + list_len
    while pos < end:
        proto_len = ext_data[pos]
        pos += 1
        if proto_len == 0 or pos + proto_len > end:
            raise TlsParseError(f"Invalid ALPN protocol entry length: {proto_len}.")
        protos.append(ext_data[pos : pos + proto_len])
        pos += proto_len

    return tuple(protos)


def _parse_client_supported_versions(ext_data: bytes) -> tuple[int, ...]:
    """Parse the 1-byte-prefixed list of 2-byte versions from a ClientHello `0x002B` extension."""
    if len(ext_data) < 1:
        raise TlsParseError("Truncated ClientHello supported_versions extension.")

    list_len = ext_data[0]
    if list_len == 0 or list_len % 2 != 0 or 1 + list_len > len(ext_data):
        raise TlsParseError(f"Invalid ClientHello supported_versions list length: {list_len}.")

    count = list_len // 2
    return struct.unpack_from(f"!{count}H", ext_data, 1)


def _parse_server_supported_version(ext_data: bytes) -> int:
    """Parse the bare 2-byte selected version from a ServerHello `0x002B` extension."""
    if len(ext_data) != 2:
        raise TlsParseError(
            f"ServerHello supported_versions extension must be 2 bytes, got {len(ext_data)}."
        )
    return struct.unpack_from("!H", ext_data, 0)[0]


def parse_client_hello_body(body: bytes) -> ClientHelloInfo:
    """Unpack a defragmented `ClientHello` handshake body into `ClientHelloInfo`."""
    if len(body) < 38:
        raise TlsParseError(f"ClientHello body too short: {len(body)} bytes.")

    client_ver = struct.unpack_from("!H", body, 0)[0]
    sid_len = body[34]
    pos = 35
    if sid_len > 32 or pos + sid_len > len(body):
        raise TlsParseError(f"Invalid ClientHello session_id length: {sid_len}.")
    pos += sid_len

    if pos + 2 > len(body):
        raise TlsParseError("Truncated ClientHello cipher_suites length.")
    cs_len = struct.unpack_from("!H", body, pos)[0]
    pos += 2
    if cs_len == 0 or cs_len % 2 != 0 or pos + cs_len > len(body):
        raise TlsParseError(f"Invalid ClientHello cipher_suites byte length: {cs_len}.")
    cs_count = cs_len // 2
    ciphers = struct.unpack_from(f"!{cs_count}H", body, pos)
    pos += cs_len

    if pos + 1 > len(body):
        raise TlsParseError("Truncated ClientHello compression_methods length.")
    comp_len = body[pos]
    pos += 1
    if comp_len == 0 or pos + comp_len > len(body):
        raise TlsParseError(f"Invalid ClientHello compression_methods length: {comp_len}.")
    comp_methods = tuple(body[pos : pos + comp_len])
    pos += comp_len

    ext_types: list[int] = []
    groups: tuple[int, ...] = ()
    point_formats: tuple[int, ...] = ()
    sig_algs: tuple[int, ...] = ()
    sup_versions: tuple[int, ...] = ()
    alpns: tuple[bytes, ...] = ()
    sni: str | None = None

    if pos < len(body):
        if pos + 2 > len(body):
            raise TlsParseError("Truncated ClientHello extensions total length.")
        exts_len = struct.unpack_from("!H", body, pos)[0]
        pos += 2
        if pos + exts_len > len(body):
            raise TlsParseError("ClientHello extensions length exceeds message boundary.")

        exts_end = pos + exts_len
        while pos < exts_end:
            if pos + 4 > exts_end:
                raise TlsParseError("Truncated TLV extension header in ClientHello.")
            ext_type, ext_len = struct.unpack_from("!HH", body, pos)
            pos += 4
            if pos + ext_len > exts_end:
                raise TlsParseError(f"ClientHello extension 0x{ext_type:04x} exceeds block bounds.")

            ext_data = body[pos : pos + ext_len]
            pos += ext_len
            ext_types.append(ext_type)

            if ext_type == EXT_SERVER_NAME:
                sni = _parse_sni_extension(ext_data)
            elif ext_type == EXT_SUPPORTED_GROUPS:
                groups = _read_u16_list(ext_data, ext_name="supported_groups")
            elif ext_type == EXT_EC_POINT_FORMATS:
                point_formats = _read_u8_list(ext_data, ext_name="ec_point_formats")
            elif ext_type == EXT_SIGNATURE_ALGORITHMS:
                sig_algs = _read_u16_list(ext_data, ext_name="signature_algorithms")
            elif ext_type == EXT_ALPN:
                alpns = _parse_alpn_extension(ext_data)
            elif ext_type == EXT_SUPPORTED_VERSIONS:
                sup_versions = _parse_client_supported_versions(ext_data)

    return ClientHelloInfo(
        client_version=client_ver,
        session_id_len=sid_len,
        cipher_suites=ciphers,
        compression_methods=comp_methods,
        extensions=tuple(ext_types),
        supported_groups=groups,
        ec_point_formats=point_formats,
        signature_algorithms=sig_algs,
        supported_versions=sup_versions,
        alpn_protocols=alpns,
        sni=sni,
    )


def parse_server_hello_body(body: bytes) -> ServerHelloInfo:
    """Unpack a defragmented `ServerHello` handshake body into `ServerHelloInfo`."""
    if len(body) < 38:
        raise TlsParseError(f"ServerHello body too short: {len(body)} bytes.")

    server_ver = struct.unpack_from("!H", body, 0)[0]
    random_bytes = body[2:34]
    is_hrr = random_bytes == HELLO_RETRY_REQUEST_RANDOM

    sid_len = body[34]
    pos = 35
    if sid_len > 32 or pos + sid_len + 3 > len(body):
        raise TlsParseError(f"Invalid ServerHello session_id length: {sid_len}.")
    pos += sid_len

    cipher_suite = struct.unpack_from("!H", body, pos)[0]
    comp_method = body[pos + 2]
    pos += 3

    ext_types: list[int] = []
    selected_ver: int | None = None
    selected_alpn: bytes | None = None

    if pos < len(body):
        if pos + 2 > len(body):
            raise TlsParseError("Truncated ServerHello extensions total length.")
        exts_len = struct.unpack_from("!H", body, pos)[0]
        pos += 2
        if pos + exts_len > len(body):
            raise TlsParseError("ServerHello extensions length exceeds message boundary.")

        exts_end = pos + exts_len
        while pos < exts_end:
            if pos + 4 > exts_end:
                raise TlsParseError("Truncated TLV extension header in ServerHello.")
            ext_type, ext_len = struct.unpack_from("!HH", body, pos)
            pos += 4
            if pos + ext_len > exts_end:
                raise TlsParseError(f"ServerHello extension 0x{ext_type:04x} exceeds block bounds.")

            ext_data = body[pos : pos + ext_len]
            pos += ext_len
            ext_types.append(ext_type)

            if ext_type == EXT_SUPPORTED_VERSIONS:
                selected_ver = _parse_server_supported_version(ext_data)
            elif ext_type == EXT_ALPN:
                alpns = _parse_alpn_extension(ext_data)
                selected_alpn = alpns[0] if alpns else None

    return ServerHelloInfo(
        server_version=server_ver,
        session_id_len=sid_len,
        cipher_suite=cipher_suite,
        compression_method=comp_method,
        extensions=tuple(ext_types),
        selected_version=selected_ver,
        selected_alpn=selected_alpn,
        is_hello_retry_request=is_hrr,
    )


def parse_client_hello(record_stream: bytes) -> ClientHelloInfo | None:
    """Parse a `ClientHello` from raw TLS record bytes, returning None if TCP bytes are still incomplete."""
    extracted = extract_handshake_message(record_stream)
    if extracted is None:
        return None

    msg_type, body = extracted
    if msg_type != TLS_HANDSHAKE_CLIENT_HELLO:
        raise TlsParseError(f"Expected ClientHello (0x01), got handshake type 0x{msg_type:02x}.")
    return parse_client_hello_body(body)


def parse_server_hello(record_stream: bytes) -> ServerHelloInfo | None:
    """Parse a `ServerHello` from raw TLS record bytes, returning None if TCP bytes are still incomplete."""
    extracted = extract_handshake_message(record_stream)
    if extracted is None:
        return None

    msg_type, body = extracted
    if msg_type != TLS_HANDSHAKE_SERVER_HELLO:
        raise TlsParseError(f"Expected ServerHello (0x02), got handshake type 0x{msg_type:02x}.")
    return parse_server_hello_body(body)
