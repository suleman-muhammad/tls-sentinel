from __future__ import annotations

from tls_sentinel.exceptions import TlsParseError
from tls_sentinel.protocols.tls import (
    TLS_CONTENT_HANDSHAKE,
    ClientHelloInfo,
    ServerHelloInfo,
    parse_client_hello,
    parse_server_hello,
)

MAX_HANDSHAKE_BUFFER = 16384
MAX_STAGED_SEGMENTS = 32
SEQ_MOD = 0x100000000
SEQ_HALF = 0x80000000


class HandshakeReassembler:
    """Bounded 32-bit modular TCP sequence buffer extracting a single TLS `ClientHello` or `ServerHello`."""

    __slots__ = ("_base_seq", "_contiguous", "_done", "_is_client", "_staged")

    def __init__(self, *, is_client: bool) -> None:
        self._is_client = is_client
        self._base_seq: int | None = None
        self._contiguous: bytearray | None = bytearray()
        self._staged: dict[int, bytes] | None = {}
        self._done = False

    @property
    def is_done(self) -> bool:
        """Return True if handshake extraction succeeded or reassembly was terminated."""
        return self._done

    def observe_syn(self, syn_seq: int) -> None:
        """Anchor the initial payload sequence number to `(syn_seq + 1) mod 2^32`."""
        if self._done or self._base_seq is not None:
            return
        self._base_seq = (syn_seq + 1) & 0xFFFFFFFF

    def _close(self) -> None:
        """Release internal byte buffers and disable further reassembly."""
        self._done = True
        self._contiguous = None
        self._staged = None

    def _normalize_segment(self, seq_num: int, payload: bytes) -> tuple[int, bytes] | None:
        """Compute a clamped `[0, MAX_HANDSHAKE_BUFFER)` offset, trimming any prefix preceding `_base_seq`."""
        assert self._base_seq is not None
        raw_diff = (seq_num - self._base_seq) & 0xFFFFFFFF

        if raw_diff >= SEQ_HALF:
            signed_off = raw_diff - SEQ_MOD
            trim_front = -signed_off
            if trim_front >= len(payload):
                return None
            payload = payload[trim_front:]
            rel_off = 0
        else:
            rel_off = raw_diff

        if rel_off >= MAX_HANDSHAKE_BUFFER:
            self._close()
            return None

        if rel_off + len(payload) > MAX_HANDSHAKE_BUFFER:
            payload = payload[: MAX_HANDSHAKE_BUFFER - rel_off]

        return (rel_off, payload)

    def _drain_staged(self) -> None:
        """Stitch out-of-order staged segments that now adjoin or overlap `_contiguous`."""
        if self._contiguous is None or not self._staged:
            return

        while self._staged:
            next_off = min(self._staged)
            cur_len = len(self._contiguous)
            if next_off > cur_len:
                break

            chunk = self._staged.pop(next_off)
            overlap = cur_len - next_off
            if overlap < len(chunk):
                self._contiguous.extend(chunk[overlap:])

    def _try_parse(self) -> ClientHelloInfo | ServerHelloInfo | None:
        """Attempt TLS handshake decoding on `_contiguous`, closing on non-TLS or completed parse."""
        assert self._contiguous is not None
        if not self._contiguous:
            return None

        if self._contiguous[0] != TLS_CONTENT_HANDSHAKE:
            self._close()
            return None

        raw_stream = bytes(self._contiguous)
        try:
            if self._is_client:
                parsed: ClientHelloInfo | ServerHelloInfo | None = parse_client_hello(raw_stream)
            else:
                parsed = parse_server_hello(raw_stream)
        except TlsParseError:
            self._close()
            return None

        if parsed is not None:
            self._close()
            return parsed

        if len(self._contiguous) >= MAX_HANDSHAKE_BUFFER:
            self._close()
        return None

    def feed(self, seq_num: int, payload: bytes) -> ClientHelloInfo | ServerHelloInfo | None:
        """Feed one TCP segment payload and return the parsed Hello record once complete."""
        if self._done or not payload or self._contiguous is None or self._staged is None:
            return None

        if self._base_seq is None:
            self._base_seq = seq_num

        norm = self._normalize_segment(seq_num, payload)
        if norm is None or self._contiguous is None or self._staged is None:
            return None

        rel_off, trimmed = norm
        cur_len = len(self._contiguous)

        if rel_off <= cur_len:
            overlap = cur_len - rel_off
            if overlap < len(trimmed):
                self._contiguous.extend(trimmed[overlap:])
                self._drain_staged()
            return self._try_parse()

        if len(self._staged) >= MAX_STAGED_SEGMENTS and rel_off not in self._staged:
            self._close()
            return None

        existing = self._staged.get(rel_off)
        if existing is None or len(trimmed) > len(existing):
            self._staged[rel_off] = trimmed
        return None
