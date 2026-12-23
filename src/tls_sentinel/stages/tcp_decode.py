from __future__ import annotations

from collections.abc import Iterable

from tls_sentinel.engine.pipeline import Stage
from tls_sentinel.exceptions import PacketDecodeError
from tls_sentinel.protocols.tcp import TcpSegment, decode_tcp_segment
from tls_sentinel.sources.pcap import RawPacket


class TcpDecodeStage(Stage[RawPacket, TcpSegment]):
    """Pipeline filter decoding `RawPacket` items into `TcpSegment` items while isolating non-TCP and malformed traffic."""

    def __init__(self, *, strict: bool = False) -> None:
        self._strict = strict
        self.non_tcp_packets = 0
        self.malformed_packets = 0

    def process(self, item: RawPacket) -> Iterable[TcpSegment]:
        """Decode one `RawPacket` and emit zero or one `TcpSegment`."""
        try:
            seg = decode_tcp_segment(item)
        except PacketDecodeError:
            self.malformed_packets += 1
            if self._strict:
                raise
            return ()

        if seg is None:
            self.non_tcp_packets += 1
            return ()

        return (seg,)
