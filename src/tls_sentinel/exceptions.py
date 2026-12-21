class TlsSentinelError(Exception):
    """Base exception for all domain and runtime errors in TLS Sentinel."""


class PipelineConfigurationError(TlsSentinelError):
    """Raised when a pipeline stage, source, or sink is composed with an incompatible target."""


class CaptureFormatError(TlsSentinelError):
    """Raised when a PCAP or PCAPNG stream contains invalid magic bytes or corrupted block headers."""


class PacketDecodeError(TlsSentinelError):
    """Raised when link, IPv4/IPv6, or TCP headers violate protocol framing or length bounds."""


class TlsParseError(TlsSentinelError):
    """Raised when a TLS record or handshake message is truncated or structurally invalid."""


class AuditTamperError(TlsSentinelError):
    """Raised when an audit log fails canonical hash, hash-chain linkage, sequence, or signature checks."""
