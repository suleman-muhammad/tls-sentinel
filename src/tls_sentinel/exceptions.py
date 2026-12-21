class TlsSentinelError(Exception):
    pass


class PipelineConfigurationError(TlsSentinelError):
    pass


class CaptureFormatError(TlsSentinelError):
    pass


class PacketDecodeError(TlsSentinelError):
    pass


class TlsParseError(TlsSentinelError):
    pass


class AuditTamperError(TlsSentinelError):
    pass
