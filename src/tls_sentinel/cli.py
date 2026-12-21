from __future__ import annotations

import argparse
from collections.abc import Sequence

from tls_sentinel import __version__


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser and subcommand registry."""
    parser = argparse.ArgumentParser(
        prog="tls-sentinel",
        description="Zero-decryption TLS telemetry, anomaly detection, and tamper-evident audit logging.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_subparsers(dest="command", metavar="<subcommand>")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
