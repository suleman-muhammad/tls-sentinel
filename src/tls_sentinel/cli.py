from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

from tls_sentinel import __version__
from tls_sentinel.engine import PipelineReport
from tls_sentinel.exceptions import TlsSentinelError
from tls_sentinel.sinks import create_tabular_sink
from tls_sentinel.sources import PcapSource
from tls_sentinel.stages import (
    DEFAULT_IDLE_TIMEOUT_SEC,
    FeatureExtractStage,
    FlowAssemblyStage,
    TcpDecodeStage,
)


def _register_extract_subcommand(subparsers: Any) -> None:
    """Register the `tls-sentinel extract` subcommand for Milestone 1 telemetry extraction."""
    ext = subparsers.add_parser(
        "extract",
        help="Extract zero-decryption TCP flow behavior and JA3/JA4 TLS features into CSV or Parquet.",
    )
    ext.add_argument("input", help="Path to input .pcap or .pcapng capture file.")
    ext.add_argument(
        "-o",
        "--output",
        required=True,
        help="Path to output .csv or .parquet feature table.",
    )
    ext.add_argument(
        "-f",
        "--format",
        choices=("auto", "csv", "parquet"),
        default="auto",
        help="Explicit tabular output format (defaults to inferring from --output extension).",
    )
    ext.add_argument(
        "--idle-timeout",
        type=float,
        default=DEFAULT_IDLE_TIMEOUT_SEC,
        help=f"Flow idle timeout in seconds (default: {DEFAULT_IDLE_TIMEOUT_SEC}).",
    )
    ext.add_argument(
        "--strict-packets",
        action="store_true",
        help="Abort immediately if a malformed link, IP, or TCP header is encountered.",
    )
    ext.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress pipeline stage throughput summary output.",
    )


def _print_pipeline_report(
    report: PipelineReport,
    *,
    non_tcp: int,
    malformed: int,
    output_path: str,
) -> None:
    """Print a formatted per-stage item and throughput summary table."""
    all_rows = [report.source_metrics, *report.stage_metrics, report.sink_metrics]
    print(f"Extraction complete -> {output_path}")
    print(f"{'Component':<22} {'In':>10} {'Out':>10} {'Time (ms)':>12} {'Items/sec':>14}")
    print("-" * 72)
    for m in all_rows:
        print(
            f"{m.name:<22} {m.items_in:>10} {m.items_out:>10} "
            f"{m.elapsed_ms:>12.2f} {m.items_per_sec:>14.1f}"
        )
    print("-" * 72)
    print(
        f"Total wall time: {report.total_elapsed_ms:.2f} ms | "
        f"Flows written: {report.items_consumed_by_sink} | "
        f"Non-TCP skipped: {non_tcp} | Malformed skipped: {malformed}"
    )


def _run_extract(args: argparse.Namespace) -> int:
    """Wire and execute the Milestone 1 `PcapSource | TcpDecodeStage | FlowAssemblyStage | FeatureExtractStage | Sink` pipeline."""
    fmt = None if args.format == "auto" else args.format
    source = PcapSource(args.input)
    tcp_stage = TcpDecodeStage(strict=args.strict_packets)
    flow_stage = FlowAssemblyStage(idle_timeout_sec=args.idle_timeout)
    feat_stage = FeatureExtractStage()
    sink = create_tabular_sink(args.output, fmt=fmt)

    report = (source | tcp_stage | flow_stage | feat_stage | sink).run()
    if not args.quiet:
        _print_pipeline_report(
            report,
            non_tcp=tcp_stage.non_tcp_packets,
            malformed=tcp_stage.malformed_packets,
            output_path=args.output,
        )
    return 0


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
    subparsers = parser.add_subparsers(dest="command", metavar="<subcommand>")
    _register_extract_subcommand(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "extract":
            return _run_extract(args)
    except (TlsSentinelError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
