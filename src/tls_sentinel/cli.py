from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

from tls_sentinel import __version__
from tls_sentinel.engine import PipelineReport
from tls_sentinel.exceptions import TlsSentinelError
from tls_sentinel.sinks import create_tabular_sink, load_feature_dataframe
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
    ext.add_argument("-o", "--output", required=True, help="Path to output .csv or .parquet feature table.")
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
    ext.add_argument("-q", "--quiet", action="store_true", help="Suppress stage throughput summary output.")


def _register_train_subcommand(subparsers: Any) -> None:
    """Register the `tls-sentinel train` subcommand for Milestone 2 unsupervised training."""
    trn = subparsers.add_parser(
        "train",
        help="Train an unsupervised PyTorch FlowAutoencoder on benign flow features.",
    )
    trn.add_argument("benign_input", help="Path to benign training .csv or .parquet feature table.")
    trn.add_argument("-o", "--output", required=True, help="Path to save trained .pt detector bundle.")
    trn.add_argument(
        "--val-input",
        default=None,
        help="Optional separate benign validation feature table for threshold calibration.",
    )
    trn.add_argument("--epochs", type=int, default=40, help="Training epochs (default: 40).")
    trn.add_argument("--batch-size", type=int, default=64, help="Mini-batch size (default: 64).")
    trn.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate (default: 1e-3).")
    trn.add_argument(
        "--val-quantile",
        type=float,
        default=0.99,
        help="Validation error quantile for anomaly threshold calibration (default: 0.99).",
    )
    trn.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    trn.add_argument("-q", "--quiet", action="store_true", help="Suppress training summary output.")


def _register_evaluate_subcommand(subparsers: Any) -> None:
    """Register the `tls-sentinel evaluate` subcommand for Milestone 2 benchmark metrics."""
    evl = subparsers.add_parser(
        "evaluate",
        help="Evaluate Precision, Recall, F1, and AUROC on unseen benign vs. malicious tables.",
    )
    evl.add_argument("-m", "--model", required=True, help="Path to trained .pt detector checkpoint.")
    evl.add_argument("--benign", required=True, help="Path to unseen benign .csv or .parquet table.")
    evl.add_argument("--anomaly", required=True, help="Path to unseen malware/anomaly .csv or .parquet table.")
    evl.add_argument("-q", "--quiet", action="store_true", help="Suppress formatted evaluation output.")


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
    """Execute Milestone 1 `PcapSource | TcpDecodeStage | FlowAssemblyStage | FeatureExtractStage | Sink`."""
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


def _run_train(args: argparse.Namespace) -> int:
    """Load benign tabular features, train the zero-leakage autoencoder, and save the checkpoint."""
    from tls_sentinel.ml import (
        TrainingConfig,
        extract_numeric_matrix,
        save_detector_bundle,
        train_autoencoder,
    )

    train_df = load_feature_dataframe(args.benign_input)
    x_train = extract_numeric_matrix(train_df)

    x_val = None
    if args.val_input is not None:
        val_df = load_feature_dataframe(args.val_input)
        x_val = extract_numeric_matrix(val_df)

    cfg = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        val_quantile=args.val_quantile,
        seed=args.seed,
    )
    bundle = train_autoencoder(x_train, benign_val_matrix=x_val, config=cfg)
    save_detector_bundle(bundle, args.output)

    if not args.quiet:
        print(f"Model saved -> {args.output}")
        print(
            f"Final train loss: {bundle.train_loss_history[-1]:.6f} | "
            f"Best val loss: {min(bundle.val_loss_history):.6f} | "
            f"Calibrated threshold (q={bundle.val_quantile}): {bundle.threshold:.6f}"
        )
    return 0


def _run_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a saved detector checkpoint on unseen benign and malicious feature tables."""
    from tls_sentinel.ml import evaluate_detector, extract_numeric_matrix, load_detector_bundle

    bundle = load_detector_bundle(args.model)
    benign_mat = extract_numeric_matrix(load_feature_dataframe(args.benign))
    anom_mat = extract_numeric_matrix(load_feature_dataframe(args.anomaly))

    metrics = evaluate_detector(bundle, benign_matrix=benign_mat, anomaly_matrix=anom_mat)
    if not args.quiet:
        print(f"Evaluation Summary (samples={metrics.total_samples}, threshold={metrics.threshold:.6f})")
        print(
            f"Precision: {metrics.precision:.4f} | Recall: {metrics.recall:.4f} | "
            f"F1: {metrics.f1:.4f} | AUROC: {metrics.auroc:.4f} | "
            f"Benign FPR: {metrics.false_positive_rate:.4f}"
        )
        print(
            f"Mean benign error: {metrics.mean_benign_score:.6f} | "
            f"Mean anomaly error: {metrics.mean_anomaly_score:.6f}"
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
    _register_train_subcommand(subparsers)
    _register_evaluate_subcommand(subparsers)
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
        if args.command == "train":
            return _run_train(args)
        if args.command == "evaluate":
            return _run_evaluate(args)
    except (TlsSentinelError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
