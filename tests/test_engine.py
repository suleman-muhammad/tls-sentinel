from __future__ import annotations

from collections.abc import Iterable

import pytest

from tls_sentinel.cli import main as cli_main
from tls_sentinel.engine import Pipeline, Stage, StageChain
from tls_sentinel.exceptions import PipelineConfigurationError
from tests.helpers import ListSink, MemorySource


class DoubleOddStage(Stage[int, int]):
    """Filter stage that drops even integers and doubles odd integers."""

    def process(self, item: int) -> Iterable[int]:
        if item % 2 == 0:
            return ()
        return (item * 2,)


class DuplicateStage(Stage[int, int]):
    """Filter stage that expands each integer into `(item, item + 1)`."""

    def process(self, item: int) -> Iterable[int]:
        yield item
        yield item + 1


class BatchSumStage(Stage[int, int]):
    """Stateful stage that sums fixed-size batches and flushes trailing items on EOF."""

    def __init__(self, batch_size: int) -> None:
        self._batch_size = batch_size
        self._buffer: list[int] = []

    def process(self, item: int) -> Iterable[int]:
        self._buffer.append(item)
        if len(self._buffer) >= self._batch_size:
            total = sum(self._buffer)
            self._buffer.clear()
            return (total,)
        return ()

    def flush(self) -> Iterable[int]:
        if self._buffer:
            total = sum(self._buffer)
            self._buffer.clear()
            return (total,)
        return ()


class FailingStage(Stage[int, int]):
    """Stage that raises a synthetic error mid-stream to verify cleanup."""

    def process(self, item: int) -> Iterable[int]:
        if item == 3:
            raise ValueError("synthetic stage failure")
        return (item,)


def test_direct_source_to_sink_pipeline() -> None:
    """Verify zero-stage `Source | Sink` composition, execution, and lifecycle hooks."""
    src = MemorySource([10, 20, 30])
    sink: ListSink[int] = ListSink()

    pipeline = src | sink
    assert isinstance(pipeline, Pipeline)

    report = pipeline.run()
    assert sink.items == [10, 20, 30]
    assert sink.opened and sink.closed and src.closed
    assert report.items_emitted_by_source == 3
    assert report.items_consumed_by_sink == 3
    assert report.stage_metrics == ()


def test_filtering_expansion_and_reusable_stage_chain() -> None:
    """Verify filtering, multi-item expansion, reusable `StageChain`, and stage metrics."""
    src = MemorySource([1, 2, 3, 4, 5])
    sink: ListSink[int] = ListSink()

    chain = DoubleOddStage() | DuplicateStage()
    assert isinstance(chain, StageChain)

    report = (src | chain | sink).run()

    assert sink.items == [2, 3, 6, 7, 10, 11]
    assert len(report.stage_metrics) == 2
    assert report.stage_metrics[0].name == "DoubleOddStage"
    assert report.stage_metrics[0].items_in == 5
    assert report.stage_metrics[0].items_out == 3
    assert report.stage_metrics[1].name == "DuplicateStage"
    assert report.stage_metrics[1].items_in == 3
    assert report.stage_metrics[1].items_out == 6
    assert report.sink_metrics.items_in == 6


def test_cascading_flush_propagates_through_downstream_stages() -> None:
    """Verify items emitted by an upstream `flush()` pass through downstream stages."""
    src = MemorySource([1, 2, 3, 4, 5])
    sink: ListSink[int] = ListSink()

    report = (src | BatchSumStage(batch_size=2) | DuplicateStage() | sink).run()

    assert sink.items == [3, 4, 7, 8, 5, 6]
    assert report.stage_metrics[0].items_in == 5
    assert report.stage_metrics[0].items_out == 3
    assert report.stage_metrics[1].items_in == 3
    assert report.stage_metrics[1].items_out == 6


def test_sink_and_source_close_on_stage_exception() -> None:
    """Verify both sink and source close deterministically when a stage raises an exception."""
    src = MemorySource([1, 2, 3, 4])
    sink: ListSink[int] = ListSink()

    with pytest.raises(ValueError, match="synthetic stage failure"):
        (src | FailingStage() | sink).run()

    assert sink.items == [1, 2]
    assert sink.opened and sink.closed
    assert src.closed


def test_invalid_pipe_target_raises_configuration_error() -> None:
    """Verify piping into unsupported objects raises `PipelineConfigurationError`."""
    src = MemorySource([1])
    with pytest.raises(PipelineConfigurationError):
        _ = src | "not_a_stage_or_sink"

    with pytest.raises(PipelineConfigurationError):
        _ = DoubleOddStage() | "not_a_stage"


def test_cli_help_runs_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CLI entry point prints usage and returns exit code 0 when invoked with no command."""
    exit_code = cli_main([])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "tls-sentinel" in captured.out
