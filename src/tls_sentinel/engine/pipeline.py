from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, overload

from tls_sentinel.exceptions import PipelineConfigurationError

T = TypeVar("T")
InT = TypeVar("InT")
OutT = TypeVar("OutT")
NextT = TypeVar("NextT")


@dataclass(slots=True, frozen=True)
class StageMetrics:
    """Execution timing and item-count metrics recorded for a single pipeline component."""

    name: str
    items_in: int
    items_out: int
    elapsed_ns: int

    @property
    def elapsed_ms(self) -> float:
        """Return total component execution time in milliseconds."""
        return self.elapsed_ns / 1_000_000.0

    @property
    def items_per_sec(self) -> float:
        """Return component throughput in items per second."""
        if self.elapsed_ns <= 0:
            return 0.0
        basis = self.items_in if self.items_in > 0 else self.items_out
        return basis / (self.elapsed_ns / 1_000_000_000.0)


@dataclass(slots=True, frozen=True)
class PipelineReport:
    """Aggregated telemetry returned after a full pipeline execution."""

    source_metrics: StageMetrics
    stage_metrics: tuple[StageMetrics, ...]
    sink_metrics: StageMetrics
    total_elapsed_ns: int

    @property
    def total_elapsed_ms(self) -> float:
        """Return end-to-end wall-clock execution time in milliseconds."""
        return self.total_elapsed_ns / 1_000_000.0

    @property
    def items_emitted_by_source(self) -> int:
        """Return total items yielded by the pipeline source."""
        return self.source_metrics.items_out

    @property
    def items_consumed_by_sink(self) -> int:
        """Return total items delivered to the terminal sink."""
        return self.sink_metrics.items_in


@dataclass(slots=True)
class _MetricsAccumulator:
    """Mutable per-component counter used internally during pipeline execution."""

    name: str
    items_in: int = 0
    items_out: int = 0
    elapsed_ns: int = 0

    def freeze(self) -> StageMetrics:
        """Convert accumulated counters into an immutable StageMetrics record."""
        return StageMetrics(
            name=self.name,
            items_in=self.items_in,
            items_out=self.items_out,
            elapsed_ns=self.elapsed_ns,
        )


class Source(ABC, Generic[OutT]):
    """Abstract stream origin yielding items lazily into downstream stages or a sink."""

    @property
    def name(self) -> str:
        """Return display name of the source for pipeline telemetry."""
        return self.__class__.__name__

    @abstractmethod
    def read(self) -> Iterator[OutT]:
        """Yield items lazily from the underlying input resource."""

    def close(self) -> None:
        """Release any open input descriptors when pipeline execution finishes."""

    @overload
    def __or__(self, other: Stage[OutT, NextT]) -> BoundStream[NextT]: ...

    @overload
    def __or__(self, other: StageChain[OutT, NextT]) -> BoundStream[NextT]: ...

    @overload
    def __or__(self, other: Sink[OutT]) -> Pipeline: ...

    def __or__(self, other: Any) -> BoundStream[Any] | Pipeline:
        """Bind this source to a downstream stage, stage chain, or terminal sink."""
        if isinstance(other, Stage):
            return BoundStream(self, (other,))
        if isinstance(other, StageChain):
            return BoundStream(self, other.stages)
        if isinstance(other, Sink):
            return Pipeline(self, (), other)
        raise PipelineConfigurationError(
            f"Cannot pipe Source '{self.name}' into unsupported object: {type(other).__name__}"
        )


class Stage(ABC, Generic[InT, OutT]):
    """Abstract filter transforming each input item into zero or more output items."""

    @property
    def name(self) -> str:
        """Return display name of the stage for pipeline telemetry."""
        return self.__class__.__name__

    @abstractmethod
    def process(self, item: InT) -> Iterable[OutT]:
        """Transform a single upstream item and emit zero, one, or multiple output items."""

    def flush(self) -> Iterable[OutT]:
        """Emit any buffered state remaining when the upstream stream reaches EOF."""
        return ()

    @overload
    def __or__(self, other: Stage[OutT, NextT]) -> StageChain[InT, NextT]: ...

    @overload
    def __or__(self, other: StageChain[OutT, NextT]) -> StageChain[InT, NextT]: ...

    def __or__(self, other: Any) -> StageChain[Any, Any]:
        """Compose this stage with another stage or stage chain."""
        if isinstance(other, Stage):
            return StageChain((self, other))
        if isinstance(other, StageChain):
            return StageChain((self, *other.stages))
        raise PipelineConfigurationError(
            f"Cannot pipe Stage '{self.name}' into unsupported object: {type(other).__name__}"
        )


class Sink(ABC, Generic[InT]):
    """Abstract terminal consumer receiving the final output stream of a pipeline."""

    @property
    def name(self) -> str:
        """Return display name of the sink for pipeline telemetry."""
        return self.__class__.__name__

    def open(self) -> None:
        """Initialize output handles or writers before consuming items."""

    @abstractmethod
    def consume(self, item: InT) -> None:
        """Write or process a single terminal item."""

    def close(self) -> None:
        """Flush buffers and release output resources upon completion or failure."""


@dataclass(slots=True, frozen=True)
class StageChain(Generic[InT, OutT]):
    """Reusable ordered sequence of two or more composed filter stages."""

    stages: tuple[Stage[Any, Any], ...]

    def __post_init__(self) -> None:
        if not self.stages:
            raise PipelineConfigurationError("StageChain must contain at least one Stage.")

    @overload
    def __or__(self, other: Stage[OutT, NextT]) -> StageChain[InT, NextT]: ...

    @overload
    def __or__(self, other: StageChain[OutT, NextT]) -> StageChain[InT, NextT]: ...

    def __or__(self, other: Any) -> StageChain[Any, Any]:
        """Append another stage or stage chain to this chain."""
        if isinstance(other, Stage):
            return StageChain((*self.stages, other))
        if isinstance(other, StageChain):
            return StageChain((*self.stages, *other.stages))
        raise PipelineConfigurationError(
            f"Cannot pipe StageChain into unsupported object: {type(other).__name__}"
        )


@dataclass(slots=True, frozen=True)
class BoundStream(Generic[OutT]):
    """Intermediate composition of a source with zero or more stages awaiting a sink."""

    source: Source[Any]
    stages: tuple[Stage[Any, Any], ...]

    @overload
    def __or__(self, other: Stage[OutT, NextT]) -> BoundStream[NextT]: ...

    @overload
    def __or__(self, other: StageChain[OutT, NextT]) -> BoundStream[NextT]: ...

    @overload
    def __or__(self, other: Sink[OutT]) -> Pipeline: ...

    def __or__(self, other: Any) -> BoundStream[Any] | Pipeline:
        """Attach an additional stage, stage chain, or terminal sink to this bound stream."""
        if isinstance(other, Stage):
            return BoundStream(self.source, (*self.stages, other))
        if isinstance(other, StageChain):
            return BoundStream(self.source, (*self.stages, *other.stages))
        if isinstance(other, Sink):
            return Pipeline(self.source, self.stages, other)
        raise PipelineConfigurationError(
            f"Cannot pipe BoundStream into unsupported object: {type(other).__name__}"
        )


def _instrument_source(source: Source[Any], acc: _MetricsAccumulator) -> Iterator[Any]:
    """Wrap a source iterator to measure item count and exclusive read execution time."""
    t0 = time.perf_counter_ns()
    it = iter(source.read())
    acc.elapsed_ns += time.perf_counter_ns() - t0

    while True:
        t0 = time.perf_counter_ns()
        try:
            item = next(it)
        except StopIteration:
            acc.elapsed_ns += time.perf_counter_ns() - t0
            break
        acc.elapsed_ns += time.perf_counter_ns() - t0
        acc.items_out += 1
        yield item


def _instrument_stage(
    stage: Stage[Any, Any],
    upstream: Iterable[Any],
    acc: _MetricsAccumulator,
) -> Iterator[Any]:
    """Wrap a stage in a pull-based generator with cascading EOF flush and exclusive timing."""
    for item in upstream:
        acc.items_in += 1
        t0 = time.perf_counter_ns()
        it = iter(stage.process(item))
        acc.elapsed_ns += time.perf_counter_ns() - t0

        while True:
            t0 = time.perf_counter_ns()
            try:
                out = next(it)
            except StopIteration:
                acc.elapsed_ns += time.perf_counter_ns() - t0
                break
            acc.elapsed_ns += time.perf_counter_ns() - t0
            acc.items_out += 1
            yield out

    t0 = time.perf_counter_ns()
    flush_it = iter(stage.flush())
    acc.elapsed_ns += time.perf_counter_ns() - t0

    while True:
        t0 = time.perf_counter_ns()
        try:
            out = next(flush_it)
        except StopIteration:
            acc.elapsed_ns += time.perf_counter_ns() - t0
            break
        acc.elapsed_ns += time.perf_counter_ns() - t0
        acc.items_out += 1
        yield out


@dataclass(slots=True, frozen=True)
class Pipeline:
    """Executable end-to-end streaming pipeline connecting a source, stages, and a sink."""

    source: Source[Any]
    stages: tuple[Stage[Any, Any], ...]
    sink: Sink[Any]

    def run(self) -> PipelineReport:
        """Drive all items from source through stages and cascading flushes into the sink."""
        wall_start = time.perf_counter_ns()
        source_acc = _MetricsAccumulator(name=self.source.name)
        stage_accs = tuple(_MetricsAccumulator(name=stage.name) for stage in self.stages)
        sink_acc = _MetricsAccumulator(name=self.sink.name)

        sink_opened = False
        try:
            t0 = time.perf_counter_ns()
            self.sink.open()
            sink_acc.elapsed_ns += time.perf_counter_ns() - t0
            sink_opened = True

            stream: Iterable[Any] = _instrument_source(self.source, source_acc)
            for stage, acc in zip(self.stages, stage_accs, strict=True):
                stream = _instrument_stage(stage, stream, acc)

            for terminal_item in stream:
                sink_acc.items_in += 1
                t0 = time.perf_counter_ns()
                self.sink.consume(terminal_item)
                sink_acc.elapsed_ns += time.perf_counter_ns() - t0
        finally:
            try:
                if sink_opened:
                    t0 = time.perf_counter_ns()
                    self.sink.close()
                    sink_acc.elapsed_ns += time.perf_counter_ns() - t0
            finally:
                self.source.close()

        total_elapsed_ns = time.perf_counter_ns() - wall_start
        return PipelineReport(
            source_metrics=source_acc.freeze(),
            stage_metrics=tuple(acc.freeze() for acc in stage_accs),
            sink_metrics=sink_acc.freeze(),
            total_elapsed_ns=total_elapsed_ns,
        )
