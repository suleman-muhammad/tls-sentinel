from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Generic, TypeVar

from tls_sentinel.engine.pipeline import Sink, Source

T = TypeVar("T")


class MemorySource(Source[T], Generic[T]):
    """In-memory test source yielding a fixed sequence of items."""

    def __init__(self, items: Iterable[T]) -> None:
        self._items = list(items)
        self.closed = False

    def read(self) -> Iterator[T]:
        """Yield stored items in insertion order."""
        yield from self._items

    def close(self) -> None:
        """Record that the source lifecycle was closed."""
        self.closed = True


class ListSink(Sink[T], Generic[T]):
    """In-memory test sink collecting consumed items into a list."""

    def __init__(self) -> None:
        self.items: list[T] = []
        self.opened = False
        self.closed = False

    def open(self) -> None:
        """Mark the sink open for consumption."""
        self.opened = True

    def consume(self, item: T) -> None:
        """Append an item while verifying active open/close lifecycle bounds."""
        if not self.opened or self.closed:
            raise RuntimeError("ListSink.consume() called outside active open/close lifecycle.")
        self.items.append(item)

    def close(self) -> None:
        """Mark the sink closed."""
        self.closed = True
