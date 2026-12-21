from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Generic, TypeVar

from tls_sentinel.engine.pipeline import Sink, Source

T = TypeVar("T")


class MemorySource(Source[T], Generic[T]):
    def __init__(self, items: Iterable[T]) -> None:
        self._items = list(items)
        self.closed = False

    def read(self) -> Iterator[T]:
        yield from self._items

    def close(self) -> None:
        self.closed = True


class ListSink(Sink[T], Generic[T]):
    def __init__(self) -> None:
        self.items: list[T] = []
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def consume(self, item: T) -> None:
        if not self.opened or self.closed:
            raise RuntimeError("ListSink.consume() called outside active open/close lifecycle.")
        self.items.append(item)

    def close(self) -> None:
        self.closed = True
