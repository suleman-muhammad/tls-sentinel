from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class SummaryStats:
    """Immutable snapshot of online count, min, max, mean, and population standard deviation."""

    count: int = 0
    min_val: float = 0.0
    max_val: float = 0.0
    mean: float = 0.0
    std: float = 0.0


@dataclass(slots=True)
class WelfordAccumulator:
    """Single-pass O(1) memory accumulator for online min, max, mean, and standard deviation."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_val: float = 0.0
    max_val: float = 0.0

    def update(self, val: float) -> None:
        """Incorporate one observation using Welford's numerically stable recurrence."""
        if self.count == 0:
            self.min_val = val
            self.max_val = val
        else:
            if val < self.min_val:
                self.min_val = val
            if val > self.max_val:
                self.max_val = val

        self.count += 1
        delta = val - self.mean
        self.mean += delta / self.count
        delta2 = val - self.mean
        self.m2 += delta * delta2

    def snapshot(self) -> SummaryStats:
        """Return an immutable `SummaryStats` summary with zero-safe empty defaults."""
        if self.count == 0:
            return SummaryStats()

        variance = max(0.0, self.m2 / self.count) if self.count > 1 else 0.0
        return SummaryStats(
            count=self.count,
            min_val=self.min_val,
            max_val=self.max_val,
            mean=self.mean,
            std=math.sqrt(variance),
        )
