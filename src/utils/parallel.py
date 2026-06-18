"""Parallel batch helpers for per-ticker forecasting."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar

from joblib import Parallel, delayed

T = TypeVar("T")
R = TypeVar("R")


def parallel_map(
    func: Callable[[T], R],
    items: Iterable[T],
    *,
    n_jobs: int = -1,
    backend: str = "loky",
) -> list[R]:
    """Map *func* over *items* using joblib."""
    return Parallel(n_jobs=n_jobs, backend=backend)(
        delayed(func)(item) for item in items
    )
