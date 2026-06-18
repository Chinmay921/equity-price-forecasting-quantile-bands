"""Walk-forward window generator."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd


@dataclass
class WalkWindow:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    forecast_end: pd.Timestamp
    as_of: pd.Timestamp


class WalkForwardWalker:
    def __init__(
        self,
        dates: pd.DatetimeIndex,
        *,
        context_length: int = 252,
        step_days: int = 5,
        horizon: int = 10,
    ) -> None:
        self.dates = dates.sort_values()
        self.context_length = context_length
        self.step_days = step_days
        self.horizon = horizon

    def windows(self) -> Iterator[WalkWindow]:
        i = self.context_length
        while i + self.horizon < len(self.dates):
            train_end = self.dates[i]
            as_of = train_end
            forecast_end = self.dates[min(i + self.horizon, len(self.dates) - 1)]
            train_start = self.dates[max(0, i - self.context_length)]
            yield WalkWindow(train_start, train_end, forecast_end, as_of)
            i += self.step_days
