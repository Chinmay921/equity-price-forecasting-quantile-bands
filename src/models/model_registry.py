"""Model checkpoint paths per market (inference cache metadata)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ModelRegistry:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.cache_dir / "registry.json"
        self._index: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self._index_path.exists():
            with self._index_path.open() as f:
                return json.load(f)
        return {"runs": []}

    def register_run(self, market: str, as_of: str, meta: dict[str, Any]) -> None:
        self._index["runs"].append({"market": market, "as_of": as_of, **meta})
        with self._index_path.open("w") as f:
            json.dump(self._index, f, indent=2)

    def path_for(self, market: str, as_of: str, ticker: str) -> Path:
        return self.cache_dir / market / as_of / f"{ticker.replace('.', '_')}.json"
