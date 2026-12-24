"""Orthogonal puzzle registry allowing zero-rewrite hybridization (K6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

PUZZLE_CATEGORIES: tuple[str, ...] = (
    "representations",
    "generators",
    "symmetry_operators",
    "chaos_pruners",
    "thermodynamics",
    "kinetics",
    "pu_scorers",
    "surrogates",
    "optimizers",
    "mlip_adapters",
    "anti_gaming",
    "governors",
)


class PuzzleRegistry:
    """Typed orthogonal registry for CRYSTALIS mathematical puzzles."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {cat: {} for cat in PUZZLE_CATEGORIES}

    def register(self, category: str, name: str) -> Callable[[Any], Any]:
        if category not in self._store:
            raise KeyError(f"Unknown puzzle category: {category}")

        def _decorator(obj: Any) -> Any:
            self._store[category][name] = obj
            return obj

        return _decorator

    def register_instance(self, category: str, name: str, obj: Any) -> None:
        if category not in self._store:
            raise KeyError(f"Unknown puzzle category: {category}")
        self._store[category][name] = obj

    def get(self, category: str, name: str) -> Any:
        if category not in self._store or name not in self._store[category]:
            raise KeyError(f"Puzzle '{category}/{name}' not registered.")
        return self._store[category][name]

    def list_category(self, category: str) -> list[str]:
        if category not in self._store:
            raise KeyError(f"Unknown puzzle category: {category}")
        return sorted(self._store[category].keys())

    def snapshot(self) -> dict[str, list[str]]:
        return {cat: sorted(items.keys()) for cat, items in self._store.items()}


PUZZLE_REGISTRY = PuzzleRegistry()
