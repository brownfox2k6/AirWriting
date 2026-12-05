"""Shared prediction types and recognizer protocol for character recognition."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from airwriting.core.trajectory import CharacterSample


@dataclass(frozen=True)
class Prediction:
    """Single ranked recognition hypothesis with confidence normalized to ``0.0..100.0``."""

    label: str
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("Prediction.label must be a non-empty string")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not (0.0 <= float(self.confidence) <= 100.0)
        ):
            raise ValueError(
                f"Prediction.confidence must be finite and in [0.0, 100.0], got {self.confidence!r}"
            )


@runtime_checkable
class Recognizer(Protocol):
    """Protocol implemented by all character recognizers (e.g., $P and MobileNetV3)."""

    def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
        """Return up to ``k`` distinct predicted labels sorted by descending confidence."""
        ...
