"""Pure-Python virtual Dwell button regions, hit-testing, latch timers, and output text buffer.

This module intentionally has zero PyQt6 dependencies so dwell hit-testing, progress
charging, one-shot latching, and ``suppress_ink`` zones can be unit-tested deterministically.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

_FLOAT_EPSILON = 1e-9


def _is_finite_number(value: float) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


class DwellButtonId(StrEnum):
    """Canonical identifiers for the touchless Demo Mode top-edge dwell buttons."""

    UNDO = "undo"
    CLEAR = "clear"
    COPY = "copy"


@dataclass(frozen=True)
class DwellButtonRegion:
    """ROI-normalized rectangular hit region for one virtual touchless dwell button."""

    button_id: str
    label: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        if not self.button_id.strip():
            raise ValueError("button_id must be a non-empty string")
        if not self.label.strip():
            raise ValueError("label must be a non-empty string")
        coords = (self.x_min, self.y_min, self.x_max, self.y_max)
        if not all(_is_finite_number(v) for v in coords):
            raise ValueError(f"Button coordinates must be finite: {coords}")
        if not (0.0 <= self.x_min < self.x_max <= 1.0 and 0.0 <= self.y_min < self.y_max <= 1.0):
            raise ValueError(f"Invalid ROI button bounds: {coords}")

    def contains(self, x: float, y: float) -> bool:
        """Return True if ROI-normalized ``(x, y)`` lies within this button."""
        if not (_is_finite_number(x) and _is_finite_number(y)):
            return False
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max


def default_dwell_buttons() -> tuple[DwellButtonRegion, ...]:
    """Return the default 3 top-edge Demo Mode dwell buttons (Undo, Clear, Copy)."""
    return (
        DwellButtonRegion(
            button_id=DwellButtonId.UNDO,
            label="Undo 1 nét",
            x_min=0.04,
            y_min=0.02,
            x_max=0.32,
            y_max=0.13,
        ),
        DwellButtonRegion(
            button_id=DwellButtonId.CLEAR,
            label="Clear chữ",
            x_min=0.36,
            y_min=0.02,
            x_max=0.64,
            y_max=0.13,
        ),
        DwellButtonRegion(
            button_id=DwellButtonId.COPY,
            label="Copy chuỗi",
            x_min=0.68,
            y_min=0.02,
            x_max=0.96,
            y_max=0.13,
        ),
    )


@dataclass(frozen=True)
class DwellButtonState:
    """Immutable per-frame dwell button snapshot emitted for UI rendering and ink gating."""

    regions: tuple[DwellButtonRegion, ...]
    hovered_id: str | None = None
    progress: float = 0.0
    triggered_id: str | None = None
    latched_id: str | None = None
    suppress_ink: bool = False


class DwellButtonController:
    """Tracks fingertip hover, dwell progress (0.0-1.0), one-shot latch, and ``suppress_ink``."""

    def __init__(
        self,
        regions: Sequence[DwellButtonRegion] | None = None,
        *,
        dwell_duration_s: float = 0.5,
        cooldown_s: float = 0.25,
        button_zone_y_max: float | None = None,
    ) -> None:
        if not _is_finite_number(dwell_duration_s) or dwell_duration_s <= 0.0:
            raise ValueError(f"dwell_duration_s must be positive, got {dwell_duration_s}")
        if not _is_finite_number(cooldown_s) or cooldown_s < 0.0:
            raise ValueError(f"cooldown_s must be non-negative, got {cooldown_s}")

        resolved = default_dwell_buttons() if regions is None else tuple(regions)
        if not resolved:
            raise ValueError("DwellButtonController requires at least one DwellButtonRegion")
        ids = [r.button_id for r in resolved]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate button_id values: {ids}")

        if button_zone_y_max is None:
            zone_y = min(1.0, max(r.y_max for r in resolved) + 0.02)
        else:
            if not _is_finite_number(button_zone_y_max) or not (0.0 < button_zone_y_max <= 1.0):
                raise ValueError(f"button_zone_y_max must be in (0, 1], got {button_zone_y_max}")
            zone_y = float(button_zone_y_max)

        self._regions: tuple[DwellButtonRegion, ...] = resolved
        self._dwell_duration_s: float = float(dwell_duration_s)
        self._cooldown_s: float = float(cooldown_s)
        self._button_zone_y_max: float = zone_y

        self._active_id: str | None = None
        self._entered_at: float | None = None
        self._latched_id: str | None = None
        self._last_triggered_at: float | None = None

    @property
    def regions(self) -> tuple[DwellButtonRegion, ...]:
        """Configured virtual dwell button regions."""
        return self._regions

    @property
    def dwell_duration_s(self) -> float:
        """Hold duration in seconds required to trigger a button."""
        return self._dwell_duration_s

    @property
    def button_zone_y_max(self) -> float:
        """Bottom ROI-normalized y boundary of the top-strip ``suppress_ink`` zone."""
        return self._button_zone_y_max

    def hit_test(self, point: tuple[float, float] | None) -> DwellButtonRegion | None:
        """Return the button containing ROI-normalized ``point``, or ``None``."""
        if point is None:
            return None
        x, y = point
        if not (_is_finite_number(x) and _is_finite_number(y)):
            return None
        for region in self._regions:
            if region.contains(x, y):
                return region
        return None

    def is_point_in_button_zone(self, point: tuple[float, float] | None) -> bool:
        """Return True if ``point`` is inside any button or the top button strip (suppress ink)."""
        if point is None:
            return False
        x, y = point
        if not (_is_finite_number(x) and _is_finite_number(y)):
            return False
        if self.hit_test(point) is not None:
            return True
        return 0.0 <= x <= 1.0 and 0.0 <= y <= self._button_zone_y_max

    def reset(self) -> None:
        """Clear active hover, dwell timer, latch, and cooldown state."""
        self._active_id = None
        self._entered_at = None
        self._latched_id = None
        self._last_triggered_at = None

    def _in_cooldown(self, timestamp_s: float) -> bool:
        return (
            self._cooldown_s > 0.0
            and self._last_triggered_at is not None
            and (timestamp_s - self._last_triggered_at) + _FLOAT_EPSILON < self._cooldown_s
        )

    def _state(
        self,
        *,
        hovered_id: str | None = None,
        progress: float = 0.0,
        triggered_id: str | None = None,
        latched_id: str | None = None,
        suppress_ink: bool = False,
    ) -> DwellButtonState:
        return DwellButtonState(
            regions=self._regions,
            hovered_id=hovered_id,
            progress=progress,
            triggered_id=triggered_id,
            latched_id=latched_id,
            suppress_ink=suppress_ink,
        )

    def update(
        self,
        point: tuple[float, float] | None,
        *,
        timestamp_s: float,
    ) -> DwellButtonState:
        """Advance dwell button state for one frame and emit one-shot triggers."""
        if (
            point is None
            or not _is_finite_number(timestamp_s)
            or not (_is_finite_number(point[0]) and _is_finite_number(point[1]))
        ):
            self._active_id = None
            self._entered_at = None
            self._latched_id = None
            return self._state(suppress_ink=False)

        hit = self.hit_test(point)
        if hit is None:
            self._active_id = None
            self._entered_at = None
            self._latched_id = None
            x, y = point
            in_strip = 0.0 <= x <= 1.0 and 0.0 <= y <= self._button_zone_y_max
            return self._state(suppress_ink=in_strip)

        if hit.button_id == self._latched_id:
            return self._state(
                hovered_id=hit.button_id,
                progress=1.0,
                latched_id=self._latched_id,
                suppress_ink=True,
            )

        if self._in_cooldown(timestamp_s):
            self._active_id = hit.button_id
            self._entered_at = None
            self._latched_id = None
            return self._state(hovered_id=hit.button_id, progress=0.0, suppress_ink=True)

        if hit.button_id != self._active_id or self._entered_at is None:
            self._active_id = hit.button_id
            self._entered_at = timestamp_s
            self._latched_id = None
            return self._state(hovered_id=hit.button_id, progress=0.0, suppress_ink=True)

        elapsed = max(0.0, timestamp_s - self._entered_at)
        if elapsed + _FLOAT_EPSILON >= self._dwell_duration_s:
            self._latched_id = hit.button_id
            self._last_triggered_at = timestamp_s
            return self._state(
                hovered_id=hit.button_id,
                progress=1.0,
                triggered_id=hit.button_id,
                latched_id=hit.button_id,
                suppress_ink=True,
            )

        progress = min(1.0, elapsed / self._dwell_duration_s)
        return self._state(hovered_id=hit.button_id, progress=progress, suppress_ink=True)


class OutputTextBuffer:
    """Mutable committed-character text buffer for Demo Mode output bar & clipboard copy."""

    def __init__(self, initial: str = "") -> None:
        self._chars: list[str] = list(initial)

    @property
    def text(self) -> str:
        """Current accumulated string."""
        return "".join(self._chars)

    @property
    def is_empty(self) -> bool:
        """Return True when no characters are buffered."""
        return not self._chars

    def append(self, value: str) -> None:
        """Append one or more characters to the buffer."""
        if value:
            self._chars.extend(value)

    def backspace(self) -> bool:
        """Remove the last character; return True if a character was removed."""
        if not self._chars:
            return False
        self._chars.pop()
        return True

    def clear(self) -> None:
        """Remove all buffered characters."""
        self._chars.clear()
