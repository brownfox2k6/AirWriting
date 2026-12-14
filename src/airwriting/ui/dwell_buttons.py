"""Pure-Python virtual Dwell button regions, hit-testing, latch timers, and output text buffer.

This module intentionally has zero PyQt6 dependencies so dwell hit-testing, progress
charging, one-shot latching, and ``suppress_ink`` zones can be unit-tested deterministically.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

_FLOAT_EPSILON = 1e-9
DEFAULT_CLEAR_ALL_DWELL_S: float = 0.95


def _is_finite_number(value: float) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


class DwellButtonId(StrEnum):
    """Canonical identifiers for the touchless Demo Mode top-edge dwell buttons."""

    UNDO = "undo"
    BACKSPACE = "backspace"
    CLEAR_ALL = "clear_all"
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
    dwell_duration_s: float | None = None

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
        if self.dwell_duration_s is not None and (
            not _is_finite_number(self.dwell_duration_s) or float(self.dwell_duration_s) <= 0.0
        ):
            raise ValueError(
                f"dwell_duration_s must be positive when set, got {self.dwell_duration_s!r}"
            )

    def contains(self, x: float, y: float) -> bool:
        """Return True if ROI-normalized ``(x, y)`` lies within this button."""
        if not (_is_finite_number(x) and _is_finite_number(y)):
            return False
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max


def default_dwell_buttons() -> tuple[DwellButtonRegion, ...]:
    """Return the default 3 top outer-belt Demo Mode dwell buttons (Undo, Backspace, Clear All)."""
    return (
        DwellButtonRegion(
            button_id=DwellButtonId.UNDO,
            label="↶ Lùi nét",
            x_min=0.15,
            y_min=0.02,
            x_max=0.37,
            y_max=0.13,
        ),
        DwellButtonRegion(
            button_id=DwellButtonId.BACKSPACE,
            label="⌫ Xóa chữ",
            x_min=0.39,
            y_min=0.02,
            x_max=0.61,
            y_max=0.13,
        ),
        DwellButtonRegion(
            button_id=DwellButtonId.CLEAR_ALL,
            label="✕ Xóa mã",
            x_min=0.63,
            y_min=0.02,
            x_max=0.85,
            y_max=0.13,
        ),
    )


def default_demo_dwell_durations() -> dict[str, float]:
    """Return risk-tiered per-button dwell overrides for Demo Mode controls."""
    return {DwellButtonId.CLEAR_ALL: DEFAULT_CLEAR_ALL_DWELL_S}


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
        per_button_durations: Mapping[str, float] | None = None,
        cooldown_s: float = 0.25,
        button_zone_y_min: float = 0.0,
        button_zone_y_max: float | None = None,
    ) -> None:
        if not _is_finite_number(dwell_duration_s) or dwell_duration_s <= 0.0:
            raise ValueError(f"dwell_duration_s must be positive, got {dwell_duration_s}")
        validated_durations: dict[str, float] = {}
        if per_button_durations is not None:
            for btn_id, dur in per_button_durations.items():
                if not _is_finite_number(dur) or float(dur) <= 0.0:
                    raise ValueError(
                        f"per_button_durations[{btn_id!r}] must be positive, got {dur!r}"
                    )
                validated_durations[str(btn_id)] = float(dur)
        if not _is_finite_number(cooldown_s) or cooldown_s < 0.0:
            raise ValueError(f"cooldown_s must be non-negative, got {cooldown_s}")
        if not _is_finite_number(button_zone_y_min) or not (0.0 <= button_zone_y_min < 1.0):
            raise ValueError(f"button_zone_y_min must be in [0, 1), got {button_zone_y_min}")

        resolved = default_dwell_buttons() if regions is None else tuple(regions)
        if not resolved:
            raise ValueError("DwellButtonController requires at least one DwellButtonRegion")
        ids = [r.button_id for r in resolved]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate button_id values: {ids}")

        if button_zone_y_max is None:
            zone_y_max = min(1.0, max(r.y_max for r in resolved) + 0.02)
        else:
            if not _is_finite_number(button_zone_y_max) or not (
                button_zone_y_min < button_zone_y_max <= 1.0
            ):
                raise ValueError(
                    f"button_zone_y_max must be in ({button_zone_y_min}, 1], "
                    f"got {button_zone_y_max}"
                )
            zone_y_max = float(button_zone_y_max)

        self._regions: tuple[DwellButtonRegion, ...] = resolved
        self._dwell_duration_s: float = float(dwell_duration_s)
        self._per_button_durations: dict[str, float] = validated_durations
        self._cooldown_s: float = float(cooldown_s)
        self._button_zone_y_min: float = float(button_zone_y_min)
        self._button_zone_y_max: float = zone_y_max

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
        """Default hold duration in seconds required to trigger a button."""
        return self._dwell_duration_s

    def duration_for(self, button_id: str) -> float:
        """Return the resolved dwell duration in seconds for ``button_id``."""
        if button_id in self._per_button_durations:
            return self._per_button_durations[button_id]
        for region in self._regions:
            if region.button_id == button_id and region.dwell_duration_s is not None:
                return float(region.dwell_duration_s)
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
        return 0.0 <= x <= 1.0 and self._button_zone_y_min <= y <= self._button_zone_y_max

    def reset(self) -> None:
        """Clear active hover, dwell timer, latch, and cooldown state."""
        self._active_id = None
        self._entered_at = None
        self._latched_id = None
        self._last_triggered_at = None

    def set_button_label(self, button_id: str, label: str) -> None:
        """Update the display label for ``button_id`` while preserving its bounds and timer."""
        cleaned = label.strip()
        if not cleaned:
            raise ValueError("label must be a non-empty string")
        updated: list[DwellButtonRegion] = []
        found = False
        for region in self._regions:
            if region.button_id == button_id:
                updated.append(replace(region, label=cleaned))
                found = True
            else:
                updated.append(region)
        if not found:
            raise KeyError(f"Unknown dwell button_id: {button_id!r}")
        self._regions = tuple(updated)

    def current_idle_state(self) -> DwellButtonState:
        """Return an idle snapshot reflecting the current button regions and labels."""
        return self._state(suppress_ink=False)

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
            in_strip = 0.0 <= x <= 1.0 and self._button_zone_y_min <= y <= self._button_zone_y_max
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
        required_s = self.duration_for(hit.button_id)
        if elapsed + _FLOAT_EPSILON >= required_s:
            self._latched_id = hit.button_id
            self._last_triggered_at = timestamp_s
            return self._state(
                hovered_id=hit.button_id,
                progress=1.0,
                triggered_id=hit.button_id,
                latched_id=hit.button_id,
                suppress_ink=True,
            )

        progress = min(1.0, elapsed / required_s)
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

    def replace_last(self, value: str) -> bool:
        """Replace the most recently appended character with ``value`` without changing length."""
        if not self._chars or not value:
            return False
        self._chars[-1] = value
        return True

    def clear(self) -> None:
        """Remove all buffered characters."""
        self._chars.clear()


TOP3_DWELL_SLOTS: tuple[tuple[str, float, float], ...] = (
    ("top1", 0.15, 0.37),
    ("top2", 0.39, 0.61),
    ("top3", 0.63, 0.85),
)
TOP3_DWELL_Y_MIN = 0.87
TOP3_DWELL_Y_MAX = 0.98
TOP3_DWELL_ZONE_Y_MIN = 0.85


@dataclass(frozen=True)
class Top3DwellCandidate:
    """Immutable display entry for one touchless Top-3 candidate card."""

    rank_index: int
    label: str
    confidence: float


@dataclass(frozen=True)
class Top3DwellState:
    """Per-frame touchless Top-3 Dwell card overlay state."""

    button_state: DwellButtonState | None
    candidates: tuple[Top3DwellCandidate, ...] = ()
    selected_index: int | None = None
    low_confidence: bool = False
    triggered_index: int | None = None
    triggered_label: str | None = None
    suppress_ink: bool = False


class Top3DwellController:
    """Touchless bottom-strip Dwell (~0.5s) selector for Top-3 recognition candidates."""

    def __init__(
        self,
        *,
        dwell_duration_s: float = 0.5,
        cooldown_s: float = 0.25,
    ) -> None:
        if not _is_finite_number(dwell_duration_s) or dwell_duration_s <= 0.0:
            raise ValueError(f"dwell_duration_s must be positive, got {dwell_duration_s}")
        if not _is_finite_number(cooldown_s) or cooldown_s < 0.0:
            raise ValueError(f"cooldown_s must be non-negative, got {cooldown_s}")
        self._dwell_duration_s = float(dwell_duration_s)
        self._cooldown_s = float(cooldown_s)
        self._candidates: tuple[Top3DwellCandidate, ...] = ()
        self._selected_index: int | None = None
        self._low_confidence: bool = False
        self._controller: DwellButtonController | None = None
        self._id_to_index: dict[str, int] = {}

    @property
    def is_active(self) -> bool:
        """Return True when Top-3 candidates are currently active for touchless replacement."""
        return self._controller is not None and bool(self._candidates)

    @property
    def candidates(self) -> tuple[Top3DwellCandidate, ...]:
        return self._candidates

    @property
    def selected_index(self) -> int | None:
        return self._selected_index

    def set_candidates(
        self,
        candidates: Sequence[tuple[str, float]],
        *,
        selected_index: int = 0,
        low_confidence: bool = False,
    ) -> Top3DwellState:
        """Activate up to 3 touchless candidate cards at the bottom strip of the Active ROI."""
        trimmed = list(candidates)[: len(TOP3_DWELL_SLOTS)]
        if not trimmed:
            return self.clear()

        entries: list[Top3DwellCandidate] = []
        regions: list[DwellButtonRegion] = []
        id_to_index: dict[str, int] = {}
        for idx, (label, confidence) in enumerate(trimmed):
            slot_id, x_min, x_max = TOP3_DWELL_SLOTS[idx]
            entries.append(Top3DwellCandidate(rank_index=idx, label=label, confidence=confidence))
            regions.append(
                DwellButtonRegion(
                    button_id=slot_id,
                    label=f"{label} · {confidence:.0f}%",
                    x_min=x_min,
                    y_min=TOP3_DWELL_Y_MIN,
                    x_max=x_max,
                    y_max=TOP3_DWELL_Y_MAX,
                )
            )
            id_to_index[slot_id] = idx

        self._candidates = tuple(entries)
        self._selected_index = selected_index if 0 <= selected_index < len(entries) else 0
        self._low_confidence = low_confidence
        self._id_to_index = id_to_index
        self._controller = DwellButtonController(
            regions,
            dwell_duration_s=self._dwell_duration_s,
            cooldown_s=self._cooldown_s,
            button_zone_y_min=TOP3_DWELL_ZONE_Y_MIN,
            button_zone_y_max=1.0,
        )
        return self.current_idle_state()

    def set_selected_index(self, index: int) -> Top3DwellState:
        """Highlight the newly selected Top-K candidate without resetting hover latch."""
        if 0 <= index < len(self._candidates):
            self._selected_index = index
        return self.current_idle_state()

    def set_low_confidence(self, low_confidence: bool) -> Top3DwellState:
        """Update the low-confidence highlight flag when threshold config changes."""
        self._low_confidence = low_confidence
        return self.current_idle_state()

    def clear(self) -> Top3DwellState:
        """Disable Top-3 touchless cards so the bottom ROI strip no longer suppresses ink."""
        self._candidates = ()
        self._selected_index = None
        self._low_confidence = False
        self._controller = None
        self._id_to_index = {}
        return Top3DwellState(button_state=None, suppress_ink=False)

    def current_idle_state(self) -> Top3DwellState:
        """Return a static display snapshot when no pointer update is being processed."""
        if self._controller is None:
            return Top3DwellState(button_state=None, suppress_ink=False)
        return Top3DwellState(
            button_state=DwellButtonState(regions=self._controller.regions),
            candidates=self._candidates,
            selected_index=self._selected_index,
            low_confidence=self._low_confidence,
            suppress_ink=False,
        )

    def is_point_in_button_zone(self, point: tuple[float, float] | None) -> bool:
        """Return True if Top-3 cards are active and ``point`` lies in the bottom card strip."""
        if not self.is_active or point is None:
            return False
        x, y = point
        if not (_is_finite_number(x) and _is_finite_number(y)):
            return False
        return 0.0 <= x <= 1.0 and TOP3_DWELL_ZONE_Y_MIN <= y <= 1.0

    def rank_for_button_id(self, button_id: str) -> int | None:
        """Resolve a clicked/triggered slot id (``top1``..``top3``) to its 0-based rank index."""
        return self._id_to_index.get(button_id)

    def update(
        self,
        point: tuple[float, float] | None,
        *,
        timestamp_s: float,
    ) -> Top3DwellState:
        """Advance touchless Top-3 dwell hover/trigger state for one frame."""
        if self._controller is None:
            return Top3DwellState(button_state=None, suppress_ink=False)

        raw_state = self._controller.update(point, timestamp_s=timestamp_s)
        triggered_idx: int | None = None
        triggered_label: str | None = None
        if raw_state.triggered_id is not None:
            idx = self._id_to_index.get(raw_state.triggered_id)
            if idx is not None and 0 <= idx < len(self._candidates):
                triggered_idx = idx
                triggered_label = self._candidates[idx].label
                self._selected_index = idx

        return Top3DwellState(
            button_state=raw_state,
            candidates=self._candidates,
            selected_index=self._selected_index,
            low_confidence=self._low_confidence,
            triggered_index=triggered_idx,
            triggered_label=triggered_label,
            suppress_ink=raw_state.suppress_ink,
        )
