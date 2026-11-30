"""Shared Buxton 3-state + Commit interaction state machine seam and stroke buffer.

This module is intentionally pure Python with zero PyQt6 dependencies so that all
interaction mechanisms (M1, M2, M3) and buffer logic can be tested headlessly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from airwriting.config import AppConfig
from airwriting.core.tracking import TrackingResult
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint, validate_sample


class InteractionState(StrEnum):
    """Unified Buxton 3-state + Commit interaction states shared by M1, M2, and M3."""

    OUT_OF_RANGE = "out_of_range"
    HOVER = "hover"
    DWELL_START = "dwell_start"
    INKING = "inking"
    DWELL_END = "dwell_end"
    WAITING_NEXT_STROKE = "waiting_next_stroke"
    COMMIT_HOLD = "commit_hold"
    COMMITTED = "committed"


@dataclass(frozen=True)
class InteractionSnapshot:
    """Immutable per-frame state emitted by an InteractionMechanism for UI rendering."""

    state: InteractionState
    mechanism_name: str
    completed_strokes: tuple[Stroke, ...]
    active_stroke: tuple[TrajectoryPoint, ...]
    cursor_roi: tuple[float, float] | None
    progress: float = 0.0
    committed_sample: CharacterSample | None = None


class InteractionMechanism(Protocol):
    """Hot-swappable interaction mechanism seam consumed by the UI and experiment runner."""

    @property
    def name(self) -> str:
        """Stable identifier of the interaction mechanism (e.g., ``M1_dwell``)."""

    def update(
        self,
        tracking: TrackingResult,
        *,
        timestamp_s: float,
        suppress_ink: bool = False,
    ) -> InteractionSnapshot:
        """Advance the state machine by one frame and return the updated snapshot."""

    def undo_last_stroke(self) -> bool:
        """Cancel an in-progress stroke or remove the most recent completed stroke."""

    def clear(self) -> None:
        """Clear all accumulated strokes while keeping mechanism configuration."""

    def reset(self) -> None:
        """Reset all transient state, timers, and strokes to initial state."""


def _is_valid_number(value: float) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _clamp_roi(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


class StrokeCanvasBuffer:
    """Accumulates ROI-normalized multi-stroke trajectories and builds validated samples."""

    def __init__(self) -> None:
        self._completed: list[Stroke] = []
        self._active: list[TrajectoryPoint] = []

    @property
    def completed_strokes(self) -> tuple[Stroke, ...]:
        """Immutable tuple of completed pen-down strokes."""
        return tuple(self._completed)

    @property
    def active_stroke(self) -> tuple[TrajectoryPoint, ...]:
        """Immutable tuple of points in the currently active stroke."""
        return tuple(self._active)

    @property
    def has_strokes(self) -> bool:
        """Return True if at least one completed stroke is buffered."""
        return bool(self._completed)

    @property
    def has_active_stroke(self) -> bool:
        """Return True if a stroke is currently being recorded."""
        return bool(self._active)

    @property
    def is_empty(self) -> bool:
        """Return True when neither completed nor active strokes exist."""
        return not self._completed and not self._active

    def _last_timestamp(self) -> float | None:
        if self._active:
            return self._active[-1].t
        if self._completed:
            return self._completed[-1].points[-1].t
        return None

    def _make_point(self, x: float, y: float, timestamp_s: float) -> TrajectoryPoint | None:
        if not (_is_valid_number(x) and _is_valid_number(y) and _is_valid_number(timestamp_s)):
            return None
        last_t = self._last_timestamp()
        monotonic_t = float(timestamp_s) if last_t is None else max(float(timestamp_s), last_t)
        return TrajectoryPoint(x=_clamp_roi(x), y=_clamp_roi(y), t=monotonic_t)

    def start_stroke(
        self,
        x: float,
        y: float,
        timestamp_s: float,
        *,
        suppress_ink: bool = False,
    ) -> bool:
        """Begin a new stroke at ROI-normalized ``(x, y)``.

        If an active stroke is already open, it is finalized first. Returns False when
        ``suppress_ink`` is True or coordinates/timestamp are non-finite.
        """
        if suppress_ink:
            return False
        if self._active:
            self.finish_stroke()
        point = self._make_point(x, y, timestamp_s)
        if point is None:
            return False
        self._active = [point]
        return True

    def append_point(
        self,
        x: float,
        y: float,
        timestamp_s: float,
        *,
        suppress_ink: bool = False,
    ) -> bool:
        """Append an ROI-normalized point to the active stroke.

        Returns False if no stroke is active, ``suppress_ink`` is True, or inputs are non-finite.
        """
        if suppress_ink or not self._active:
            return False
        point = self._make_point(x, y, timestamp_s)
        if point is None:
            return False
        self._active.append(point)
        return True

    def finish_stroke(self) -> Stroke | None:
        """Finalize the active stroke if it has at least 2 points; otherwise discard it."""
        if len(self._active) < 2:
            self._active.clear()
            return None
        stroke = Stroke(points=tuple(self._active))
        self._completed.append(stroke)
        self._active.clear()
        return stroke

    def undo_last_stroke(self) -> bool:
        """Cancel the active stroke if present, otherwise pop the last completed stroke."""
        if self._active:
            self._active.clear()
            return True
        if self._completed:
            self._completed.pop()
            return True
        return False

    def clear(self) -> None:
        """Remove all completed and active strokes."""
        self._completed.clear()
        self._active.clear()

    def build_sample(
        self,
        *,
        mechanism: str,
        label: str = "0",
        writer_id: str = "live",
        roi_size: tuple[int, int] = (1, 1),
        timestamp_iso: str = "",
        notes: str = "",
        config: AppConfig | None = None,
    ) -> CharacterSample | None:
        """Build and validate a ``CharacterSample`` from completed strokes.

        Timestamps are rebased so the first point starts at ``t = 0.0`` while preserving
        exact inter-stroke pen-up time gaps. Returns ``None`` if no completed strokes exist.
        """
        if not self._completed:
            return None
        t0 = self._completed[0].points[0].t
        rebased_strokes = tuple(
            Stroke(
                points=tuple(
                    TrajectoryPoint(x=pt.x, y=pt.y, t=max(0.0, pt.t - t0)) for pt in stroke.points
                )
            )
            for stroke in self._completed
        )
        sample = CharacterSample(
            label=label,
            writer_id=writer_id,
            mechanism=mechanism,
            roi_size=roi_size,
            strokes=rebased_strokes,
            timestamp_iso=timestamp_iso,
            notes=notes,
        )
        validate_sample(sample, config=config)
        return sample

    def commit(
        self,
        *,
        mechanism: str,
        label: str = "0",
        writer_id: str = "live",
        roi_size: tuple[int, int] = (1, 1),
        timestamp_iso: str = "",
        notes: str = "",
        config: AppConfig | None = None,
    ) -> CharacterSample | None:
        """Finalize any active stroke, build/validate the sample, and clear the buffer."""
        self.finish_stroke()
        sample = self.build_sample(
            mechanism=mechanism,
            label=label,
            writer_id=writer_id,
            roi_size=roi_size,
            timestamp_iso=timestamp_iso,
            notes=notes,
            config=config,
        )
        self.clear()
        return sample
