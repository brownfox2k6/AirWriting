"""M1 (Dwell-Velocity) interaction mechanism: implicit pen-down and pen-up (State 1 <-> State 2).

Pure Python with zero PyQt6 dependencies so the state machine runs and tests headlessly.
"""

from __future__ import annotations

import math

from airwriting.config import AppConfig, M1DwellConfig
from airwriting.core.tracking import TrackingResult, TrackingState
from airwriting.interaction.state_machine import (
    InteractionSnapshot,
    InteractionState,
    StrokeCanvasBuffer,
)

_FLOAT_EPSILON = 1e-9


def _is_finite_number(value: float) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _extract_dwell_config(config: AppConfig | M1DwellConfig) -> M1DwellConfig:
    dwell = config.m1_dwell if isinstance(config, AppConfig) else config
    if (
        not _is_finite_number(dwell.dwell_start_s)
        or not _is_finite_number(dwell.dwell_end_s)
        or not _is_finite_number(dwell.dwell_radius)
        or dwell.dwell_start_s <= 0.0
        or dwell.dwell_end_s <= 0.0
        or dwell.dwell_radius <= 0.0
    ):
        raise ValueError(f"Invalid M1DwellConfig thresholds: {dwell}")
    return dwell


class M1DwellMechanism:
    """Implicit pen-down/pen-up air-writing mechanism driven by fingertip dwell radius & time.

    Uses a dwell anchor point ``dwell_anchor = (x, y)`` in ROI-normalized coordinates:
    - While idle (``HOVER`` / ``WAITING_NEXT_STROKE``), holding within ``dwell_radius`` for
      ``dwell_start_s`` charges ``DWELL_START`` (``progress`` 0.0 -> 1.0) and enters ``INKING``
      starting at ``dwell_anchor``.
    - While ``INKING``, moving beyond ``dwell_radius`` appends stroke points and resets the
      dwell anchor; pausing within ``dwell_radius`` for ``dwell_end_s`` charges ``DWELL_END``
      (``progress`` 0.0 -> 1.0) without appending trailing clump points, then finalizes the
      stroke and transitions to ``WAITING_NEXT_STROKE``.
    """

    def __init__(
        self,
        config: AppConfig | M1DwellConfig,
        *,
        buffer: StrokeCanvasBuffer | None = None,
    ) -> None:
        self._dwell_config: M1DwellConfig = _extract_dwell_config(config)
        self._buffer: StrokeCanvasBuffer = buffer if buffer is not None else StrokeCanvasBuffer()
        self._inking: bool = False
        self._dwell_anchor: tuple[float, float] | None = None
        self._dwell_started_at: float | None = None
        self._awaiting_rearm_exit: bool = False

    @property
    def name(self) -> str:
        """Stable identifier of the M1 dwell-velocity mechanism."""
        return "M1_dwell"

    @property
    def dwell_config(self) -> M1DwellConfig:
        """Active M1 dwell thresholds (supports hot-swapping via ``update_config``)."""
        return self._dwell_config

    @property
    def dwell_anchor(self) -> tuple[float, float] | None:
        """Current ROI-normalized dwell anchor point, or ``None`` when reset."""
        return self._dwell_anchor

    def update_config(self, config: AppConfig | M1DwellConfig) -> None:
        """Hot-update M1 dwell thresholds without discarding accumulated strokes."""
        self._dwell_config = _extract_dwell_config(config)

    def _reset_transient_state(self, *, finish_active: bool = False) -> None:
        if finish_active and self._inking:
            self._buffer.finish_stroke()
        self._inking = False
        self._dwell_anchor = None
        self._dwell_started_at = None
        self._awaiting_rearm_exit = False

    def _idle_state(self) -> InteractionState:
        return (
            InteractionState.WAITING_NEXT_STROKE
            if self._buffer.has_strokes
            else InteractionState.HOVER
        )

    def _snapshot(
        self,
        state: InteractionState,
        cursor_roi: tuple[float, float] | None,
        *,
        progress: float = 0.0,
    ) -> InteractionSnapshot:
        return InteractionSnapshot(
            state=state,
            mechanism_name=self.name,
            completed_strokes=self._buffer.completed_strokes,
            active_stroke=self._buffer.active_stroke,
            cursor_roi=cursor_roi,
            progress=progress,
            committed_sample=None,
        )

    def update(
        self,
        tracking: TrackingResult,
        *,
        timestamp_s: float,
        suppress_ink: bool = False,
    ) -> InteractionSnapshot:
        """Advance the M1 dwell state machine by one frame."""
        if (
            tracking.state is TrackingState.OUT_OF_RANGE
            or tracking.roi_point is None
            or not _is_finite_number(timestamp_s)
        ):
            self._reset_transient_state(finish_active=True)
            return self._snapshot(InteractionState.OUT_OF_RANGE, cursor_roi=None, progress=0.0)

        rx, ry = tracking.roi_point
        if not (_is_finite_number(rx) and _is_finite_number(ry)):
            self._reset_transient_state(finish_active=True)
            return self._snapshot(InteractionState.OUT_OF_RANGE, cursor_roi=None, progress=0.0)

        cursor = (rx, ry)

        if suppress_ink:
            self._reset_transient_state(finish_active=True)
            return self._snapshot(self._idle_state(), cursor_roi=cursor, progress=0.0)

        cfg = self._dwell_config

        if self._inking:
            return self._update_inking(rx, ry, timestamp_s, cfg)

        return self._update_idle(rx, ry, timestamp_s, cfg)

    def _update_idle(
        self,
        rx: float,
        ry: float,
        timestamp_s: float,
        cfg: M1DwellConfig,
    ) -> InteractionSnapshot:
        cursor = (rx, ry)

        if self._dwell_anchor is None or self._dwell_started_at is None:
            self._dwell_anchor = cursor
            self._dwell_started_at = timestamp_s
            return self._snapshot(self._idle_state(), cursor_roi=cursor, progress=0.0)

        ax, ay = self._dwell_anchor
        distance = math.hypot(rx - ax, ry - ay)

        if distance > cfg.dwell_radius:
            self._dwell_anchor = cursor
            self._dwell_started_at = timestamp_s
            self._awaiting_rearm_exit = False
            return self._snapshot(self._idle_state(), cursor_roi=cursor, progress=0.0)

        if self._awaiting_rearm_exit:
            return self._snapshot(self._idle_state(), cursor_roi=cursor, progress=0.0)

        elapsed = max(0.0, timestamp_s - self._dwell_started_at)
        if elapsed <= 0.0:
            return self._snapshot(self._idle_state(), cursor_roi=cursor, progress=0.0)

        progress = min(1.0, elapsed / cfg.dwell_start_s)
        if elapsed + _FLOAT_EPSILON >= cfg.dwell_start_s:
            if self._buffer.start_stroke(ax, ay, timestamp_s):
                self._inking = True
                self._dwell_anchor = cursor
                self._dwell_started_at = timestamp_s
                return self._snapshot(InteractionState.INKING, cursor_roi=cursor, progress=0.0)
            self._reset_transient_state()
            return self._snapshot(self._idle_state(), cursor_roi=cursor, progress=0.0)

        return self._snapshot(InteractionState.DWELL_START, cursor_roi=cursor, progress=progress)

    def _update_inking(
        self,
        rx: float,
        ry: float,
        timestamp_s: float,
        cfg: M1DwellConfig,
    ) -> InteractionSnapshot:
        cursor = (rx, ry)

        if self._dwell_anchor is None or self._dwell_started_at is None:
            self._dwell_anchor = cursor
            self._dwell_started_at = timestamp_s
            self._buffer.append_point(rx, ry, timestamp_s)
            return self._snapshot(InteractionState.INKING, cursor_roi=cursor, progress=0.0)

        ax, ay = self._dwell_anchor
        distance = math.hypot(rx - ax, ry - ay)

        if distance > cfg.dwell_radius:
            self._buffer.append_point(rx, ry, timestamp_s)
            self._dwell_anchor = cursor
            self._dwell_started_at = timestamp_s
            return self._snapshot(InteractionState.INKING, cursor_roi=cursor, progress=0.0)

        elapsed = max(0.0, timestamp_s - self._dwell_started_at)
        if elapsed <= 0.0:
            return self._snapshot(InteractionState.INKING, cursor_roi=cursor, progress=0.0)

        progress = min(1.0, elapsed / cfg.dwell_end_s)
        if elapsed + _FLOAT_EPSILON >= cfg.dwell_end_s:
            self._buffer.finish_stroke()
            self._inking = False
            self._dwell_anchor = cursor
            self._dwell_started_at = timestamp_s
            self._awaiting_rearm_exit = True
            return self._snapshot(self._idle_state(), cursor_roi=cursor, progress=0.0)

        return self._snapshot(InteractionState.DWELL_END, cursor_roi=cursor, progress=progress)

    def undo_last_stroke(self) -> bool:
        """Cancel an in-progress stroke or remove the most recent completed stroke."""
        removed = self._buffer.undo_last_stroke()
        self._reset_transient_state()
        return removed

    def clear(self) -> None:
        """Clear all accumulated strokes and transient dwell timers."""
        self._buffer.clear()
        self._reset_transient_state()

    def reset(self) -> None:
        """Reset all transient state, timers, and strokes to initial state."""
        self.clear()
