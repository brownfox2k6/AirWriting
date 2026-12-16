"""M1 (Dwell-Velocity) interaction mechanism: implicit pen-down and pen-up (State 1 <-> State 2).

Pure Python with zero PyQt6 dependencies so the state machine runs and tests headlessly.
"""

from __future__ import annotations

import math

from airwriting.config import AppConfig, M1DwellConfig
from airwriting.core.tracking import TrackingResult, TrackingState
from airwriting.core.trajectory import CharacterSample
from airwriting.interaction.state_machine import (
    InteractionSnapshot,
    InteractionState,
    StrokeCanvasBuffer,
)

_FLOAT_EPSILON = 1e-9
_DWELL_END_GRACE_S = 0.08


def _is_finite_number(value: float) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _extract_dwell_config(config: AppConfig | M1DwellConfig) -> M1DwellConfig:
    dwell = config.m1_dwell if isinstance(config, AppConfig) else config
    if (
        not _is_finite_number(dwell.dwell_start_s)
        or not _is_finite_number(dwell.dwell_end_s)
        or not _is_finite_number(dwell.dwell_radius)
        or not _is_finite_number(dwell.commit_timeout_s)
        or dwell.dwell_start_s <= 0.0
        or dwell.dwell_end_s <= 0.0
        or dwell.dwell_radius <= 0.0
        or dwell.commit_timeout_s <= 0.0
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
      stroke and enters ``WAITING_NEXT_STROKE``.
    - In ``WAITING_NEXT_STROKE`` (at least one completed stroke exists), ``progress`` counts up
      toward ``commit_timeout_s``. Actively charging ``DWELL_START`` for a subsequent stroke
      takes priority over ``commit_timeout_s`` so slow transitions are never cut short; if the
      user abandons ``DWELL_START`` past the timeout or leaves the Active ROI, accumulated strokes
      are committed immediately.
    """

    def __init__(
        self,
        config: AppConfig | M1DwellConfig,
        *,
        aspect_ratio: float = 1.0,
        buffer: StrokeCanvasBuffer | None = None,
    ) -> None:
        self._app_config: AppConfig | None = config if isinstance(config, AppConfig) else None
        self._dwell_config: M1DwellConfig = _extract_dwell_config(config)
        self._buffer: StrokeCanvasBuffer = buffer if buffer is not None else StrokeCanvasBuffer()
        self._aspect_ratio: float = 1.0
        self.set_aspect_ratio(aspect_ratio)
        self._inking: bool = False
        self._dwell_anchor: tuple[float, float] | None = None
        self._dwell_started_at: float | None = None
        self._awaiting_rearm_exit: bool = False
        self._waiting_since: float | None = None

    @property
    def aspect_ratio(self) -> float:
        """ROI width-to-height ratio used to keep dwell distance physically isotropic."""
        return self._aspect_ratio

    def set_aspect_ratio(self, aspect_ratio: float) -> None:
        """Update ROI width-to-height aspect ratio (`> 0.0`)."""
        if not _is_finite_number(aspect_ratio) or aspect_ratio <= 0.0:
            raise ValueError(f"aspect_ratio must be finite and > 0.0, got {aspect_ratio!r}")
        self._aspect_ratio = float(aspect_ratio)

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
        if isinstance(config, AppConfig):
            self._app_config = config
        self._dwell_config = _extract_dwell_config(config)

    def _reset_transient_state(
        self, *, finish_active: bool = False, clear_waiting: bool = False
    ) -> None:
        if finish_active and self._inking:
            self._buffer.finish_stroke()
        self._inking = False
        self._dwell_anchor = None
        self._dwell_started_at = None
        self._awaiting_rearm_exit = False
        if clear_waiting or not self._buffer.has_strokes:
            self._waiting_since = None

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
        committed_sample: CharacterSample | None = None,
    ) -> InteractionSnapshot:
        return InteractionSnapshot(
            state=state,
            mechanism_name=self.name,
            completed_strokes=self._buffer.completed_strokes,
            active_stroke=self._buffer.active_stroke,
            cursor_roi=cursor_roi,
            progress=progress,
            committed_sample=committed_sample,
        )

    def _commit_strokes(self, cursor_roi: tuple[float, float] | None) -> InteractionSnapshot:
        sample = self._buffer.commit(mechanism=self.name, config=self._app_config)
        self._reset_transient_state(clear_waiting=True)
        if sample is None:
            state = InteractionState.OUT_OF_RANGE if cursor_roi is None else InteractionState.HOVER
            return self._snapshot(state, cursor_roi=cursor_roi, progress=0.0)
        return self._snapshot(
            InteractionState.COMMITTED,
            cursor_roi=cursor_roi,
            progress=1.0,
            committed_sample=sample,
        )

    def _waiting_snapshot_or_commit(
        self,
        cursor: tuple[float, float],
        timestamp_s: float,
        cfg: M1DwellConfig,
    ) -> InteractionSnapshot:
        if not self._buffer.has_strokes:
            return self._snapshot(InteractionState.HOVER, cursor_roi=cursor, progress=0.0)
        if self._waiting_since is None:
            self._waiting_since = timestamp_s
        waiting_elapsed = max(0.0, timestamp_s - self._waiting_since)
        if waiting_elapsed + _FLOAT_EPSILON >= cfg.commit_timeout_s:
            return self._commit_strokes(cursor_roi=cursor)
        progress = min(1.0, waiting_elapsed / cfg.commit_timeout_s)
        return self._snapshot(
            InteractionState.WAITING_NEXT_STROKE,
            cursor_roi=cursor,
            progress=progress,
        )

    def _handle_out_of_range(self) -> InteractionSnapshot:
        self._reset_transient_state(finish_active=True)
        if self._buffer.has_strokes:
            return self._commit_strokes(cursor_roi=None)
        return self._snapshot(InteractionState.OUT_OF_RANGE, cursor_roi=None, progress=0.0)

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
            return self._handle_out_of_range()

        rx, ry = tracking.roi_point
        if not (_is_finite_number(rx) and _is_finite_number(ry)):
            return self._handle_out_of_range()

        cursor = (rx, ry)

        if suppress_ink:
            self._reset_transient_state(finish_active=True, clear_waiting=True)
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
            return self._waiting_snapshot_or_commit(cursor, timestamp_s, cfg)

        ax, ay = self._dwell_anchor
        distance = math.hypot((rx - ax) * self._aspect_ratio, ry - ay)

        if distance > cfg.dwell_radius:
            self._dwell_anchor = cursor
            self._dwell_started_at = timestamp_s
            self._awaiting_rearm_exit = False
            return self._waiting_snapshot_or_commit(cursor, timestamp_s, cfg)

        if self._awaiting_rearm_exit:
            return self._waiting_snapshot_or_commit(cursor, timestamp_s, cfg)

        elapsed = max(0.0, timestamp_s - self._dwell_started_at)
        if elapsed <= 0.0:
            return self._waiting_snapshot_or_commit(cursor, timestamp_s, cfg)

        progress = min(1.0, elapsed / cfg.dwell_start_s)
        if elapsed + _FLOAT_EPSILON >= cfg.dwell_start_s:
            if self._buffer.start_stroke(ax, ay, timestamp_s):
                self._inking = True
                self._waiting_since = None
                self._dwell_anchor = cursor
                self._dwell_started_at = timestamp_s
                return self._snapshot(InteractionState.INKING, cursor_roi=cursor, progress=0.0)
            self._reset_transient_state()
            return self._waiting_snapshot_or_commit(cursor, timestamp_s, cfg)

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
        distance = math.hypot((rx - ax) * self._aspect_ratio, ry - ay)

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
            self._waiting_since = timestamp_s if self._buffer.has_strokes else None
            return self._snapshot(self._idle_state(), cursor_roi=cursor, progress=0.0)

        dwell_end_grace_s = min(_DWELL_END_GRACE_S, cfg.dwell_end_s * 0.25)
        if elapsed < dwell_end_grace_s:
            return self._snapshot(InteractionState.INKING, cursor_roi=cursor, progress=0.0)

        return self._snapshot(InteractionState.DWELL_END, cursor_roi=cursor, progress=progress)

    def undo_last_stroke(self) -> bool:
        """Cancel an in-progress stroke or remove the most recent completed stroke."""
        removed = self._buffer.undo_last_stroke()
        self._reset_transient_state(clear_waiting=True)
        return removed

    def clear(self) -> None:
        """Clear all accumulated strokes and transient dwell timers."""
        self._buffer.clear()
        self._reset_transient_state()

    def reset(self) -> None:
        """Reset all transient state, timers, and strokes to initial state."""
        self.clear()
