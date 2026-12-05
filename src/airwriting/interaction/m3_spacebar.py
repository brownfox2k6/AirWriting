"""M3 Spacebar Baseline interaction mechanism."""

from __future__ import annotations

import math

from airwriting.config import AppConfig, load_config
from airwriting.core.tracking import TrackingResult, TrackingState
from airwriting.core.trajectory import CharacterSample
from airwriting.interaction.state_machine import (
    InteractionSnapshot,
    InteractionState,
    StrokeCanvasBuffer,
)


def _is_finite_number(value: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class M3SpacebarMechanism:
    """Write while Space is held, lift between strokes, and commit with Enter or timeout."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        writer_id: str = "DEMO",
        roi_size: tuple[int, int] = (640, 480),
    ) -> None:
        self._config = load_config() if config is None else config
        self._writer_id = writer_id
        self._roi_size = roi_size
        self._buffer = StrokeCanvasBuffer()
        self._space_down = False
        self._space_eligible = False
        self._inking = False
        self._release_pending = False
        self._enter_pending = False
        self._last_tracking_valid = False
        self._last_timestamp_s: float | None = None
        self._waiting_since: float | None = None

    @property
    def name(self) -> str:
        """Return the stable identifier for this interaction mechanism."""
        return "M3_spacebar"

    def update_config(self, config: AppConfig) -> None:
        """Hot-update M3 spacebar configuration without discarding accumulated strokes."""
        self._config = config

    def on_space_pressed(self) -> None:
        """Record a non-repeated Space press and whether it may begin a stroke."""
        if self._space_down:
            return
        self._space_down = True
        self._space_eligible = self._last_tracking_valid

    def on_space_released(self) -> None:
        """Record Space release; the next update finalizes an active stroke."""
        if not self._space_down:
            return
        self._space_down = False
        self._space_eligible = False
        self._release_pending = self._inking

    def on_enter_pressed(self) -> None:
        """Request a commit on the next update when there is buffered work."""
        if not self._buffer.is_empty:
            self._enter_pending = True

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

    def _idle_state(self, tracking_valid: bool) -> InteractionState:
        if not tracking_valid:
            return InteractionState.OUT_OF_RANGE
        if self._buffer.has_strokes:
            return InteractionState.WAITING_NEXT_STROKE
        return InteractionState.HOVER

    def _finish_active_stroke(self, timestamp_s: float) -> None:
        if not self._inking:
            self._release_pending = False
            return
        finished = self._buffer.finish_stroke()
        self._inking = False
        self._release_pending = False
        if finished is not None:
            self._waiting_since = timestamp_s

    def _commit(self, cursor_roi: tuple[float, float] | None) -> InteractionSnapshot | None:
        sample = self._buffer.commit(
            mechanism=self.name,
            writer_id=self._writer_id,
            roi_size=self._roi_size,
            config=self._config,
        )
        self._enter_pending = False
        self._release_pending = False
        self._inking = False
        self._waiting_since = None
        if self._space_down:
            self._space_eligible = False
        if sample is None:
            return None
        return self._snapshot(
            InteractionState.COMMITTED,
            cursor_roi=cursor_roi,
            progress=1.0,
            committed_sample=sample,
        )

    def _timeout_progress(self, timestamp_s: float) -> float:
        timeout_s = self._config.m3_spacebar.commit_timeout_s
        if not self._config.m3_spacebar.use_timeout_commit or self._waiting_since is None:
            return 0.0
        elapsed_s = max(0.0, timestamp_s - self._waiting_since)
        return min(1.0, elapsed_s / timeout_s)

    def update(
        self,
        tracking: TrackingResult,
        *,
        timestamp_s: float,
        suppress_ink: bool = False,
    ) -> InteractionSnapshot:
        """Advance M3 from a tracking frame and the caller's monotonic timestamp in seconds."""
        timestamp_valid = _is_finite_number(timestamp_s)
        if timestamp_valid:
            self._last_timestamp_s = float(timestamp_s)
        tracking_valid = (
            timestamp_valid
            and tracking.state is TrackingState.HOVER
            and tracking.roi_point is not None
            and _is_finite_number(tracking.roi_point[0])
            and _is_finite_number(tracking.roi_point[1])
            and 0.0 <= tracking.roi_point[0] <= 1.0
            and 0.0 <= tracking.roi_point[1] <= 1.0
            and self._last_timestamp_s is not None
        )
        if tracking_valid:
            cursor = tracking.roi_point
            assert cursor is not None
            self._last_tracking_valid = True
        else:
            cursor = None
            self._last_tracking_valid = False
            if self._inking:
                self._finish_active_stroke(self._last_timestamp_s or 0.0)
                if self._space_down:
                    self._space_eligible = False
            elif self._space_down:
                self._space_eligible = False

        effective_timestamp = self._last_timestamp_s
        if effective_timestamp is None:
            effective_timestamp = (
                self._buffer.active_stroke[-1].t if self._buffer.active_stroke else 0.0
            )

        if self._release_pending:
            self._finish_active_stroke(effective_timestamp)

        if suppress_ink and self._inking:
            self._finish_active_stroke(effective_timestamp)
            if self._space_down:
                self._space_eligible = False

        if self._enter_pending:
            committed = self._commit(cursor)
            if committed is not None:
                return committed
            return self._snapshot(self._idle_state(tracking_valid), cursor)

        if (
            tracking_valid
            and cursor is not None
            and self._space_down
            and self._space_eligible
            and not suppress_ink
        ):
            if not self._inking:
                if self._buffer.start_stroke(cursor[0], cursor[1], effective_timestamp):
                    self._inking = True
                    self._waiting_since = None
            else:
                self._buffer.append_point(cursor[0], cursor[1], effective_timestamp)

        if self._inking:
            return self._snapshot(InteractionState.INKING, cursor)

        state = self._idle_state(tracking_valid)
        if self._buffer.has_strokes and self._waiting_since is None:
            self._waiting_since = effective_timestamp
        progress = self._timeout_progress(effective_timestamp)
        if (
            self._buffer.has_strokes
            and self._config.m3_spacebar.use_timeout_commit
            and progress >= 1.0
        ):
            committed = self._commit(cursor)
            if committed is not None:
                return committed

        if state is InteractionState.WAITING_NEXT_STROKE:
            return self._snapshot(state, cursor, progress=progress)
        return self._snapshot(state, cursor)

    def undo_last_stroke(self) -> bool:
        """Cancel an active stroke or remove the newest completed stroke."""
        removed = self._buffer.undo_last_stroke()
        if removed:
            self._inking = False
            self._release_pending = False
            self._waiting_since = None
            if self._space_down:
                self._space_eligible = False
        return removed

    def clear(self) -> None:
        """Clear strokes and timers while retaining configuration and physical key state."""
        self._buffer.clear()
        self._inking = False
        self._release_pending = False
        self._enter_pending = False
        self._waiting_since = None
        self._space_eligible = False

    def reset(self) -> None:
        """Reset the mechanism and its keyboard state to a clean session."""
        self.clear()
        self._space_down = False
        self._last_tracking_valid = False
        self._last_timestamp_s = None
