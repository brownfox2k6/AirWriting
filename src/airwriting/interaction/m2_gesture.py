"""M2 one-hand gesture interaction mechanism."""

from __future__ import annotations

import math

from airwriting.config import AppConfig
from airwriting.core.tracking import TrackingResult, TrackingState
from airwriting.core.trajectory import CharacterSample, TrajectoryPoint
from airwriting.interaction.hand_pose import (
    DEFAULT_PINCH_RELEASE_DEBOUNCE_S,
    HandPose,
    PoseDebouncer,
    classify_hand_pose,
)
from airwriting.interaction.state_machine import (
    InteractionSnapshot,
    InteractionState,
    StrokeCanvasBuffer,
)


def _is_finite_number(value: float) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


class M2GestureMechanism:
    """Ink by pinching thumb+index, lift by opening, auto-commit on pause or ROI exit."""

    def __init__(
        self,
        config: AppConfig,
        *,
        aspect_ratio: float = 1.0,
        unknown_grace_s: float = 0.18,
    ) -> None:
        if not _is_finite_number(unknown_grace_s) or unknown_grace_s < 0.0:
            raise ValueError(f"unknown_grace_s must be finite and >= 0.0, got {unknown_grace_s}")
        self._config = config
        self._debouncer = PoseDebouncer(
            debounce_s=config.m2_gesture.debounce_s,
            release_debounce_s=DEFAULT_PINCH_RELEASE_DEBOUNCE_S,
        )
        self._buffer = StrokeCanvasBuffer()
        self._recent_points: list[TrajectoryPoint] = []
        self._inking = False
        self._commit_started_at: float | None = None
        self._waiting_since: float | None = None
        self._unknown_since: float | None = None
        self._unknown_grace_s = float(unknown_grace_s)
        self._aspect_ratio = 1.0
        self.set_aspect_ratio(aspect_ratio)

    @property
    def name(self) -> str:
        """Return the stable identifier for this interaction mechanism."""
        return "M2_gesture"

    @property
    def aspect_ratio(self) -> float:
        """Current webcam width-to-height ratio used for pose classification."""
        return self._aspect_ratio

    def set_aspect_ratio(self, aspect_ratio: float) -> None:
        """Update the webcam aspect ratio without changing interaction state."""
        if not _is_finite_number(aspect_ratio) or aspect_ratio <= 0.0:
            raise ValueError(f"aspect_ratio must be a finite number > 0.0, got {aspect_ratio}")
        self._aspect_ratio = float(aspect_ratio)

    def update_config(self, config: AppConfig) -> None:
        """Hot-update M2 debounce and commit-hold thresholds without clearing strokes."""
        self._config = config
        self._debouncer.set_debounce_s(config.m2_gesture.debounce_s)

    def _snapshot(
        self,
        state: InteractionState,
        cursor: tuple[float, float] | None,
        *,
        progress: float = 0.0,
        committed_sample: CharacterSample | None = None,
    ) -> InteractionSnapshot:
        return InteractionSnapshot(
            state=state,
            mechanism_name=self.name,
            completed_strokes=self._buffer.completed_strokes,
            active_stroke=self._buffer.active_stroke + tuple(self._recent_points),
            cursor_roi=cursor,
            progress=progress,
            committed_sample=committed_sample,
        )

    def _idle_state(self) -> InteractionState:
        return (
            InteractionState.WAITING_NEXT_STROKE
            if self._buffer.has_strokes
            else InteractionState.HOVER
        )

    def _last_recorded_timestamp(self) -> float | None:
        if self._recent_points:
            return self._recent_points[-1].t
        if self._buffer.active_stroke:
            return self._buffer.active_stroke[-1].t
        if self._buffer.completed_strokes:
            return self._buffer.completed_strokes[-1].points[-1].t
        return None

    def _flush_points_before(self, cutoff_s: float) -> None:
        while self._recent_points and self._recent_points[0].t < cutoff_s:
            point = self._recent_points.pop(0)
            self._buffer.append_point(point.x, point.y, point.t)

    def _record_point(self, x: float, y: float, timestamp_s: float) -> None:
        if not self._inking:
            if not self._buffer.start_stroke(x, y, timestamp_s):
                return
            self._inking = True
            self._recent_points.clear()
        else:
            previous_time = self._last_recorded_timestamp()
            point_time = timestamp_s if previous_time is None else max(timestamp_s, previous_time)
            self._recent_points.append(TrajectoryPoint(x=x, y=y, t=point_time))

        cutoff_s = timestamp_s - self._debouncer.debounce_s
        self._flush_points_before(cutoff_s)

    def _finish_active_stroke(self, *, trim_after_s: float | None = None) -> None:
        if not self._inking:
            self._recent_points.clear()
            return

        if trim_after_s is None:
            retained = list(self._recent_points)
        else:
            retained = [point for point in self._recent_points if point.t < trim_after_s]
            discarded = [point for point in self._recent_points if point.t >= trim_after_s]
            point_count = len(self._buffer.active_stroke) + len(retained)
            while point_count < 2 and discarded:
                retained.append(discarded.pop(0))
                point_count += 1

        for point in retained:
            self._buffer.append_point(point.x, point.y, point.t)
        self._buffer.finish_stroke()
        self._recent_points.clear()
        self._inking = False

    def _commit(self, cursor: tuple[float, float] | None) -> InteractionSnapshot:
        sample = self._buffer.commit(mechanism=self.name, config=self._config)
        self._commit_started_at = None
        self._waiting_since = None
        self._inking = False
        self._recent_points.clear()
        if sample is None:
            return self._snapshot(self._idle_state(), cursor)
        return self._snapshot(
            InteractionState.COMMITTED,
            cursor,
            progress=1.0,
            committed_sample=sample,
        )

    def _waiting_snapshot_or_commit(
        self,
        cursor: tuple[float, float],
        timestamp_s: float,
        *,
        defer_commit: bool = False,
    ) -> InteractionSnapshot:
        if not self._buffer.has_strokes:
            self._waiting_since = None
            return self._snapshot(InteractionState.HOVER, cursor, progress=0.0)
        if self._waiting_since is None:
            self._waiting_since = timestamp_s
        elapsed_s = max(0.0, timestamp_s - self._waiting_since)
        timeout_s = self._config.m2_gesture.commit_timeout_s
        if not defer_commit and elapsed_s + 1e-9 >= timeout_s:
            return self._commit(cursor)
        max_progress = 0.99 if defer_commit else 1.0
        progress = min(max_progress, elapsed_s / timeout_s)
        return self._snapshot(
            InteractionState.WAITING_NEXT_STROKE,
            cursor,
            progress=progress,
        )

    def update(
        self,
        tracking: TrackingResult,
        *,
        timestamp_s: float,
        suppress_ink: bool = False,
    ) -> InteractionSnapshot:
        """Advance M2 using one tracking result and a timestamp in seconds."""
        point = tracking.roi_point
        if (
            tracking.state is TrackingState.OUT_OF_RANGE
            or point is None
            or not _is_finite_number(point[0])
            or not _is_finite_number(point[1])
            or not 0.0 <= point[0] <= 1.0
            or not 0.0 <= point[1] <= 1.0
            or not _is_finite_number(timestamp_s)
        ):
            was_inking = self._inking
            was_committing = self._commit_started_at is not None
            self._finish_active_stroke()
            self._debouncer.reset()
            self._commit_started_at = None
            self._waiting_since = None
            self._unknown_since = None
            if not was_inking and not was_committing and self._buffer.has_strokes:
                return self._commit(None)
            return self._snapshot(InteractionState.OUT_OF_RANGE, None)

        cursor = (float(point[0]), float(point[1]))
        raw_pose = classify_hand_pose(
            tracking.landmarks,
            aspect_ratio=self._aspect_ratio,
            was_pinching=self._inking,
        )
        release_started_at = self._debouncer.candidate_since
        stable_pose = self._debouncer.update(raw_pose, float(timestamp_s))

        if suppress_ink:
            if self._inking:
                self._finish_active_stroke()
            self._commit_started_at = None
            self._waiting_since = None
            self._unknown_since = None
            return self._snapshot(self._idle_state(), cursor)

        if stable_pose is HandPose.PINCH:
            self._commit_started_at = None
            self._waiting_since = None
            self._unknown_since = None
            self._record_point(cursor[0], cursor[1], float(timestamp_s))
            return self._snapshot(InteractionState.INKING, cursor)

        if stable_pose is HandPose.RELEASED:
            self._unknown_since = None
            if self._inking:
                trim_after_s = (
                    release_started_at
                    if release_started_at is not None
                    else float(timestamp_s) - self._debouncer.effective_release_debounce_s
                )
                self._finish_active_stroke(trim_after_s=trim_after_s)
            self._commit_started_at = None
            return self._waiting_snapshot_or_commit(
                cursor,
                float(timestamp_s),
                defer_commit=raw_pose is HandPose.PINCH,
            )

        if stable_pose is HandPose.OPEN_PALM:
            self._unknown_since = None
            self._waiting_since = None
            if self._inking:
                trim_after_s = (
                    release_started_at
                    if release_started_at is not None
                    else float(timestamp_s) - self._debouncer.effective_release_debounce_s
                )
                self._finish_active_stroke(trim_after_s=trim_after_s)
            if not self._buffer.has_strokes:
                self._commit_started_at = None
                return self._snapshot(InteractionState.HOVER, cursor)
            if self._commit_started_at is None:
                self._commit_started_at = float(timestamp_s)
            elapsed_s = max(0.0, float(timestamp_s) - self._commit_started_at)
            hold_s = self._config.m2_gesture.commit_hold_s
            if raw_pose is HandPose.PINCH:
                progress = min(0.99, elapsed_s / hold_s)
                return self._snapshot(InteractionState.COMMIT_HOLD, cursor, progress=progress)
            progress = min(1.0, elapsed_s / hold_s)
            if elapsed_s + 1e-9 >= hold_s:
                return self._commit(cursor)
            return self._snapshot(InteractionState.COMMIT_HOLD, cursor, progress=progress)

        # Brief UNKNOWN dropouts (e.g., hand tilt/lighting blink) stay inside grace window.
        if self._inking:
            ts_f = float(timestamp_s)
            if self._unknown_since is None:
                self._unknown_since = ts_f
            if ts_f - self._unknown_since + 1e-9 < self._unknown_grace_s:
                self._commit_started_at = None
                return self._snapshot(InteractionState.INKING, cursor)
            self._finish_active_stroke(
                trim_after_s=self._unknown_since - self._debouncer.debounce_s
            )
            self._unknown_since = None
        self._commit_started_at = None
        return self._waiting_snapshot_or_commit(
            cursor,
            float(timestamp_s),
            defer_commit=raw_pose is HandPose.PINCH,
        )

    def undo_last_stroke(self) -> bool:
        """Cancel the active stroke or remove the newest completed stroke."""
        removed = self._buffer.undo_last_stroke()
        if removed:
            self._recent_points.clear()
            self._inking = False
            self._commit_started_at = None
            self._waiting_since = None
            self._unknown_since = None
            self._debouncer.reset()
        return removed

    def clear(self) -> None:
        """Clear strokes and transient gesture timers while retaining configuration."""
        self._buffer.clear()
        self._recent_points.clear()
        self._inking = False
        self._commit_started_at = None
        self._waiting_since = None
        self._unknown_since = None
        self._debouncer.reset()

    def reset(self) -> None:
        """Reset strokes, pose debounce, and commit timing for a new session."""
        self.clear()
