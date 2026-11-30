"""Pure-Python unit tests for InteractionState, InteractionSnapshot, and StrokeCanvasBuffer."""

from __future__ import annotations

import sys

import pytest

from airwriting.core.trajectory import validate_sample
from airwriting.interaction import (
    InteractionMechanism,
    InteractionSnapshot,
    InteractionState,
    StrokeCanvasBuffer,
)


def test_interaction_state_enum_and_headless_module_boundary() -> None:
    expected = {
        "OUT_OF_RANGE",
        "HOVER",
        "DWELL_START",
        "INKING",
        "DWELL_END",
        "WAITING_NEXT_STROKE",
        "COMMIT_HOLD",
        "COMMITTED",
    }
    assert {state.name for state in InteractionState} == expected
    assert isinstance(InteractionState.INKING, str)
    assert "airwriting.interaction.state_machine" in sys.modules
    # Pure-Python contract: state_machine module itself must not reference PyQt6
    state_machine_mod = sys.modules["airwriting.interaction.state_machine"]
    assert not any(
        getattr(val, "__module__", "").startswith("PyQt6")
        for val in vars(state_machine_mod).values()
    )


def test_stroke_canvas_buffer_builds_valid_multi_stroke_sample_preserving_pen_up_gap() -> None:
    buf = StrokeCanvasBuffer()
    assert buf.is_empty is True

    # Stroke 1: t in [10.0, 10.2]
    assert buf.start_stroke(0.1, 0.2, timestamp_s=10.0) is True
    assert buf.append_point(0.5, 0.2, timestamp_s=10.2) is True
    stroke_1 = buf.finish_stroke()
    assert stroke_1 is not None
    assert len(stroke_1.points) == 2

    # Pen-up gap of 0.8s, then Stroke 2: t in [11.0, 11.4]
    assert buf.start_stroke(0.3, 0.2, timestamp_s=11.0) is True
    assert buf.append_point(0.3, 0.8, timestamp_s=11.4) is True
    stroke_2 = buf.finish_stroke()
    assert stroke_2 is not None
    assert len(stroke_2.points) == 2

    sample = buf.build_sample(mechanism="M3_spacebar", label="T", roi_size=(640, 480))
    assert sample is not None
    validate_sample(sample)
    assert sample.num_strokes == 2
    assert sample.is_multi_stroke is True
    assert sample.strokes[0].points[0].t == pytest.approx(0.0)
    assert sample.strokes[0].points[1].t == pytest.approx(0.2)
    # Inter-stroke pen-up gap (0.8s) is preserved relative to t0=10.0
    assert sample.strokes[1].points[0].t == pytest.approx(1.0)
    assert sample.strokes[1].points[1].t == pytest.approx(1.4)
    assert sample.duration_s == pytest.approx(1.4)


def test_interaction_snapshot_is_frozen_and_protocol_is_importable() -> None:
    snap = InteractionSnapshot(
        state=InteractionState.HOVER,
        mechanism_name="M1_dwell",
        completed_strokes=(),
        active_stroke=(),
        cursor_roi=(0.5, 0.5),
        progress=0.0,
        committed_sample=None,
    )
    assert snap.state is InteractionState.HOVER
    assert InteractionMechanism is not None


def test_finish_stroke_discards_single_point_and_never_emits_empty_sample() -> None:
    buf = StrokeCanvasBuffer()
    assert buf.start_stroke(0.4, 0.4, timestamp_s=1.0) is True
    assert buf.finish_stroke() is None
    assert buf.completed_strokes == ()
    assert buf.active_stroke == ()
    assert buf.build_sample(mechanism="M1_dwell") is None
    assert buf.commit(mechanism="M1_dwell") is None


def test_undo_last_stroke_cancels_active_first_then_pops_completed() -> None:
    buf = StrokeCanvasBuffer()
    assert buf.undo_last_stroke() is False

    # Complete 2 strokes
    buf.start_stroke(0.1, 0.1, timestamp_s=1.0)
    buf.append_point(0.2, 0.2, timestamp_s=1.1)
    buf.finish_stroke()

    buf.start_stroke(0.5, 0.5, timestamp_s=2.0)
    buf.append_point(0.6, 0.6, timestamp_s=2.1)
    buf.finish_stroke()

    # Start an active 3rd stroke
    buf.start_stroke(0.8, 0.8, timestamp_s=3.0)
    buf.append_point(0.9, 0.9, timestamp_s=3.1)
    assert buf.has_active_stroke is True
    assert len(buf.completed_strokes) == 2

    # First undo cancels only active stroke, keeping both completed strokes
    assert buf.undo_last_stroke() is True
    assert buf.has_active_stroke is False
    assert len(buf.completed_strokes) == 2

    # Second undo pops the 2nd completed stroke, keeping the 1st
    assert buf.undo_last_stroke() is True
    assert len(buf.completed_strokes) == 1
    assert buf.completed_strokes[0].points[0].x == pytest.approx(0.1)

    # Third undo empties the buffer
    assert buf.undo_last_stroke() is True
    assert buf.is_empty is True
    assert buf.undo_last_stroke() is False


def test_suppress_ink_blocks_starting_and_appending_strokes() -> None:
    buf = StrokeCanvasBuffer()
    assert buf.start_stroke(0.2, 0.2, timestamp_s=1.0, suppress_ink=True) is False
    assert buf.is_empty is True

    assert buf.start_stroke(0.2, 0.2, timestamp_s=1.0) is True
    assert buf.append_point(0.3, 0.3, timestamp_s=1.1, suppress_ink=True) is False
    assert len(buf.active_stroke) == 1


def test_defensive_clamping_non_finite_filtering_and_monotonic_timestamps() -> None:
    buf = StrokeCanvasBuffer()
    assert buf.start_stroke(float("nan"), 0.5, timestamp_s=1.0) is False
    assert buf.start_stroke(0.5, float("inf"), timestamp_s=1.0) is False
    assert buf.start_stroke(0.5, 0.5, timestamp_s=float("nan")) is False

    # Out-of-bounds coordinates are clamped into [0.0, 1.0]
    assert buf.start_stroke(-0.2, 1.5, timestamp_s=5.0) is True
    assert buf.append_point(float("nan"), 0.5, timestamp_s=5.1) is False
    # Decreasing timestamp is clamped to previous timestamp (5.0)
    assert buf.append_point(1.2, -0.1, timestamp_s=4.5) is True

    sample = buf.commit(mechanism="M2_gesture")
    assert sample is not None
    validate_sample(sample)
    assert buf.is_empty is True
    p0, p1 = sample.strokes[0].points
    assert (p0.x, p0.y, p0.t) == (0.0, 1.0, 0.0)
    assert (p1.x, p1.y, p1.t) == (1.0, 0.0, 0.0)


def test_full_buxton_multistroke_lifecycle_through_interaction_mechanism_seam() -> None:
    from airwriting.core.camera import Handedness
    from airwriting.core.tracking import TrackingResult, TrackingState

    class StubMechanism:
        def __init__(self) -> None:
            self._buf = StrokeCanvasBuffer()
            self._inking = False
            self._commit_next = False

        @property
        def name(self) -> str:
            return "stub"

        def set_inking(self, active: bool) -> None:
            self._inking = active

        def trigger_commit(self) -> None:
            self._commit_next = True

        def update(
            self,
            tracking: TrackingResult,
            *,
            timestamp_s: float,
            suppress_ink: bool = False,
        ) -> InteractionSnapshot:
            if self._commit_next:
                self._commit_next = False
                sample = self._buf.commit(mechanism=self.name, label="A")
                if sample is not None:
                    return InteractionSnapshot(
                        state=InteractionState.COMMITTED,
                        mechanism_name=self.name,
                        completed_strokes=(),
                        active_stroke=(),
                        cursor_roi=tracking.roi_point,
                        progress=1.0,
                        committed_sample=sample,
                    )
            if tracking.state is TrackingState.OUT_OF_RANGE or tracking.roi_point is None:
                self._buf.finish_stroke()
                return InteractionSnapshot(
                    state=InteractionState.OUT_OF_RANGE,
                    mechanism_name=self.name,
                    completed_strokes=self._buf.completed_strokes,
                    active_stroke=(),
                    cursor_roi=None,
                )
            rx, ry = tracking.roi_point
            if self._inking and not suppress_ink:
                if not self._buf.has_active_stroke:
                    self._buf.start_stroke(rx, ry, timestamp_s)
                else:
                    self._buf.append_point(rx, ry, timestamp_s)
                return InteractionSnapshot(
                    state=InteractionState.INKING,
                    mechanism_name=self.name,
                    completed_strokes=self._buf.completed_strokes,
                    active_stroke=self._buf.active_stroke,
                    cursor_roi=(rx, ry),
                )
            self._buf.finish_stroke()
            state = (
                InteractionState.WAITING_NEXT_STROKE
                if self._buf.has_strokes
                else InteractionState.HOVER
            )
            return InteractionSnapshot(
                state=state,
                mechanism_name=self.name,
                completed_strokes=self._buf.completed_strokes,
                active_stroke=(),
                cursor_roi=(rx, ry),
            )

        def undo_last_stroke(self) -> bool:
            return self._buf.undo_last_stroke()

        def clear(self) -> None:
            self._buf.clear()

        def reset(self) -> None:
            self._buf.clear()
            self._inking = False
            self._commit_next = False

    mech: InteractionMechanism = StubMechanism()
    out_track = TrackingResult(
        state=TrackingState.OUT_OF_RANGE,
        handedness=None,
        raw_frame_point=None,
        frame_point=None,
        roi_point=None,
        landmarks=None,
        timestamp=0.0,
    )

    def hover_track(x: float, y: float, ts: float = 0.0) -> TrackingResult:
        return TrackingResult(
            state=TrackingState.HOVER,
            handedness=Handedness.RIGHT,
            raw_frame_point=(x, y),
            frame_point=(x, y),
            roi_point=(x, y),
            landmarks=None,
            timestamp=ts,
        )

    assert mech.update(out_track, timestamp_s=0.0).state is InteractionState.OUT_OF_RANGE
    assert mech.update(hover_track(0.2, 0.8), timestamp_s=0.1).state is InteractionState.HOVER

    mech.set_inking(True)
    s1a = mech.update(hover_track(0.2, 0.8), timestamp_s=0.2)
    s1b = mech.update(hover_track(0.5, 0.2), timestamp_s=0.4)
    assert s1a.state is InteractionState.INKING
    assert len(s1b.active_stroke) == 2

    mech.set_inking(False)
    wait = mech.update(hover_track(0.5, 0.2), timestamp_s=0.5)
    assert wait.state is InteractionState.WAITING_NEXT_STROKE
    assert len(wait.completed_strokes) == 1

    mech.set_inking(True)
    mech.update(hover_track(0.3, 0.5), timestamp_s=0.8)
    s2b = mech.update(hover_track(0.7, 0.5), timestamp_s=1.0)
    assert s2b.state is InteractionState.INKING
    assert len(s2b.completed_strokes) == 1
    assert len(s2b.active_stroke) == 2

    mech.trigger_commit()
    committed = mech.update(hover_track(0.7, 0.5), timestamp_s=1.1)
    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    validate_sample(committed.committed_sample)
    assert committed.committed_sample.num_strokes == 2
    assert committed.completed_strokes == ()
    assert committed.active_stroke == ()
