"""Pure-Python tests for the M3 spacebar interaction mechanism."""

from __future__ import annotations

import sys

import pytest

from airwriting.config import load_config
from airwriting.core.camera import Handedness
from airwriting.core.tracking import TrackingResult, TrackingState
from airwriting.core.trajectory import validate_sample
from airwriting.interaction.m3_spacebar import M3SpacebarMechanism
from airwriting.interaction.state_machine import (
    InteractionMechanism,
    InteractionState,
)


def _tracking(x: float, y: float, timestamp: float) -> TrackingResult:
    return TrackingResult(
        state=TrackingState.HOVER,
        handedness=Handedness.RIGHT,
        raw_frame_point=(x, y),
        frame_point=(x, y),
        roi_point=(x, y),
        landmarks=None,
        timestamp=timestamp,
    )


def _out_of_range(timestamp: float) -> TrackingResult:
    return TrackingResult(
        state=TrackingState.OUT_OF_RANGE,
        handedness=None,
        raw_frame_point=None,
        frame_point=None,
        roi_point=None,
        landmarks=None,
        timestamp=timestamp,
    )


def _update(
    mechanism: M3SpacebarMechanism,
    x: float,
    y: float,
    timestamp: float,
    *,
    suppress_ink: bool = False,
):
    return mechanism.update(
        _tracking(x, y, timestamp), timestamp_s=timestamp, suppress_ink=suppress_ink
    )


def _draw_stroke(
    mechanism: M3SpacebarMechanism, start: tuple[float, float], end: tuple[float, float], t: float
):
    mechanism.on_space_pressed()
    first = _update(mechanism, *start, t)
    assert first.state is InteractionState.INKING
    last = _update(mechanism, *end, t + 0.1)
    assert last.state is InteractionState.INKING
    mechanism.on_space_released()
    return _update(mechanism, *end, t + 0.2)


def test_m3_is_pure_python_and_implements_the_shared_mechanism_contract() -> None:
    mechanism: InteractionMechanism = M3SpacebarMechanism()

    assert mechanism.name == "M3_spacebar"
    assert "airwriting.interaction.m3_spacebar" in sys.modules
    module = sys.modules["airwriting.interaction.m3_spacebar"]
    assert not any(
        getattr(value, "__module__", "").startswith("PyQt6") for value in vars(module).values()
    )


def test_space_hold_starts_inking_and_collects_roi_points() -> None:
    mechanism = M3SpacebarMechanism()
    hover = _update(mechanism, 0.2, 0.3, 0.0)
    assert hover.state is InteractionState.HOVER
    assert hover.active_stroke == ()

    mechanism.on_space_pressed()
    first = _update(mechanism, 0.2, 0.3, 0.1)
    moved = _update(mechanism, 0.4, 0.6, 0.2)

    assert first.state is InteractionState.INKING
    assert len(first.active_stroke) == 1
    assert moved.state is InteractionState.INKING
    assert [(point.x, point.y, point.t) for point in moved.active_stroke] == [
        (0.2, 0.3, 0.1),
        (0.4, 0.6, 0.2),
    ]


def test_duplicate_space_transitions_are_idempotent_and_release_finishes_stroke() -> None:
    mechanism = M3SpacebarMechanism()
    _update(mechanism, 0.1, 0.1, 0.0)
    mechanism.on_space_pressed()
    mechanism.on_space_pressed()
    _update(mechanism, 0.1, 0.1, 0.1)
    _update(mechanism, 0.2, 0.2, 0.2)

    mechanism.on_space_released()
    mechanism.on_space_released()
    waiting = _update(mechanism, 0.2, 0.2, 0.3)

    assert waiting.state is InteractionState.WAITING_NEXT_STROKE
    assert len(waiting.completed_strokes) == 1
    assert waiting.active_stroke == ()


def test_three_strokes_commit_as_separate_valid_strokes() -> None:
    mechanism = M3SpacebarMechanism(writer_id="W01", roi_size=(640, 480))
    _update(mechanism, 0.1, 0.1, 0.0)
    _draw_stroke(mechanism, (0.1, 0.1), (0.2, 0.2), 0.1)
    _draw_stroke(mechanism, (0.8, 0.1), (0.7, 0.2), 0.5)
    _draw_stroke(mechanism, (0.4, 0.8), (0.6, 0.8), 0.9)

    mechanism.on_enter_pressed()
    committed = _update(mechanism, 0.6, 0.8, 1.2)

    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 3
    assert committed.committed_sample.writer_id == "W01"
    assert committed.committed_sample.roi_size == (640, 480)
    assert committed.committed_sample.mechanism == "M3_spacebar"
    assert committed.completed_strokes == ()
    assert committed.active_stroke == ()
    validate_sample(committed.committed_sample)
    first, second, third = committed.committed_sample.strokes
    assert (first.points[0].x, first.points[-1].x) == (0.1, 0.2)
    assert (second.points[0].x, second.points[-1].x) == (0.8, 0.7)
    assert (third.points[0].x, third.points[-1].x) == (0.4, 0.6)


def test_space_pressed_out_of_range_is_blocked_until_released_and_pressed_again() -> None:
    mechanism = M3SpacebarMechanism()
    initial = mechanism.update(_out_of_range(0.0), timestamp_s=0.0)
    assert initial.state is InteractionState.OUT_OF_RANGE

    mechanism.on_space_pressed()
    still_out = mechanism.update(_out_of_range(0.1), timestamp_s=0.1)
    returned_while_held = _update(mechanism, 0.5, 0.5, 0.2)
    assert still_out.state is InteractionState.OUT_OF_RANGE
    assert returned_while_held.state is InteractionState.HOVER
    assert returned_while_held.active_stroke == ()

    mechanism.on_space_released()
    _update(mechanism, 0.5, 0.5, 0.3)
    mechanism.on_space_pressed()
    started = _update(mechanism, 0.5, 0.5, 0.4)
    assert started.state is InteractionState.INKING
    assert len(started.active_stroke) == 1


def test_tracking_loss_safely_finishes_stroke_and_reentry_does_not_join_it() -> None:
    mechanism = M3SpacebarMechanism()
    _update(mechanism, 0.1, 0.1, 0.0)
    mechanism.on_space_pressed()
    _update(mechanism, 0.1, 0.1, 0.1)
    _update(mechanism, 0.2, 0.2, 0.2)

    lost = mechanism.update(_out_of_range(0.3), timestamp_s=0.3)
    returned = _update(mechanism, 0.9, 0.9, 0.4)

    assert lost.state is InteractionState.OUT_OF_RANGE
    assert len(lost.completed_strokes) == 1
    assert returned.state is InteractionState.WAITING_NEXT_STROKE
    assert returned.completed_strokes == lost.completed_strokes
    assert returned.active_stroke == ()


def test_short_strokes_are_discarded_and_enter_never_emits_an_empty_commit() -> None:
    mechanism = M3SpacebarMechanism()
    _update(mechanism, 0.3, 0.3, 0.0)
    mechanism.on_space_pressed()
    one_point = _update(mechanism, 0.3, 0.3, 0.1)
    assert one_point.state is InteractionState.INKING
    mechanism.on_space_released()
    released = _update(mechanism, 0.3, 0.3, 0.2)
    assert released.completed_strokes == ()
    assert released.state is InteractionState.HOVER

    mechanism.on_enter_pressed()
    empty_commit = _update(mechanism, 0.3, 0.3, 0.3)
    assert empty_commit.state is InteractionState.HOVER
    assert empty_commit.committed_sample is None


def test_enter_discards_an_insufficient_active_stroke_without_restarting_it() -> None:
    mechanism = M3SpacebarMechanism()
    _update(mechanism, 0.3, 0.3, 0.0)
    mechanism.on_space_pressed()
    active = _update(mechanism, 0.3, 0.3, 0.1)
    assert len(active.active_stroke) == 1

    mechanism.on_enter_pressed()
    after_enter = _update(mechanism, 0.4, 0.4, 0.2)

    assert after_enter.state is InteractionState.HOVER
    assert after_enter.active_stroke == ()
    assert after_enter.completed_strokes == ()
    assert after_enter.committed_sample is None


def test_suppress_ink_never_starts_or_adds_a_point() -> None:
    mechanism = M3SpacebarMechanism()
    _update(mechanism, 0.3, 0.3, 0.0)
    mechanism.on_space_pressed()
    suppressed = _update(mechanism, 0.3, 0.3, 0.1, suppress_ink=True)
    assert suppressed.state is InteractionState.HOVER
    assert suppressed.active_stroke == ()

    allowed = _update(mechanism, 0.4, 0.4, 0.2)
    assert allowed.state is InteractionState.INKING
    assert len(allowed.active_stroke) == 1
    still_one_point = _update(mechanism, 0.5, 0.5, 0.3, suppress_ink=True)
    assert still_one_point.active_stroke == ()
    assert still_one_point.completed_strokes == ()


def test_timeout_progress_and_commit_use_update_timestamps_deterministically() -> None:
    config = load_config(
        overrides={"m3_spacebar": {"use_timeout_commit": True, "commit_timeout_s": 1.0}}
    )
    mechanism = M3SpacebarMechanism(config)
    _update(mechanism, 0.1, 0.1, 0.0)
    waiting = _draw_stroke(mechanism, (0.1, 0.1), (0.2, 0.2), 0.1)
    assert waiting.state is InteractionState.WAITING_NEXT_STROKE
    assert waiting.progress == pytest.approx(0.0)

    halfway = _update(mechanism, 0.2, 0.2, 0.8)
    assert halfway.state is InteractionState.WAITING_NEXT_STROKE
    assert halfway.progress == pytest.approx(0.5)
    almost = _update(mechanism, 0.2, 0.2, 1.19)
    assert almost.state is InteractionState.WAITING_NEXT_STROKE
    assert 0.0 < almost.progress < 1.0
    committed = _update(mechanism, 0.2, 0.2, 1.3)

    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 1


def test_timeout_is_disabled_by_default() -> None:
    mechanism = M3SpacebarMechanism()
    _update(mechanism, 0.1, 0.1, 0.0)
    _draw_stroke(mechanism, (0.1, 0.1), (0.2, 0.2), 0.1)

    waiting = _update(mechanism, 0.2, 0.2, 50.0)

    assert waiting.state is InteractionState.WAITING_NEXT_STROKE
    assert waiting.committed_sample is None


def test_timeout_restarts_after_a_later_stroke_is_completed() -> None:
    config = load_config(
        overrides={"m3_spacebar": {"use_timeout_commit": True, "commit_timeout_s": 1.0}}
    )
    mechanism = M3SpacebarMechanism(config)
    _update(mechanism, 0.1, 0.1, 0.0)
    _draw_stroke(mechanism, (0.1, 0.1), (0.2, 0.2), 0.1)
    _update(mechanism, 0.2, 0.2, 0.8)
    _draw_stroke(mechanism, (0.8, 0.1), (0.7, 0.2), 1.0)

    waiting = _update(mechanism, 0.7, 0.2, 2.0)
    assert waiting.state is InteractionState.WAITING_NEXT_STROKE
    assert waiting.progress == pytest.approx(0.8)
    committed = _update(mechanism, 0.7, 0.2, 2.2)
    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 2


def test_enter_commits_completed_strokes_and_finalizes_active_stroke() -> None:
    mechanism = M3SpacebarMechanism()
    _update(mechanism, 0.1, 0.1, 0.0)
    _draw_stroke(mechanism, (0.1, 0.1), (0.2, 0.2), 0.1)
    mechanism.on_space_pressed()
    _update(mechanism, 0.8, 0.8, 0.5)
    _update(mechanism, 0.9, 0.9, 0.6)
    mechanism.on_enter_pressed()

    committed = _update(mechanism, 0.9, 0.9, 0.7)

    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 2


def test_commit_is_emitted_once_and_held_space_does_not_start_next_sample() -> None:
    mechanism = M3SpacebarMechanism()
    _update(mechanism, 0.1, 0.1, 0.0)
    _draw_stroke(mechanism, (0.1, 0.1), (0.2, 0.2), 0.1)
    mechanism.on_space_pressed()
    _update(mechanism, 0.8, 0.8, 0.5)
    _update(mechanism, 0.9, 0.9, 0.6)
    mechanism.on_enter_pressed()

    committed = _update(mechanism, 0.9, 0.9, 0.7)
    next_frame = _update(mechanism, 0.8, 0.8, 0.8)

    assert committed.state is InteractionState.COMMITTED
    assert next_frame.state is InteractionState.HOVER
    assert next_frame.active_stroke == ()
    assert next_frame.completed_strokes == ()


def test_undo_clear_and_reset_manage_buffer_and_keyboard_state() -> None:
    mechanism = M3SpacebarMechanism()
    _update(mechanism, 0.1, 0.1, 0.0)
    assert mechanism.undo_last_stroke() is False
    _draw_stroke(mechanism, (0.1, 0.1), (0.2, 0.2), 0.1)
    mechanism.on_space_pressed()
    _update(mechanism, 0.8, 0.8, 0.5)
    _update(mechanism, 0.9, 0.9, 0.6)
    assert mechanism.undo_last_stroke() is True
    after_undo = _update(mechanism, 0.9, 0.9, 0.7)
    assert after_undo.state is InteractionState.WAITING_NEXT_STROKE
    assert len(after_undo.completed_strokes) == 1
    assert after_undo.active_stroke == ()

    mechanism.on_space_released()
    _update(mechanism, 0.3, 0.3, 0.75)
    _draw_stroke(mechanism, (0.3, 0.3), (0.4, 0.4), 0.8)
    mechanism.clear()
    cleared = _update(mechanism, 0.4, 0.4, 1.1)
    assert cleared.completed_strokes == ()
    assert cleared.active_stroke == ()
    mechanism.reset()
    reset = mechanism.update(_out_of_range(1.2), timestamp_s=1.2)
    assert reset.state is InteractionState.OUT_OF_RANGE


def test_non_finite_or_invalid_tracking_never_starts_ink() -> None:
    mechanism = M3SpacebarMechanism()
    mechanism.on_space_pressed()
    invalid = mechanism.update(_tracking(float("nan"), 0.5, 0.0), timestamp_s=0.0)
    assert invalid.state is InteractionState.OUT_OF_RANGE
    assert invalid.active_stroke == ()


def test_invalid_timestamp_while_waiting_does_not_restart_timeout_clock() -> None:
    config = load_config(
        overrides={"m3_spacebar": {"use_timeout_commit": True, "commit_timeout_s": 1.0}}
    )
    mechanism = M3SpacebarMechanism(config)
    _update(mechanism, 0.1, 0.1, 10.0)
    waiting = _draw_stroke(mechanism, (0.1, 0.1), (0.2, 0.2), 10.1)
    assert waiting.state is InteractionState.WAITING_NEXT_STROKE

    invalid_time = mechanism.update(_tracking(0.2, 0.2, 10.4), timestamp_s=float("nan"))
    valid_time = _update(mechanism, 0.2, 0.2, 10.7)

    assert invalid_time.state is InteractionState.OUT_OF_RANGE
    assert valid_time.state is InteractionState.WAITING_NEXT_STROKE
    assert valid_time.progress == pytest.approx(0.4)
