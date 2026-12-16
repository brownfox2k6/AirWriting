"""Pure-Python tests for the M2 gesture interaction mechanism."""

from __future__ import annotations

import pytest

from airwriting.config import load_config
from airwriting.core.camera import Handedness
from airwriting.core.tracking import TrackingResult, TrackingState
from airwriting.core.trajectory import validate_sample
from airwriting.interaction import InteractionMechanism, InteractionState, M2GestureMechanism
from airwriting.interaction.hand_pose import HandPose
from airwriting.interaction.state_machine import InteractionSnapshot


def _tracking(
    x: float,
    y: float,
    timestamp_s: float,
    pose_marker: float,
) -> TrackingResult:
    landmarks = tuple((pose_marker, 0.0, 0.0) for _ in range(21))
    return TrackingResult(
        state=TrackingState.HOVER,
        handedness=Handedness.RIGHT,
        raw_frame_point=(x, y),
        frame_point=(x, y),
        roi_point=(x, y),
        landmarks=landmarks,
        timestamp=timestamp_s,
    )


def _out_of_range(timestamp_s: float) -> TrackingResult:
    return TrackingResult(
        state=TrackingState.OUT_OF_RANGE,
        handedness=None,
        raw_frame_point=None,
        frame_point=None,
        roi_point=None,
        landmarks=None,
        timestamp=timestamp_s,
    )


def _pose_classifier(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    from airwriting.interaction import m2_gesture

    seen_aspects: list[float] = []
    pose_by_marker = {
        0.0: HandPose.UNKNOWN,
        1.0: HandPose.PINCH,
        2.0: HandPose.RELEASED,
        5.0: HandPose.OPEN_PALM,
    }

    def classify(
        landmarks: tuple[tuple[float, float, float], ...] | None,
        *,
        aspect_ratio: float = 1.0,
        was_pinching: bool = False,
    ) -> HandPose:
        del was_pinching
        seen_aspects.append(aspect_ratio)
        if landmarks is None:
            return HandPose.UNKNOWN
        return pose_by_marker[landmarks[0][0]]

    monkeypatch.setattr(m2_gesture, "classify_hand_pose", classify)
    return seen_aspects


def _update(
    mechanism: M2GestureMechanism,
    x: float,
    y: float,
    timestamp_s: float,
    pose_marker: float,
) -> InteractionSnapshot:
    return mechanism.update(_tracking(x, y, timestamp_s, pose_marker), timestamp_s=timestamp_s)


def test_two_stroke_gesture_commits_valid_sample_after_open_palm_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.0, "commit_hold_s": 0.25}})
    mechanism: InteractionMechanism = M2GestureMechanism(config)

    assert _update(mechanism, 0.1, 0.1, 0.0, 2.0).state is InteractionState.HOVER
    first_start = _update(mechanism, 0.2, 0.2, 0.1, 1.0)
    assert first_start.state is InteractionState.INKING
    _update(mechanism, 0.3, 0.3, 0.2, 1.0)
    first_end = _update(mechanism, 0.4, 0.4, 0.3, 2.0)
    assert first_end.state is InteractionState.WAITING_NEXT_STROKE
    assert len(first_end.completed_strokes) == 1

    second_start = _update(mechanism, 0.6, 0.2, 0.4, 1.0)
    assert second_start.state is InteractionState.INKING
    _update(mechanism, 0.7, 0.3, 0.5, 1.0)
    second_end = _update(mechanism, 0.8, 0.4, 0.6, 2.0)
    assert second_end.state is InteractionState.WAITING_NEXT_STROKE
    assert len(second_end.completed_strokes) == 2

    hold = _update(mechanism, 0.8, 0.4, 0.7, 5.0)
    assert hold.state is InteractionState.COMMIT_HOLD
    assert hold.progress == pytest.approx(0.0)
    halfway = _update(mechanism, 0.8, 0.4, 0.825, 5.0)
    assert halfway.state is InteractionState.COMMIT_HOLD
    assert halfway.progress == pytest.approx(0.5)
    committed = _update(mechanism, 0.8, 0.4, 0.95, 5.0)
    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    validate_sample(committed.committed_sample, config)
    assert committed.committed_sample.num_strokes == 2


def test_pose_classification_receives_configured_aspect_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_aspects = _pose_classifier(monkeypatch)
    mechanism = M2GestureMechanism(load_config(), aspect_ratio=16.0 / 9.0)

    _update(mechanism, 0.4, 0.5, 1.0, 2.0)

    assert seen_aspects == [pytest.approx(16.0 / 9.0)]


def test_two_finger_transition_trims_delayed_tail_but_keeps_two_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.12}})
    mechanism = M2GestureMechanism(config)

    _update(mechanism, 0.1, 0.1, 0.0, 2.0)
    _update(mechanism, 0.2, 0.2, 0.20, 1.0)
    _update(mechanism, 0.3, 0.3, 0.32, 1.0)
    _update(mechanism, 0.4, 0.4, 0.36, 1.0)
    _update(mechanism, 0.5, 0.5, 0.42, 1.0)
    _update(mechanism, 0.9, 0.9, 0.51, 2.0)
    _update(mechanism, 0.95, 0.95, 0.57, 2.0)
    completed = _update(mechanism, 0.98, 0.98, 0.63, 2.0)

    assert completed.state is InteractionState.WAITING_NEXT_STROKE
    assert len(completed.completed_strokes) == 1
    points = completed.completed_strokes[0].points
    assert len(points) == 3
    assert points[-1].x == pytest.approx(0.5)


def test_tail_trimming_never_discards_the_minimum_two_point_stroke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.12}})
    mechanism = M2GestureMechanism(config)

    _update(mechanism, 0.1, 0.1, 0.0, 1.0)
    _update(mechanism, 0.2, 0.2, 0.12, 1.0)
    _update(mechanism, 0.3, 0.3, 0.13, 2.0)
    _update(mechanism, 0.4, 0.4, 0.19, 2.0)
    completed = _update(mechanism, 0.5, 0.5, 0.25, 2.0)

    assert completed.state is InteractionState.WAITING_NEXT_STROKE
    assert len(completed.completed_strokes) == 1
    assert len(completed.completed_strokes[0].points) == 2


def test_open_palm_during_inking_finishes_stroke_before_commit_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.0, "commit_hold_s": 0.25}})
    mechanism = M2GestureMechanism(config)

    _update(mechanism, 0.1, 0.1, 0.0, 1.0)
    _update(mechanism, 0.2, 0.2, 0.1, 1.0)
    hold = _update(mechanism, 0.3, 0.3, 0.2, 5.0)

    assert hold.state is InteractionState.COMMIT_HOLD
    assert hold.active_stroke == ()
    assert len(hold.completed_strokes) == 1


def test_open_palm_transition_trims_delayed_tail_before_commit_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.12, "commit_hold_s": 0.25}})
    mechanism = M2GestureMechanism(config)

    _update(mechanism, 0.1, 0.1, 0.0, 1.0)
    _update(mechanism, 0.2, 0.2, 0.12, 1.0)
    _update(mechanism, 0.3, 0.3, 0.20, 1.0)
    _update(mechanism, 0.9, 0.9, 0.30, 5.0)
    hold = _update(mechanism, 0.95, 0.95, 0.42, 5.0)

    assert hold.state is InteractionState.COMMIT_HOLD
    assert len(hold.completed_strokes) == 1
    points = hold.completed_strokes[0].points
    assert len(points) == 2
    assert points[-1].x == pytest.approx(0.3)


def test_open_palm_without_a_valid_stroke_never_commits_empty_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.0}})
    mechanism = M2GestureMechanism(config)

    first = _update(mechanism, 0.2, 0.2, 0.0, 5.0)
    later = _update(mechanism, 0.2, 0.2, 1.0, 5.0)

    assert first.state is InteractionState.HOVER
    assert later.state is InteractionState.HOVER
    assert first.committed_sample is None
    assert later.committed_sample is None


def test_tracking_loss_finishes_active_stroke_and_resets_pose_debounce_and_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.12, "commit_hold_s": 0.25}})
    mechanism = M2GestureMechanism(config)

    _update(mechanism, 0.1, 0.1, 0.0, 1.0)
    _update(mechanism, 0.2, 0.2, 0.12, 1.0)
    _update(mechanism, 0.3, 0.3, 0.2, 1.0)
    lost = mechanism.update(_out_of_range(0.25), timestamp_s=0.25)

    assert lost.state is InteractionState.OUT_OF_RANGE
    assert lost.active_stroke == ()
    assert len(lost.completed_strokes) == 1
    assert lost.committed_sample is None

    returned = _update(mechanism, 0.4, 0.4, 0.30, 5.0)
    assert returned.state is InteractionState.WAITING_NEXT_STROKE
    assert returned.committed_sample is None


def test_open_palm_must_remain_stable_for_commit_hold_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.0, "commit_hold_s": 0.25}})
    mechanism = M2GestureMechanism(config)
    _update(mechanism, 0.1, 0.1, 0.0, 1.0)
    _update(mechanism, 0.2, 0.2, 0.1, 1.0)
    _update(mechanism, 0.3, 0.3, 0.2, 2.0)

    _update(mechanism, 0.3, 0.3, 0.3, 5.0)
    hold = _update(mechanism, 0.3, 0.3, 0.4, 5.0)
    assert hold.state is InteractionState.COMMIT_HOLD
    interrupted = _update(mechanism, 0.4, 0.4, 0.45, 2.0)
    assert interrupted.state is InteractionState.WAITING_NEXT_STROKE
    assert interrupted.progress == pytest.approx(0.0)


def test_tracking_loss_restarts_commit_hold_after_reentry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.0, "commit_hold_s": 0.25}})
    mechanism = M2GestureMechanism(config)

    _update(mechanism, 0.1, 0.1, 0.0, 1.0)
    _update(mechanism, 0.2, 0.2, 0.1, 1.0)
    _update(mechanism, 0.3, 0.3, 0.2, 2.0)
    _update(mechanism, 0.3, 0.3, 0.3, 5.0)
    lost = mechanism.update(_out_of_range(0.4), timestamp_s=0.4)
    assert lost.state is InteractionState.OUT_OF_RANGE
    assert lost.committed_sample is None

    reentered = _update(mechanism, 0.3, 0.3, 5.0, 5.0)
    assert reentered.state is InteractionState.COMMIT_HOLD
    assert reentered.progress == pytest.approx(0.0)
    waiting = _update(mechanism, 0.3, 0.3, 5.24, 5.0)
    assert waiting.state is InteractionState.COMMIT_HOLD
    assert waiting.progress == pytest.approx(0.96)
    committed = _update(mechanism, 0.3, 0.3, 5.25, 5.0)
    assert committed.state is InteractionState.COMMITTED


def test_brief_unknown_flicker_keeps_stroke_while_sustained_unknown_finishes_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.0}})
    mechanism = M2GestureMechanism(config, unknown_grace_s=0.18)

    _update(mechanism, 0.2, 0.2, 0.00, 1.0)
    _update(mechanism, 0.3, 0.3, 0.10, 1.0)

    # Brief UNKNOWN (< 0.18s) keeps INKING active and resumes cleanly on PINCH
    flicker = _update(mechanism, 0.35, 0.35, 0.15, 0.0)
    assert flicker.state is InteractionState.INKING
    assert flicker.completed_strokes == ()

    resumed = _update(mechanism, 0.45, 0.45, 0.25, 1.0)
    assert resumed.state is InteractionState.INKING
    assert resumed.completed_strokes == ()

    # Sustained UNKNOWN (>= 0.18s) finalizes the single continuous stroke cleanly
    _update(mechanism, 0.50, 0.50, 0.30, 0.0)
    still_waiting = _update(mechanism, 0.52, 0.52, 0.42, 0.0)
    assert still_waiting.state is InteractionState.INKING
    ended = _update(mechanism, 0.55, 0.55, 0.49, 0.0)
    assert ended.state is InteractionState.WAITING_NEXT_STROKE
    assert len(ended.completed_strokes) == 1
    assert ended.completed_strokes[0].points[-1].x == pytest.approx(0.45)


def test_real_pinch_hysteresis_sustains_stroke_through_mid_release_gap() -> None:
    """Real landmarks use was_pinching hysteresis so pinch_ratio=0.32 stays INKING mid-stroke."""
    from test_hand_pose import _build_hand_landmarks

    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.0}})
    mechanism = M2GestureMechanism(config)

    pinch_pts = tuple(_build_hand_landmarks(pinch=True))
    mid_gap_pts = list(_build_hand_landmarks(pinch=True))
    ix, iy, iz = mid_gap_pts[8]
    mid_gap_pts[4] = (ix - 0.048, iy, iz)  # pinch_ratio = 0.32 in (0.26, 0.38)

    def _res(pts: tuple[tuple[float, float, float], ...], xy: tuple[float, float], ts: float):
        return TrackingResult(
            state=TrackingState.HOVER,
            handedness=Handedness.RIGHT,
            raw_frame_point=xy,
            frame_point=xy,
            roi_point=xy,
            landmarks=pts,
            timestamp=ts,
        )

    assert mechanism.update(_res(pinch_pts, (0.2, 0.2), 0.0), timestamp_s=0.0).state is (
        InteractionState.INKING
    )
    mid = mechanism.update(_res(tuple(mid_gap_pts), (0.4, 0.4), 0.1), timestamp_s=0.1)
    assert mid.state is InteractionState.INKING
    assert len(mid.active_stroke) == 2

    released_pts = tuple(_build_hand_landmarks(index=True))
    done = mechanism.update(_res(released_pts, (0.5, 0.5), 0.2), timestamp_s=0.2)
    assert done.state is InteractionState.WAITING_NEXT_STROKE
    assert len(done.completed_strokes) == 1


def test_m2_auto_commits_after_release_pause_and_resets_timer_on_next_stroke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.0, "commit_timeout_s": 0.90}})
    mechanism = M2GestureMechanism(config)

    _update(mechanism, 0.2, 0.2, 0.00, 1.0)
    _update(mechanism, 0.4, 0.4, 0.10, 1.0)
    wait1 = _update(mechanism, 0.4, 0.4, 0.20, 2.0)
    assert wait1.state is InteractionState.WAITING_NEXT_STROKE
    assert wait1.progress == pytest.approx(0.0)

    mid_wait = _update(mechanism, 0.42, 0.42, 0.65, 2.0)
    assert mid_wait.state is InteractionState.WAITING_NEXT_STROKE
    assert mid_wait.progress == pytest.approx(0.5)

    # Resuming PINCH before 0.90s starts stroke 2 and resets auto-commit countdown cleanly.
    resumed = _update(mechanism, 0.6, 0.2, 0.80, 1.0)
    assert resumed.state is InteractionState.INKING
    _update(mechanism, 0.6, 0.6, 0.90, 1.0)
    wait2 = _update(mechanism, 0.6, 0.6, 1.00, 2.0)
    assert wait2.state is InteractionState.WAITING_NEXT_STROKE
    assert wait2.progress == pytest.approx(0.0)

    almost = _update(mechanism, 0.6, 0.6, 1.85, 2.0)
    assert almost.state is InteractionState.WAITING_NEXT_STROKE
    assert almost.committed_sample is None

    committed = _update(mechanism, 0.6, 0.6, 1.90, 2.0)
    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 2


def test_m2_exiting_roi_after_release_commits_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.0, "commit_timeout_s": 1.0}})
    mechanism = M2GestureMechanism(config)

    _update(mechanism, 0.2, 0.2, 0.0, 1.0)
    _update(mechanism, 0.5, 0.5, 0.1, 1.0)
    waiting = _update(mechanism, 0.5, 0.5, 0.2, 2.0)
    assert waiting.state is InteractionState.WAITING_NEXT_STROKE

    committed = mechanism.update(_out_of_range(0.3), timestamp_s=0.3)
    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 1


def test_m2_releases_within_fast_debounce_and_filters_single_frame_glitch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.18, "commit_hold_s": 0.45}})
    mechanism = M2GestureMechanism(config)

    # Enter INKING after full 0.18s pinch hold
    _update(mechanism, 0.2, 0.2, 0.00, 1.0)
    assert _update(mechanism, 0.2, 0.2, 0.18, 1.0).state is InteractionState.INKING
    _update(mechanism, 0.4, 0.4, 0.25, 1.0)

    # 1-frame RELEASED glitch (0.02s < 0.05s) must stay INKING
    assert _update(mechanism, 0.42, 0.42, 0.30, 2.0).state is InteractionState.INKING
    assert _update(mechanism, 0.45, 0.45, 0.32, 1.0).state is InteractionState.INKING

    # Sustained release (RELEASED -> OPEN_PALM over 0.05s) lifts pen & trims release tail
    assert _update(mechanism, 0.70, 0.70, 0.40, 2.0).state is InteractionState.INKING
    lifted = _update(mechanism, 0.80, 0.80, 0.45, 5.0)
    assert lifted.state is InteractionState.COMMIT_HOLD
    assert len(lifted.completed_strokes) == 1
    assert lifted.completed_strokes[0].points[-1].x == pytest.approx(0.45)


def test_m2_defers_auto_commit_while_pinch_for_next_stroke_is_debouncing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.18, "commit_timeout_s": 0.95}})
    mechanism = M2GestureMechanism(config)

    # Stroke 1
    _update(mechanism, 0.2, 0.2, 0.00, 1.0)
    assert _update(mechanism, 0.2, 0.2, 0.18, 1.0).state is InteractionState.INKING
    _update(mechanism, 0.4, 0.4, 0.30, 1.0)

    # Fast release after 0.05s enters WAITING_NEXT_STROKE at t=0.45
    assert _update(mechanism, 0.4, 0.4, 0.40, 2.0).state is InteractionState.INKING
    lifted = _update(mechanism, 0.4, 0.4, 0.45, 2.0)
    assert lifted.state is InteractionState.WAITING_NEXT_STROKE
    assert lifted.progress == pytest.approx(0.0)

    # Start PINCH at +0.85s (< 0.95s) and cross +0.97s (> 0.95s) while still inside 0.18s debounce
    charging = _update(mechanism, 0.6, 0.2, 1.30, 1.0)
    assert charging.state is InteractionState.WAITING_NEXT_STROKE
    assert charging.committed_sample is None

    deferred = _update(mechanism, 0.6, 0.2, 1.42, 1.0)
    assert deferred.state is InteractionState.WAITING_NEXT_STROKE
    assert deferred.committed_sample is None
    assert deferred.progress < 1.0

    # Completing 0.18s pinch debounce (t=1.30 -> 1.48) starts stroke 2 cleanly instead of committing
    stroke2 = _update(mechanism, 0.6, 0.3, 1.48, 1.0)
    assert stroke2.state is InteractionState.INKING
    assert stroke2.committed_sample is None
    _update(mechanism, 0.6, 0.6, 1.60, 1.0)

    # Lift pen and wait full 0.95s -> commits 2-stroke sample
    assert _update(mechanism, 0.6, 0.6, 1.65, 2.0).state is InteractionState.INKING
    wait2 = _update(mechanism, 0.6, 0.6, 1.70, 2.0)
    assert wait2.state is InteractionState.WAITING_NEXT_STROKE
    committed = _update(mechanism, 0.6, 0.6, 2.65, 2.0)
    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 2


def test_m2_abandoned_pinch_past_timeout_commits_on_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pose_classifier(monkeypatch)
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.18, "commit_timeout_s": 0.95}})
    mechanism = M2GestureMechanism(config)

    _update(mechanism, 0.2, 0.2, 0.00, 1.0)
    assert _update(mechanism, 0.2, 0.2, 0.18, 1.0).state is InteractionState.INKING
    _update(mechanism, 0.4, 0.4, 0.30, 1.0)
    _update(mechanism, 0.4, 0.4, 0.40, 2.0)
    assert _update(mechanism, 0.4, 0.4, 0.45, 2.0).state is InteractionState.WAITING_NEXT_STROKE

    # Begin pinching before timeout, cross 0.95s while still debouncing, then release again
    assert _update(mechanism, 0.6, 0.2, 1.30, 1.0).state is InteractionState.WAITING_NEXT_STROKE
    assert _update(mechanism, 0.6, 0.2, 1.42, 1.0).state is InteractionState.WAITING_NEXT_STROKE

    committed = _update(mechanism, 0.6, 0.2, 1.45, 2.0)
    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 1
