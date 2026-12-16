"""Pure-Python TDD tests for M1 Dwell-Velocity (State 1 <-> State 2) interaction mechanism."""

from __future__ import annotations

import sys

import pytest

from airwriting.config import M1DwellConfig, load_config
from airwriting.core.camera import Handedness
from airwriting.core.tracking import TrackingResult, TrackingState
from airwriting.core.trajectory import validate_sample
from airwriting.interaction import (
    InteractionMechanism,
    InteractionSnapshot,
    InteractionState,
    M1DwellMechanism,
)


def _hover(x: float, y: float, ts: float) -> TrackingResult:
    return TrackingResult(
        state=TrackingState.HOVER,
        handedness=Handedness.RIGHT,
        raw_frame_point=(x, y),
        frame_point=(x, y),
        roi_point=(x, y),
        landmarks=None,
        timestamp=ts,
    )


def _out_of_range(ts: float) -> TrackingResult:
    return TrackingResult(
        state=TrackingState.OUT_OF_RANGE,
        handedness=None,
        raw_frame_point=None,
        frame_point=None,
        roi_point=None,
        landmarks=None,
        timestamp=ts,
    )


def test_m1_dwell_module_is_pure_python_without_pyqt6() -> None:
    assert "airwriting.interaction.m1_dwell" in sys.modules
    mod = sys.modules["airwriting.interaction.m1_dwell"]
    assert not any(getattr(val, "__module__", "").startswith("PyQt6") for val in vars(mod).values())


def test_dwell_start_transitions_hover_to_inking_at_anchor() -> None:
    config = load_config()
    mech: InteractionMechanism = M1DwellMechanism(config)
    assert mech.name == "M1_dwell"

    # Initial frame sets anchor at (0.30, 0.40)
    s0 = mech.update(_hover(0.30, 0.40, 0.00), timestamp_s=0.00)
    assert s0.state is InteractionState.HOVER
    assert s0.progress == pytest.approx(0.0)
    assert s0.active_stroke == ()

    # Slight jitter within dwell_radius (0.03) charges DWELL_START
    s1 = mech.update(_hover(0.31, 0.40, 0.225), timestamp_s=0.225)
    assert s1.state is InteractionState.DWELL_START
    assert s1.progress == pytest.approx(0.5)
    assert s1.active_stroke == ()

    # Reaching dwell_start_s (0.45s) transitions to INKING starting at dwell_anchor
    s2 = mech.update(_hover(0.305, 0.405, 0.45), timestamp_s=0.45)
    assert s2.state is InteractionState.INKING
    assert s2.progress == pytest.approx(0.0)
    assert len(s2.active_stroke) == 1
    assert s2.active_stroke[0].x == pytest.approx(0.30)
    assert s2.active_stroke[0].y == pytest.approx(0.40)


def test_leaving_dwell_radius_before_completion_cancels_dwell_start() -> None:
    config = load_config()
    mech = M1DwellMechanism(config)

    mech.update(_hover(0.20, 0.20, 0.00), timestamp_s=0.00)
    charging = mech.update(_hover(0.205, 0.20, 0.20), timestamp_s=0.20)
    assert charging.state is InteractionState.DWELL_START
    assert 0.0 < charging.progress < 1.0

    # Move further than dwell_radius (0.03) -> immediately resets progress to 0, no pen-down
    canceled = mech.update(_hover(0.30, 0.20, 0.25), timestamp_s=0.25)
    assert canceled.state is InteractionState.HOVER
    assert canceled.progress == pytest.approx(0.0)
    assert canceled.active_stroke == ()
    assert canceled.completed_strokes == ()

    # Holding at new anchor for 0.30s (< 0.45s) must not carry over old 0.20s elapsed time
    recharging = mech.update(_hover(0.30, 0.20, 0.55), timestamp_s=0.55)
    assert recharging.state is InteractionState.DWELL_START
    assert recharging.progress == pytest.approx(0.30 / 0.45)


def test_full_single_stroke_lifecycle_dwell_start_ink_line_and_dwell_end() -> None:
    config = load_config()
    mech = M1DwellMechanism(config)

    # 1. Hold steady for 0.5s -> HOVER -> DWELL_START (progress rises) -> INKING
    start_progress: list[float] = []
    for step in range(6):
        t = step * 0.1
        snap = mech.update(_hover(0.10, 0.50, t), timestamp_s=t)
        if snap.state is InteractionState.DWELL_START:
            start_progress.append(snap.progress)
    assert start_progress == sorted(start_progress)
    assert len(start_progress) >= 3
    assert snap.state is InteractionState.INKING

    # 2. Move continuously in a straight line for 0.6s (steps of 0.10 > dwell_radius=0.03)
    for i in range(1, 7):
        t = 0.5 + i * 0.1
        x = 0.10 + i * 0.10
        snap = mech.update(_hover(x, 0.50, t), timestamp_s=t)
        assert snap.state is InteractionState.INKING
        assert snap.progress == pytest.approx(0.0)

    points_before_pause = len(snap.active_stroke)
    assert points_before_pause == 7  # anchor + 6 moved points

    # 3. Pause within dwell_radius for 0.5s -> DWELL_END (progress rises) -> WAITING_NEXT_STROKE
    end_progress: list[float] = []
    for step in range(1, 6):
        t = 1.1 + step * 0.1
        snap = mech.update(_hover(0.70 + 0.005 * (step % 2), 0.50, t), timestamp_s=t)
        if snap.state is InteractionState.DWELL_END:
            end_progress.append(snap.progress)
            # Pauses trailing clutter points during DWELL_END
            assert len(snap.active_stroke) == points_before_pause

    assert end_progress == sorted(end_progress)
    assert len(end_progress) >= 3
    assert snap.state is InteractionState.WAITING_NEXT_STROKE
    assert snap.progress == pytest.approx(0.0)
    assert snap.active_stroke == ()
    assert len(snap.completed_strokes) == 1
    assert len(snap.completed_strokes[0].points) == points_before_pause


def test_leaving_dwell_radius_during_dwell_end_cancels_pen_up_and_resumes_inking() -> None:
    config = load_config()
    mech = M1DwellMechanism(config)

    # Enter INKING and move to (0.40, 0.50)
    mech.update(_hover(0.20, 0.50, 0.00), timestamp_s=0.00)
    mech.update(_hover(0.20, 0.50, 0.45), timestamp_s=0.45)
    mech.update(_hover(0.40, 0.50, 0.55), timestamp_s=0.55)

    # Pause for 0.25s -> DWELL_END charging
    pausing = mech.update(_hover(0.40, 0.50, 0.80), timestamp_s=0.80)
    assert pausing.state is InteractionState.DWELL_END
    assert 0.0 < pausing.progress < 1.0

    # Resume moving outside dwell_radius -> back to INKING, stroke NOT split
    resumed = mech.update(_hover(0.55, 0.50, 0.90), timestamp_s=0.90)
    assert resumed.state is InteractionState.INKING
    assert resumed.progress == pytest.approx(0.0)
    assert resumed.completed_strokes == ()
    assert len(resumed.active_stroke) == 3


def test_multi_stroke_requires_exit_after_pen_up_and_supports_undo_clear_reset() -> None:
    config = load_config(overrides={"m1_dwell": {"dwell_start_s": 0.2, "dwell_end_s": 0.2}})
    mech = M1DwellMechanism(config)

    # Draw stroke 1: (0.2, 0.2) -> (0.5, 0.2) -> pen-up
    mech.update(_hover(0.20, 0.20, 0.00), timestamp_s=0.00)
    mech.update(_hover(0.20, 0.20, 0.20), timestamp_s=0.20)
    mech.update(_hover(0.50, 0.20, 0.30), timestamp_s=0.30)
    wait = mech.update(_hover(0.50, 0.20, 0.50), timestamp_s=0.50)
    assert wait.state is InteractionState.WAITING_NEXT_STROKE
    assert len(wait.completed_strokes) == 1

    # Staying still at pen-up spot does NOT trigger DWELL_START; instead advances commit countdown
    still_waiting = mech.update(_hover(0.50, 0.20, 0.80), timestamp_s=0.80)
    assert still_waiting.state is InteractionState.WAITING_NEXT_STROKE
    assert still_waiting.progress == pytest.approx(0.30 / 1.1)

    # Move away to (0.35, 0.20) and dwell -> starts stroke 2
    mech.update(_hover(0.35, 0.20, 0.90), timestamp_s=0.90)
    s2 = mech.update(_hover(0.35, 0.20, 1.10), timestamp_s=1.10)
    assert s2.state is InteractionState.INKING
    assert len(s2.completed_strokes) == 1
    assert len(s2.active_stroke) == 1

    # Undo cancels active stroke 2 first, keeping stroke 1
    assert mech.undo_last_stroke() is True
    after_undo = mech.update(_hover(0.35, 0.20, 1.15), timestamp_s=1.15)
    assert after_undo.state is InteractionState.WAITING_NEXT_STROKE
    assert len(after_undo.completed_strokes) == 1
    assert after_undo.active_stroke == ()

    # Reset clears everything back to HOVER
    mech.reset()
    after_reset = mech.update(_hover(0.35, 0.20, 1.20), timestamp_s=1.20)
    assert after_reset.state is InteractionState.HOVER
    assert after_reset.completed_strokes == ()


def test_out_of_range_during_dwell_start_resets_timer_completely() -> None:
    config = load_config()
    mech = M1DwellMechanism(config)

    mech.update(_hover(0.50, 0.50, 0.00), timestamp_s=0.00)
    mid = mech.update(_hover(0.50, 0.50, 0.35), timestamp_s=0.35)
    assert mid.state is InteractionState.DWELL_START

    # Hand disappears -> OUT_OF_RANGE resets dwell timer
    lost = mech.update(_out_of_range(0.40), timestamp_s=0.40)
    assert lost.state is InteractionState.OUT_OF_RANGE
    assert lost.progress == pytest.approx(0.0)
    assert lost.cursor_roi is None

    # Hand returns at exact same spot -> must start fresh at HOVER (no false pen-down)
    back = mech.update(_hover(0.50, 0.50, 0.50), timestamp_s=0.50)
    assert back.state is InteractionState.HOVER
    assert back.progress == pytest.approx(0.0)
    assert back.active_stroke == ()


def test_suppress_ink_blocks_dwell_start_and_custom_config_overrides_apply() -> None:
    config = load_config(
        overrides={"m1_dwell": {"dwell_start_s": 0.2, "dwell_end_s": 0.25, "dwell_radius": 0.05}}
    )
    mech = M1DwellMechanism(config)

    # Holding over a Dwell UI button (suppress_ink=True) must never charge DWELL_START
    mech.update(_hover(0.90, 0.05, 0.00), timestamp_s=0.00, suppress_ink=True)
    suppressed = mech.update(_hover(0.90, 0.05, 0.50), timestamp_s=0.50, suppress_ink=True)
    assert suppressed.state is InteractionState.HOVER
    assert suppressed.progress == pytest.approx(0.0)
    assert suppressed.active_stroke == ()

    # Once suppress_ink=False, custom dwell_start_s=0.2 and dwell_radius=0.05 take effect
    mech.update(_hover(0.50, 0.50, 1.00), timestamp_s=1.00)
    # Displacement 0.04 <= custom dwell_radius (0.05) still counts as dwelling
    charging = mech.update(_hover(0.54, 0.50, 1.10), timestamp_s=1.10)
    assert charging.state is InteractionState.DWELL_START
    assert charging.progress == pytest.approx(0.5)

    inking = mech.update(_hover(0.54, 0.50, 1.20), timestamp_s=1.20)
    assert inking.state is InteractionState.INKING

    # Hot-swapping config via update_config applies immediately
    faster = load_config(overrides={"m1_dwell": {"dwell_end_s": 0.1}})
    mech.update_config(faster)
    mech.update(_hover(0.70, 0.50, 1.30), timestamp_s=1.30)
    lifted = mech.update(_hover(0.70, 0.50, 1.40), timestamp_s=1.40)
    assert lifted.state is InteractionState.WAITING_NEXT_STROKE
    assert len(lifted.completed_strokes) == 1


def test_defensive_edges_non_finite_inputs_single_point_pen_up_and_invalid_config() -> None:
    with pytest.raises(ValueError):
        M1DwellMechanism(
            M1DwellConfig(
                dwell_start_s=0.0,
                dwell_end_s=0.45,
                dwell_radius=0.03,
                commit_timeout_s=1.1,
            )
        )

    mech = M1DwellMechanism(
        load_config(overrides={"m1_dwell": {"dwell_start_s": 0.2, "dwell_end_s": 0.2}})
    )

    # Non-finite coordinates or timestamp must reset dwell and emit OUT_OF_RANGE
    mech.update(_hover(0.50, 0.50, 0.00), timestamp_s=0.00)
    nan_snap = mech.update(_hover(float("nan"), 0.50, 0.10), timestamp_s=0.10)
    assert nan_snap.state is InteractionState.OUT_OF_RANGE
    assert nan_snap.progress == pytest.approx(0.0)

    inf_ts = mech.update(_hover(0.50, 0.50, 0.20), timestamp_s=float("inf"))
    assert inf_ts.state is InteractionState.OUT_OF_RANGE

    # Dwelling to start and never moving before dwell_end discards 1-point stroke cleanly
    mech.update(_hover(0.40, 0.40, 1.00), timestamp_s=1.00)
    assert mech.update(_hover(0.40, 0.40, 1.20), timestamp_s=1.20).state is InteractionState.INKING
    after_zero_move = mech.update(_hover(0.40, 0.40, 1.40), timestamp_s=1.40)
    assert after_zero_move.state is InteractionState.HOVER
    assert after_zero_move.completed_strokes == ()


def _draw_m1_stroke(
    mech: M1DwellMechanism,
    start: tuple[float, float],
    end: tuple[float, float],
    t0: float,
    *,
    dwell_start_s: float = 0.45,
    dwell_end_s: float = 0.45,
) -> tuple[InteractionSnapshot, float]:
    sx, sy = start
    ex, ey = end
    mech.update(_hover(sx, sy, t0), timestamp_s=t0)
    t_ink = t0 + dwell_start_s
    assert mech.update(_hover(sx, sy, t_ink), timestamp_s=t_ink).state is InteractionState.INKING
    t_mid = t_ink + 0.10
    mech.update(_hover((sx + ex) / 2.0, (sy + ey) / 2.0, t_mid), timestamp_s=t_mid)
    t_move = t_mid + 0.10
    mech.update(_hover(ex, ey, t_move), timestamp_s=t_move)
    t_end = t_move + dwell_end_s
    snap = mech.update(_hover(ex, ey, t_end), timestamp_s=t_end)
    return snap, t_end


def test_multi_stroke_commit_timeout_emits_countdown_and_commits_sample() -> None:
    config = load_config()
    mech = M1DwellMechanism(config)

    # Draw 3 strokes ("H" pattern): left vertical, right vertical, middle bar
    s1, t = _draw_m1_stroke(mech, (0.25, 0.20), (0.25, 0.80), t0=0.00)
    assert s1.state is InteractionState.WAITING_NEXT_STROKE
    assert len(s1.completed_strokes) == 1

    s2, t = _draw_m1_stroke(mech, (0.75, 0.20), (0.75, 0.80), t0=t + 0.20)
    assert s2.state is InteractionState.WAITING_NEXT_STROKE
    assert len(s2.completed_strokes) == 2

    s3, t_end = _draw_m1_stroke(mech, (0.25, 0.50), (0.75, 0.50), t0=t + 0.20)
    assert s3.state is InteractionState.WAITING_NEXT_STROKE
    assert s3.progress == pytest.approx(0.0)
    assert len(s3.completed_strokes) == 3

    # Hold still after last pen-up (no rearm exit): countdown rises smoothly 0 -> 1
    countdown: list[float] = []
    for dt in (0.25, 0.55, 0.85):
        snap = mech.update(_hover(0.75, 0.50, t_end + dt), timestamp_s=t_end + dt)
        assert snap.state is InteractionState.WAITING_NEXT_STROKE
        assert snap.committed_sample is None
        countdown.append(snap.progress)
    assert countdown == [
        pytest.approx(0.25 / 1.1),
        pytest.approx(0.55 / 1.1),
        pytest.approx(0.85 / 1.1),
    ]

    # Reaching commit_timeout_s (1.1s) emits COMMITTED with a valid 3-stroke sample
    committed = mech.update(_hover(0.75, 0.50, t_end + 1.10), timestamp_s=t_end + 1.10)
    assert committed.state is InteractionState.COMMITTED
    assert committed.progress == pytest.approx(1.0)
    assert committed.completed_strokes == ()
    assert committed.active_stroke == ()
    assert committed.committed_sample is not None
    validate_sample(committed.committed_sample, config)
    assert committed.committed_sample.num_strokes == 3
    assert committed.committed_sample.mechanism == "M1_dwell"

    # Next frame after COMMITTED starts clean at HOVER with no stale sample
    after_commit = mech.update(_hover(0.75, 0.50, t_end + 1.20), timestamp_s=t_end + 1.20)
    assert after_commit.state is InteractionState.HOVER
    assert after_commit.progress == pytest.approx(0.0)
    assert after_commit.committed_sample is None
    assert after_commit.completed_strokes == ()


def test_dwell_start_for_next_stroke_takes_priority_over_commit_timeout() -> None:
    config = load_config()
    mech = M1DwellMechanism(config)

    # Stroke 1 ends at t_end
    s1, t_end = _draw_m1_stroke(mech, (0.20, 0.30), (0.20, 0.70), t0=0.00)
    assert s1.state is InteractionState.WAITING_NEXT_STROKE

    # User moves to stroke 2 position at t_end + 0.85s (< commit_timeout_s = 1.1s)
    moved = mech.update(_hover(0.60, 0.30, t_end + 0.85), timestamp_s=t_end + 0.85)
    assert moved.state is InteractionState.WAITING_NEXT_STROKE
    assert moved.progress == pytest.approx(0.85 / 1.1)

    # At t_end + 1.15s (> 1.1s commit_timeout_s!), user is actively charging DWELL_START (0.30/0.45)
    # -> timeout must NOT interrupt pen-down!
    charging = mech.update(_hover(0.60, 0.30, t_end + 1.15), timestamp_s=t_end + 1.15)
    assert charging.state is InteractionState.DWELL_START
    assert charging.progress == pytest.approx(0.30 / 0.45)
    assert charging.committed_sample is None

    # At t_end + 1.30s, stroke 2 enters INKING cleanly
    ink2 = mech.update(_hover(0.60, 0.30, t_end + 1.30), timestamp_s=t_end + 1.30)
    assert ink2.state is InteractionState.INKING

    # Finish stroke 2 and let commit timeout fire cleanly
    mech.update(_hover(0.60, 0.70, t_end + 1.45), timestamp_s=t_end + 1.45)
    wait2 = mech.update(_hover(0.60, 0.70, t_end + 1.90), timestamp_s=t_end + 1.90)
    assert wait2.state is InteractionState.WAITING_NEXT_STROKE
    committed = mech.update(_hover(0.60, 0.70, t_end + 3.00), timestamp_s=t_end + 3.00)
    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    validate_sample(committed.committed_sample, config)
    assert committed.committed_sample.num_strokes == 2


def test_out_of_range_commits_non_empty_strokes_and_never_commits_empty() -> None:
    config = load_config()
    mech = M1DwellMechanism(config)

    # 1. OUT_OF_RANGE with 0 strokes never produces empty commit
    empty_exit = mech.update(_out_of_range(0.05), timestamp_s=0.05)
    assert empty_exit.state is InteractionState.OUT_OF_RANGE
    assert empty_exit.committed_sample is None
    assert empty_exit.progress == pytest.approx(0.0)

    # 2. Complete 1 stroke -> leave ROI before timeout -> immediate COMMITTED
    s1, t_end = _draw_m1_stroke(mech, (0.20, 0.20), (0.50, 0.80), t0=0.10)
    assert s1.state is InteractionState.WAITING_NEXT_STROKE

    roi_exit_commit = mech.update(_out_of_range(t_end + 0.10), timestamp_s=t_end + 0.10)
    assert roi_exit_commit.state is InteractionState.COMMITTED
    assert roi_exit_commit.cursor_roi is None
    assert roi_exit_commit.progress == pytest.approx(1.0)
    assert roi_exit_commit.committed_sample is not None
    validate_sample(roi_exit_commit.committed_sample, config)
    assert roi_exit_commit.committed_sample.num_strokes == 1

    # Subsequent OUT_OF_RANGE frame stays OUT_OF_RANGE with no duplicate commit
    still_out = mech.update(_out_of_range(t_end + 0.20), timestamp_s=t_end + 0.20)
    assert still_out.state is InteractionState.OUT_OF_RANGE
    assert still_out.committed_sample is None

    # 3. Leaving ROI mid-stroke with >= 2 points finalizes and commits immediately
    mech.update(_hover(0.30, 0.30, 3.00), timestamp_s=3.00)
    mech.update(_hover(0.30, 0.30, 3.45), timestamp_s=3.45)
    mech.update(_hover(0.60, 0.30, 3.55), timestamp_s=3.55)
    mid_stroke_exit = mech.update(_out_of_range(3.60), timestamp_s=3.60)
    assert mid_stroke_exit.state is InteractionState.COMMITTED
    assert mid_stroke_exit.committed_sample is not None
    assert mid_stroke_exit.committed_sample.num_strokes == 1

    # 4. Leaving ROI after dwell_start with only 1 point does NOT commit empty sample
    mech.update(_hover(0.40, 0.40, 4.00), timestamp_s=4.00)
    mech.update(_hover(0.40, 0.40, 4.45), timestamp_s=4.45)
    single_pt_exit = mech.update(_out_of_range(4.50), timestamp_s=4.50)
    assert single_pt_exit.state is InteractionState.OUT_OF_RANGE
    assert single_pt_exit.committed_sample is None


def test_suppress_ink_defers_timeout_undo_resets_wait_and_commit_timeout_config() -> None:
    with pytest.raises(ValueError):
        M1DwellMechanism(
            M1DwellConfig(
                dwell_start_s=0.45,
                dwell_end_s=0.45,
                dwell_radius=0.03,
                commit_timeout_s=0.0,
            )
        )

    config = load_config(
        overrides={"m1_dwell": {"dwell_start_s": 0.2, "dwell_end_s": 0.2, "commit_timeout_s": 0.6}}
    )
    mech = M1DwellMechanism(config)

    # Draw 2 strokes
    _, t1 = _draw_m1_stroke(
        mech, (0.20, 0.20), (0.20, 0.80), t0=0.00, dwell_start_s=0.2, dwell_end_s=0.2
    )
    _, t2 = _draw_m1_stroke(
        mech, (0.50, 0.20), (0.50, 0.80), t0=t1 + 0.10, dwell_start_s=0.2, dwell_end_s=0.2
    )

    # Hovering over Dwell UI buttons (suppress_ink=True) defers auto-commit even past 0.6s
    suppressed = mech.update(
        _hover(0.90, 0.05, t2 + 0.80), timestamp_s=t2 + 0.80, suppress_ink=True
    )
    assert suppressed.state is InteractionState.WAITING_NEXT_STROKE
    assert suppressed.progress == pytest.approx(0.0)
    assert suppressed.committed_sample is None
    assert len(suppressed.completed_strokes) == 2

    # Undo removes stroke 2 and resets wait timer; after exiting suppress_ink,
    # commit countdown runs fresh
    assert mech.undo_last_stroke() is True
    resumed = mech.update(_hover(0.50, 0.50, t2 + 0.90), timestamp_s=t2 + 0.90, suppress_ink=False)
    assert resumed.state is InteractionState.WAITING_NEXT_STROKE
    assert resumed.progress == pytest.approx(0.0)
    assert len(resumed.completed_strokes) == 1

    # Hot-update commit_timeout_s to 0.3s while moving slightly -> fires at +0.3s
    mech.update_config(load_config(overrides={"m1_dwell": {"commit_timeout_s": 0.3}}))
    charging = mech.update(_hover(0.56, 0.50, t2 + 1.05), timestamp_s=t2 + 1.05)
    assert charging.state is InteractionState.WAITING_NEXT_STROKE
    assert charging.progress == pytest.approx(0.5)

    committed = mech.update(_hover(0.62, 0.50, t2 + 1.20), timestamp_s=t2 + 1.20)
    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 1


def test_m1_dwell_compensates_widescreen_aspect_ratio_for_isotropic_radius() -> None:
    mech = M1DwellMechanism(load_config(), aspect_ratio=16.0 / 9.0)
    assert mech.aspect_ratio == pytest.approx(16.0 / 9.0)
    mech.update(_hover(0.50, 0.50, 0.00), timestamp_s=0.00)
    # 0.025 in normalized x is 0.025 * (16/9) ~= 0.0444 > dwell_radius (0.03), so resets!
    reset = mech.update(_hover(0.525, 0.50, 0.25), timestamp_s=0.25)
    assert reset.state is InteractionState.HOVER
    assert reset.progress == pytest.approx(0.0)

    # Same displacement vertically (0.025 < 0.03) stays inside isotropic circle and charges dwell
    mech.update(_hover(0.50, 0.50, 1.00), timestamp_s=1.00)
    vertical = mech.update(_hover(0.50, 0.525, 1.25), timestamp_s=1.25)
    assert vertical.state is InteractionState.DWELL_START
    assert vertical.progress > 0.0


def test_continuous_60fps_motion_stays_inking_without_dwell_end_flicker() -> None:
    config = load_config()
    mech = M1DwellMechanism(config)
    dt = 1.0 / 60.0

    # Dwell to enter INKING at (0.20, 0.50)
    mech.update(_hover(0.20, 0.50, 0.00), timestamp_s=0.00)
    start_snap = mech.update(_hover(0.20, 0.50, 0.45), timestamp_s=0.45)
    assert start_snap.state is InteractionState.INKING

    # Move continuously at 60 FPS with sub-dwell_radius per-frame steps (0.008 < 0.03)
    # that cumulatively cross dwell_radius within < 0.08s: must stay INKING cleanly.
    t = 0.45
    x = 0.20
    for _ in range(28):
        t += dt
        x += 0.008
        snap = mech.update(_hover(x, 0.50, t), timestamp_s=t)
        assert snap.state is InteractionState.INKING
        assert snap.progress == pytest.approx(0.0)

    # Pausing at the end >= 0.08s enters DWELL_END and finishes at dwell_end_s (0.45s)
    before_grace = mech.update(_hover(x, 0.50, t + 0.05), timestamp_s=t + 0.05)
    assert before_grace.state is InteractionState.INKING

    charging_end = mech.update(_hover(x, 0.50, t + 0.12), timestamp_s=t + 0.12)
    assert charging_end.state is InteractionState.DWELL_END
    assert charging_end.progress == pytest.approx(0.12 / 0.45)

    finished = mech.update(_hover(x, 0.50, t + 0.45), timestamp_s=t + 0.45)
    assert finished.state is InteractionState.WAITING_NEXT_STROKE
    assert len(finished.completed_strokes) == 1
