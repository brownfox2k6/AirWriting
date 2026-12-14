"""Unit tests for GorillaArmMonitor and PersonalConfusionTracker adaptive HCI helpers."""

from __future__ import annotations

import pytest

from airwriting.interaction.fatigue import GorillaArmMonitor, PersonalConfusionTracker


def test_gorilla_arm_monitor_tracks_active_rest_and_clamps_steps() -> None:
    monitor = GorillaArmMonitor(warn_after_s=10.0, rest_reset_s=2.0, max_dt_s=5.0)

    # First frame initializes clock without advancing active time
    s0 = monitor.update(True, 1.0)
    assert s0.active_s == pytest.approx(0.0)
    assert s0.should_suggest_rest is False
    assert s0.prompt_count == 0

    # Advancing hand present triggers soft fatigue warning at >= 10s
    s1 = monitor.update(True, 6.0)
    assert s1.active_s == pytest.approx(5.0)
    assert s1.should_suggest_rest is False

    # Large gap (100s) gets clamped to max_dt_s (5.0s) so idle camera hiccups don't spike
    s2 = monitor.update(True, 106.0)
    assert s2.active_s == pytest.approx(10.0)
    assert s2.should_suggest_rest is True
    assert s2.prompt_count == 1
    assert "nghỉ" in s2.message.lower()

    # Non-increasing timestamp cannot corrupt timers
    s_back = monitor.update(True, 100.0)
    assert s_back.active_s == pytest.approx(10.0)
    assert s_back.prompt_count == 1

    # Lowering hand < rest_reset_s does not yet clear the active streak
    s_short_rest = monitor.update(False, 107.0)
    assert s_short_rest.rest_s == pytest.approx(1.0)
    assert s_short_rest.should_suggest_rest is True

    # Resting >= rest_reset_s resets active streak while preserving total_active_s & prompt_count
    s_rested = monitor.update(False, 108.5)
    assert s_rested.active_s == pytest.approx(0.0)
    assert s_rested.should_suggest_rest is False
    assert s_rested.prompt_count == 1
    assert s_rested.total_active_s == pytest.approx(10.0)
    assert s_rested.message == ""

    with pytest.raises(ValueError):
        GorillaArmMonitor(warn_after_s=0.0)
    with pytest.raises(ValueError):
        GorillaArmMonitor(rest_reset_s=-1.0)


def test_personal_confusion_tracker_surfaces_hint_after_repeated_corrections() -> None:
    tracker = PersonalConfusionTracker(min_repeats=2)

    assert tracker.record_correction("0", "0") == 0
    assert tracker.record_correction("0", "O") == 1
    assert tracker.pair_count("0", "o") == 1
    assert tracker.adaptive_hint_for("0", ["O", "Q"]) == ""

    assert tracker.record_correction("0", "o") == 2
    hint = tracker.adaptive_hint_for("0", ["O", "Q"])
    assert "'0' → 'O'" in hint
    assert "2 lần" in hint

    # Also resolves prior mistake when queried on the predicted label alone
    assert "'0' → 'O'" in tracker.adaptive_hint_for("0")

    tracker.reset()
    assert tracker.pair_count("0", "O") == 0
    assert tracker.adaptive_hint_for("0", ["O"]) == ""

    with pytest.raises(ValueError):
        PersonalConfusionTracker(min_repeats=0)
