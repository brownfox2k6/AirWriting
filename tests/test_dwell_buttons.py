"""Pure-Python TDD tests for virtual Dwell buttons, suppress_ink zone, and OutputTextBuffer."""

from __future__ import annotations

import sys

import pytest

from airwriting.ui.dwell_buttons import (
    DEFAULT_CLEAR_ALL_DWELL_S,
    DwellButtonController,
    DwellButtonId,
    DwellButtonRegion,
    OutputTextBuffer,
    default_demo_dwell_durations,
    default_dwell_buttons,
)


def _center(region: DwellButtonRegion) -> tuple[float, float]:
    return ((region.x_min + region.x_max) / 2.0, (region.y_min + region.y_max) / 2.0)


def test_dwell_buttons_module_is_pure_python_without_pyqt6() -> None:
    assert "airwriting.ui.dwell_buttons" in sys.modules
    mod = sys.modules["airwriting.ui.dwell_buttons"]
    assert not any(getattr(val, "__module__", "").startswith("PyQt6") for val in vars(mod).values())


def test_default_dwell_buttons_define_undo_backspace_clear_all_in_top_strip() -> None:
    buttons = default_dwell_buttons()
    assert [b.button_id for b in buttons] == [
        DwellButtonId.UNDO,
        DwellButtonId.BACKSPACE,
        DwellButtonId.CLEAR_ALL,
    ]
    assert buttons[0].label == "↶ Lùi nét"
    assert buttons[1].label == "⌫ Xóa chữ"
    assert buttons[2].label == "✕ Xóa mã"
    # All sit cleanly in the top outer belt (above ROI y=0.15) and do not overlap horizontally
    for idx, btn in enumerate(buttons):
        assert 0.15 <= btn.x_min < btn.x_max <= 0.85
        assert 0.0 <= btn.y_min < btn.y_max <= 0.14
        if idx > 0:
            assert buttons[idx - 1].x_max < btn.x_min


@pytest.mark.parametrize(
    ("x_min", "y_min", "x_max", "y_max"),
    [
        (-0.1, 0.02, 0.3, 0.12),
        (0.4, 0.02, 0.4, 0.12),
        (0.1, 0.15, 0.3, 0.10),
        (0.1, 0.02, float("nan"), 0.12),
    ],
)
def test_dwell_button_region_rejects_invalid_bounds(
    x_min: float, y_min: float, x_max: float, y_max: float
) -> None:
    with pytest.raises(ValueError):
        DwellButtonRegion(
            button_id="undo",
            label="Undo",
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
        )


@pytest.mark.parametrize(
    "target_id",
    [DwellButtonId.UNDO, DwellButtonId.BACKSPACE, DwellButtonId.CLEAR_ALL],
)
def test_dwell_controller_charges_progress_zero_to_one_and_triggers_each_button(
    target_id: DwellButtonId,
) -> None:
    controller = DwellButtonController(dwell_duration_s=0.5)
    region = next(r for r in controller.regions if r.button_id == target_id)
    pt = _center(region)

    s0 = controller.update(pt, timestamp_s=1.00)
    assert s0.hovered_id == target_id
    assert s0.progress == pytest.approx(0.0)
    assert s0.triggered_id is None
    assert s0.suppress_ink is True

    s1 = controller.update(pt, timestamp_s=1.25)
    assert s1.hovered_id == target_id
    assert s1.progress == pytest.approx(0.5)
    assert s1.triggered_id is None
    assert s1.suppress_ink is True

    s2 = controller.update(pt, timestamp_s=1.50)
    assert s2.hovered_id == target_id
    assert s2.progress == pytest.approx(1.0)
    assert s2.triggered_id == target_id
    assert s2.latched_id == target_id
    assert s2.suppress_ink is True


def test_dwell_latch_prevents_repeated_triggers_when_holding_undo_for_1_2s() -> None:
    controller = DwellButtonController(dwell_duration_s=0.5)
    undo_pt = _center(controller.regions[0])

    triggers: list[str] = []
    for step in range(13):  # t = 0.0, 0.1, ..., 1.2s
        state = controller.update(undo_pt, timestamp_s=step * 0.1)
        if state.triggered_id is not None:
            triggers.append(state.triggered_id)

    assert triggers == [DwellButtonId.UNDO]
    assert state.latched_id == DwellButtonId.UNDO
    assert state.progress == pytest.approx(1.0)

    # Exiting the button clears latch; re-entering and dwelling 0.5s can trigger again
    exited = controller.update((0.50, 0.50), timestamp_s=1.30)
    assert exited.hovered_id is None
    assert exited.latched_id is None
    assert exited.suppress_ink is False

    controller.update(undo_pt, timestamp_s=1.40)
    retriggered = controller.update(undo_pt, timestamp_s=1.90)
    assert retriggered.triggered_id == DwellButtonId.UNDO


def test_leaving_button_early_or_switching_buttons_resets_progress() -> None:
    controller = DwellButtonController(dwell_duration_s=0.5)
    undo_pt = _center(controller.regions[0])
    clear_pt = _center(controller.regions[1])

    controller.update(undo_pt, timestamp_s=0.00)
    charging = controller.update(undo_pt, timestamp_s=0.30)
    assert charging.progress == pytest.approx(0.6)

    # Moving to canvas before 0.5s cancels without firing
    canceled = controller.update((0.50, 0.60), timestamp_s=0.35)
    assert canceled.hovered_id is None
    assert canceled.progress == pytest.approx(0.0)
    assert canceled.triggered_id is None

    # Moving directly from Undo (0.3s) to Backspace starts Backspace fresh at 0.0
    controller.update(undo_pt, timestamp_s=1.00)
    controller.update(undo_pt, timestamp_s=1.30)
    switched = controller.update(clear_pt, timestamp_s=1.35)
    assert switched.hovered_id == DwellButtonId.BACKSPACE
    assert switched.progress == pytest.approx(0.0)
    assert switched.triggered_id is None

    halfway = controller.update(clear_pt, timestamp_s=1.60)
    assert halfway.progress == pytest.approx(0.5)
    assert halfway.triggered_id is None


def test_button_zone_suppresses_ink_and_handles_non_finite_and_cooldown() -> None:
    controller = DwellButtonController(dwell_duration_s=0.5, cooldown_s=0.3)
    undo_pt = _center(controller.regions[0])
    # Gap between Undo and Clear in the top strip
    gap_x = (controller.regions[0].x_max + controller.regions[1].x_min) / 2.0
    gap_pt = (gap_x, 0.08)

    assert controller.is_point_in_button_zone(undo_pt) is True
    assert controller.is_point_in_button_zone(gap_pt) is True
    assert controller.is_point_in_button_zone((0.50, 0.50)) is False
    assert controller.is_point_in_button_zone(None) is False
    assert controller.is_point_in_button_zone((float("nan"), 0.05)) is False

    gap_state = controller.update(gap_pt, timestamp_s=0.0)
    assert gap_state.hovered_id is None
    assert gap_state.suppress_ink is True

    # Trigger Undo at t=0.5, exit at t=0.55, re-enter at t=0.60 (still inside 0.3s cooldown)
    controller.update(undo_pt, timestamp_s=0.0)
    assert controller.update(undo_pt, timestamp_s=0.5).triggered_id == DwellButtonId.UNDO
    controller.update((0.50, 0.50), timestamp_s=0.55)
    during_cooldown = controller.update(undo_pt, timestamp_s=0.70)
    assert during_cooldown.progress == pytest.approx(0.0)
    assert during_cooldown.triggered_id is None

    # After cooldown expires (t=0.80), charging starts fresh from t=0.85 (not t=0.70)
    after_cooldown = controller.update(undo_pt, timestamp_s=0.85)
    assert after_cooldown.progress == pytest.approx(0.0)
    assert after_cooldown.triggered_id is None
    halfway_after = controller.update(undo_pt, timestamp_s=1.10)
    assert halfway_after.progress == pytest.approx(0.5)
    assert halfway_after.triggered_id is None

    # Non-finite input resets cleanly with suppress_ink=False
    bad = controller.update((float("inf"), 0.05), timestamp_s=1.2)
    assert bad.hovered_id is None
    assert bad.suppress_ink is False


def test_output_text_buffer_append_backspace_and_clear() -> None:
    buf = OutputTextBuffer()
    assert buf.text == ""
    assert buf.is_empty is True
    assert buf.backspace() is False

    buf.append("A")
    buf.append("1")
    buf.append("B")
    assert buf.text == "A1B"
    assert buf.is_empty is False

    assert buf.backspace() is True
    assert buf.text == "A1"

    buf.clear()
    assert buf.text == ""
    assert buf.is_empty is True


def test_risk_tiered_per_button_dwell_durations_require_longer_hold_for_clear_all() -> None:
    controller = DwellButtonController(
        dwell_duration_s=0.5,
        per_button_durations=default_demo_dwell_durations(),
    )
    assert controller.duration_for(DwellButtonId.UNDO) == pytest.approx(0.5)
    assert controller.duration_for(DwellButtonId.BACKSPACE) == pytest.approx(0.5)
    assert controller.duration_for(DwellButtonId.CLEAR_ALL) == pytest.approx(
        DEFAULT_CLEAR_ALL_DWELL_S
    )

    undo_pt = _center(controller.regions[0])
    clear_pt = _center(controller.regions[2])

    # Undo still triggers at 0.50s
    controller.update(undo_pt, timestamp_s=1.00)
    assert controller.update(undo_pt, timestamp_s=1.50).triggered_id == DwellButtonId.UNDO

    # Exit and wait past cooldown, then hover CLEAR_ALL: must NOT trigger at 0.50s or 0.80s
    controller.update((0.50, 0.50), timestamp_s=1.60)
    controller.update(clear_pt, timestamp_s=2.00)
    at_half = controller.update(clear_pt, timestamp_s=2.50)
    assert at_half.triggered_id is None
    assert at_half.progress == pytest.approx(0.5 / DEFAULT_CLEAR_ALL_DWELL_S)
    at_080 = controller.update(clear_pt, timestamp_s=2.80)
    assert at_080.triggered_id is None
    assert at_080.progress < 1.0

    # Holding through DEFAULT_CLEAR_ALL_DWELL_S (0.95s) triggers CLEAR_ALL cleanly
    fired = controller.update(clear_pt, timestamp_s=2.95)
    assert fired.triggered_id == DwellButtonId.CLEAR_ALL
    assert fired.progress == pytest.approx(1.0)

    # Region-level dwell_duration_s override & validation
    custom_region = DwellButtonRegion(
        button_id="danger",
        label="Danger",
        x_min=0.1,
        y_min=0.02,
        x_max=0.3,
        y_max=0.12,
        dwell_duration_s=1.2,
    )
    custom_ctrl = DwellButtonController((custom_region,), dwell_duration_s=0.5)
    assert custom_ctrl.duration_for("danger") == pytest.approx(1.2)
    with pytest.raises(ValueError):
        DwellButtonRegion("bad", "Bad", 0.1, 0.02, 0.3, 0.12, dwell_duration_s=0.0)
    with pytest.raises(ValueError):
        DwellButtonController(per_button_durations={DwellButtonId.CLEAR_ALL: -0.5})
    with pytest.raises(ValueError):
        DwellButtonController(per_button_durations={DwellButtonId.CLEAR_ALL: True})


def test_dwell_controller_supports_dynamic_button_label_and_idle_state() -> None:
    controller = DwellButtonController(dwell_duration_s=0.5)
    controller.set_button_label(DwellButtonId.UNDO, "↶ Khôi phục")
    with pytest.raises(KeyError):
        controller.set_button_label("missing_id", "X")
    idle = controller.current_idle_state()
    assert idle.hovered_id is None
    assert idle.progress == 0.0
    assert idle.regions[0].label == "↶ Khôi phục"
