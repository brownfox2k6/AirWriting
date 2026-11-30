"""Unit tests for dual-coded visual feedback styles and stroke-order color palette."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter

from airwriting.interaction.state_machine import InteractionState
from airwriting.ui.visual_feedback import (
    STATE_VISUAL_STYLES,
    STROKE_COLOR_PALETTE,
    CursorShape,
    draw_dual_coded_cursor,
    draw_stroke_polyline,
    get_state_style,
    stroke_color,
    stroke_color_rgb,
)


def test_every_interaction_state_has_unique_dual_coded_style() -> None:
    assert set(STATE_VISUAL_STYLES.keys()) == set(InteractionState)

    visible_states = [s for s in InteractionState if s is not InteractionState.OUT_OF_RANGE]
    styles = [get_state_style(state) for state in visible_states]

    # Color, shape, and label must each be strictly distinct across all visible states
    assert len({style.color_rgb for style in styles}) == len(visible_states)
    assert len({style.shape for style in styles}) == len(visible_states)
    assert len({style.label for style in styles}) == len(visible_states)
    assert all(style.shape is not CursorShape.HIDDEN for style in styles)

    # OUT_OF_RANGE must hide cursor
    out_style = get_state_style(InteractionState.OUT_OF_RANGE)
    assert out_style.shape is CursorShape.HIDDEN
    assert out_style.pen_style is Qt.PenStyle.NoPen


def test_spec_labels_and_progress_flags_match_issue_11() -> None:
    expected_labels = {
        InteractionState.HOVER: "HOVER",
        InteractionState.DWELL_START: "NẠP DWELL",
        InteractionState.INKING: "ĐANG VIẾT",
        InteractionState.DWELL_END: "NHẤC BÚT",
        InteractionState.WAITING_NEXT_STROKE: "CHỜ NÉT TIẾP",
        InteractionState.COMMIT_HOLD: "GIỮ ĐỂ CHỐT",
        InteractionState.COMMITTED: "ĐÃ CHỐT",
    }
    for state, label in expected_labels.items():
        assert get_state_style(state).label == label

    progress_states = {
        InteractionState.DWELL_START,
        InteractionState.DWELL_END,
        InteractionState.WAITING_NEXT_STROKE,
        InteractionState.COMMIT_HOLD,
    }
    for state in InteractionState:
        assert get_state_style(state).show_progress is (state in progress_states)


def test_stroke_color_palette_has_at_least_four_distinct_colors_and_wraps_safely() -> None:
    assert len(STROKE_COLOR_PALETTE) >= 4
    assert len(set(STROKE_COLOR_PALETTE)) == len(STROKE_COLOR_PALETTE)

    first_four = [stroke_color_rgb(i) for i in range(4)]
    assert len(set(first_four)) == 4

    # Wraps cleanly for strokes >= 4
    assert stroke_color_rgb(4) == stroke_color_rgb(0)
    assert stroke_color_rgb(5) == stroke_color_rgb(1)
    qcolor = stroke_color(0)
    assert isinstance(qcolor, QColor)
    assert (qcolor.red(), qcolor.green(), qcolor.blue()) == STROKE_COLOR_PALETTE[0]


def test_draw_stroke_polyline_and_dual_coded_cursor_render_offscreen_pixels() -> None:
    bg = QColor(18, 20, 24)
    image = QImage(240, 160, QImage.Format.Format_ARGB32)
    image.fill(bg)

    painter = QPainter(image)
    draw_stroke_polyline(
        painter,
        [QPointF(20.0, 40.0), QPointF(140.0, 40.0)],
        stroke_index=0,
        is_active=False,
    )
    draw_stroke_polyline(
        painter,
        [QPointF(20.0, 100.0), QPointF(140.0, 100.0)],
        stroke_index=1,
        is_active=True,
    )
    for state in InteractionState:
        draw_dual_coded_cursor(painter, QPointF(160.0, 80.0), state, progress=0.65)
    painter.end()

    # Midpoint of stroke 0 and stroke 1 must match their respective palette colors
    c0 = image.pixelColor(80, 40)
    c1 = image.pixelColor(80, 100)
    assert (c0.red(), c0.green(), c0.blue()) == stroke_color_rgb(0)
    assert (c1.red(), c1.green(), c1.blue()) == stroke_color_rgb(1)
    assert c0 != c1

    # Start-point marker at (20, 40) renders visibly over the background
    assert image.pixelColor(20, 40) != bg
