"""Unit tests for dual-coded visual feedback styles and stroke-order color palette."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRect, Qt
from PyQt6.QtGui import QColor, QImage, QPainter

from airwriting.interaction.state_machine import InteractionState
from airwriting.ui.visual_feedback import (
    STATE_VISUAL_STYLES,
    STROKE_COLOR_PALETTE,
    CursorShape,
    compute_cursor_badge_rect,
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


def test_cursor_badge_flips_inside_bounds_and_avoids_obstacle_rect() -> None:
    bounds = QRect(40, 20, 400, 300)

    # Plenty of room on the right -> places badge on the right of cursor
    right_rect = compute_cursor_badge_rect(180, 140, 80, 20, bounds=bounds)
    assert right_rect.left() > 180
    assert bounds.contains(right_rect)

    # Near right ROI boundary -> flips automatically to the left of cursor within bounds
    flipped_edge = compute_cursor_badge_rect(410, 140, 80, 20, bounds=bounds)
    assert flipped_edge.right() <= bounds.right()
    assert flipped_edge.left() >= bounds.left()
    assert flipped_edge.left() < 410

    # Near right autocomplete cards (avoid_rect) -> flips left to avoid occlusion
    avoid = QRect(310, 100, 120, 120)
    flipped_avoid = compute_cursor_badge_rect(280, 140, 80, 20, bounds=bounds, avoid_rect=avoid)
    assert bounds.contains(flipped_avoid)
    assert not flipped_avoid.intersects(avoid)
    assert flipped_avoid.left() < 280

    # draw_dual_coded_cursor returns placed QRect (and None for HIDDEN)
    image = QImage(480, 360, QImage.Format.Format_ARGB32)
    image.fill(QColor(18, 20, 24))
    painter = QPainter(image)
    assert (
        draw_dual_coded_cursor(
            painter, QPointF(100.0, 100.0), InteractionState.OUT_OF_RANGE, bounds=bounds
        )
        is None
    )
    drawn = draw_dual_coded_cursor(
        painter,
        QPointF(420.0, 150.0),
        InteractionState.INKING,
        bounds=bounds,
    )
    painter.end()
    assert drawn is not None
    assert bounds.contains(drawn)
    assert drawn.left() < 420
    corner_bg = image.pixelColor(drawn.left() + 2, drawn.top() + 2)
    assert corner_bg.red() < 80 and corner_bg.green() < 80 and corner_bg.blue() < 80
