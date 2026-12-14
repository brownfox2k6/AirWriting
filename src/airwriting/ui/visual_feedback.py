"""Dual-coded visual feedback styles and stroke-order color palette to prevent Mode Errors.

Shared across ``CameraViewWidget`` and downstream XAI visualizers (Issue #21) so every
``InteractionState`` is distinguished simultaneously by color, shape/line style, and text
label (colorblind-accessible), and strokes 1..4+ share one consistent color palette.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from PyQt6.QtCore import QPointF, QRect, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF

from airwriting.interaction.state_machine import InteractionState

# Colorblind-friendly, high-contrast stroke-order RGB palette shared with XAI (#21):
# Stroke 1: Emerald/Teal, Stroke 2: Sky Blue, Stroke 3: Vivid Orange, Stroke 4+: Violet/Pink
STROKE_COLOR_PALETTE: Final[tuple[tuple[int, int, int], ...]] = (
    (16, 214, 146),
    (56, 189, 248),
    (251, 146, 60),
    (232, 121, 249),
)


class CursorShape(StrEnum):
    """Distinct geometric cursor shapes for dual-coded Mode Error prevention."""

    HIDDEN = "hidden"
    HOLLOW_RING = "hollow_ring"
    PROGRESS_RING_IN = "progress_ring_in"
    FILLED_DOT_GLOW = "filled_dot_glow"
    PROGRESS_RING_OUT = "progress_ring_out"
    DASHED_RING_COUNTDOWN = "dashed_ring_countdown"
    DOUBLE_RING_PROGRESS = "double_ring_progress"
    CONFIRMED_BURST = "confirmed_burst"


@dataclass(frozen=True)
class CursorVisualStyle:
    """Immutable dual-coded visual specification for one ``InteractionState``."""

    state: InteractionState
    color_rgb: tuple[int, int, int]
    shape: CursorShape
    pen_style: Qt.PenStyle
    label: str
    show_progress: bool = False
    fill_alpha: int = 40

    @property
    def color(self) -> QColor:
        """Return a fresh ``QColor`` for the state's primary accent color."""
        return QColor(*self.color_rgb)

    @property
    def fill_color(self) -> QColor:
        """Return a fresh translucent ``QColor`` for the cursor interior fill."""
        r, g, b = self.color_rgb
        return QColor(r, g, b, self.fill_alpha)


STATE_VISUAL_STYLES: Final[dict[InteractionState, CursorVisualStyle]] = {
    InteractionState.OUT_OF_RANGE: CursorVisualStyle(
        state=InteractionState.OUT_OF_RANGE,
        color_rgb=(148, 163, 184),
        shape=CursorShape.HIDDEN,
        pen_style=Qt.PenStyle.NoPen,
        label="NGOÀI VÙNG",
        show_progress=False,
        fill_alpha=0,
    ),
    InteractionState.HOVER: CursorVisualStyle(
        state=InteractionState.HOVER,
        color_rgb=(203, 213, 225),
        shape=CursorShape.HOLLOW_RING,
        pen_style=Qt.PenStyle.SolidLine,
        label="HOVER",
        show_progress=False,
        fill_alpha=36,
    ),
    InteractionState.DWELL_START: CursorVisualStyle(
        state=InteractionState.DWELL_START,
        color_rgb=(245, 158, 11),
        shape=CursorShape.PROGRESS_RING_IN,
        pen_style=Qt.PenStyle.SolidLine,
        label="NẠP DWELL",
        show_progress=True,
        fill_alpha=48,
    ),
    InteractionState.INKING: CursorVisualStyle(
        state=InteractionState.INKING,
        color_rgb=(34, 197, 94),
        shape=CursorShape.FILLED_DOT_GLOW,
        pen_style=Qt.PenStyle.SolidLine,
        label="ĐANG VIẾT",
        show_progress=False,
        fill_alpha=225,
    ),
    InteractionState.DWELL_END: CursorVisualStyle(
        state=InteractionState.DWELL_END,
        color_rgb=(249, 115, 22),
        shape=CursorShape.PROGRESS_RING_OUT,
        pen_style=Qt.PenStyle.DashDotLine,
        label="NHẤC BÚT",
        show_progress=True,
        fill_alpha=48,
    ),
    InteractionState.WAITING_NEXT_STROKE: CursorVisualStyle(
        state=InteractionState.WAITING_NEXT_STROKE,
        color_rgb=(250, 204, 21),
        shape=CursorShape.DASHED_RING_COUNTDOWN,
        pen_style=Qt.PenStyle.DashLine,
        label="CHỜ NÉT TIẾP",
        show_progress=True,
        fill_alpha=32,
    ),
    InteractionState.COMMIT_HOLD: CursorVisualStyle(
        state=InteractionState.COMMIT_HOLD,
        color_rgb=(56, 189, 248),
        shape=CursorShape.DOUBLE_RING_PROGRESS,
        pen_style=Qt.PenStyle.SolidLine,
        label="GIỮ ĐỂ CHỐT",
        show_progress=True,
        fill_alpha=56,
    ),
    InteractionState.COMMITTED: CursorVisualStyle(
        state=InteractionState.COMMITTED,
        color_rgb=(59, 130, 246),
        shape=CursorShape.CONFIRMED_BURST,
        pen_style=Qt.PenStyle.SolidLine,
        label="ĐÃ CHỐT",
        show_progress=False,
        fill_alpha=180,
    ),
}

_CASING_COLOR_RGB: Final[tuple[int, int, int, int]] = (12, 16, 24, 215)
_BADGE_BG_RGBA: Final[tuple[int, int, int, int]] = (18, 20, 24, 205)


def stroke_color_rgb(index: int) -> tuple[int, int, int]:
    """Return the RGB tuple for 0-based stroke ``index``, wrapping safely for strokes 4+."""
    return STROKE_COLOR_PALETTE[index % len(STROKE_COLOR_PALETTE)]


def stroke_color(index: int) -> QColor:
    """Return a fresh ``QColor`` for 0-based stroke ``index``, wrapping safely for strokes 4+."""
    return QColor(*stroke_color_rgb(index))


def get_state_style(state: InteractionState) -> CursorVisualStyle:
    """Look up the dual-coded ``CursorVisualStyle`` for a given ``InteractionState``."""
    return STATE_VISUAL_STYLES[state]


def draw_stroke_polyline(
    painter: QPainter,
    points: Sequence[QPointF],
    *,
    stroke_index: int,
    is_active: bool = False,
) -> None:
    """Draw one independent stroke polyline with 2-layer contrast and a start-point marker."""
    if len(points) < 2:
        return

    color = stroke_color(stroke_index)
    width = 5.0 if is_active else 4.0
    polyline = QPolygonF(points)

    # Dark outer casing ensures Figure-Ground readability over live webcam video frames
    casing_pen = QPen(QColor(*_CASING_COLOR_RGB), width + 3.0)
    casing_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    casing_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(casing_pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPolyline(polyline)

    ink_pen = QPen(color, width)
    ink_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    ink_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(ink_pen)
    painter.drawPolyline(polyline)

    # Start-point circular marker showing where the stroke began (direction cue)
    start = points[0]
    marker_r = 5.5 if is_active else 4.5
    painter.setPen(QPen(QColor(*_CASING_COLOR_RGB), 2.0))
    painter.setBrush(QColor(255, 255, 255))
    painter.drawEllipse(start, marker_r, marker_r)

    inner_r = 2.5 if is_active else 2.0
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(start, inner_r, inner_r)


def _draw_progress_arc(
    painter: QPainter,
    cx: int,
    cy: int,
    radius: int,
    color: QColor,
    progress: float,
) -> None:
    clamped = min(1.0, max(0.0, float(progress)))
    if clamped <= 0.0:
        return
    arc_pen = QPen(color, 3.0)
    arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(arc_pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawArc(
        QRect(cx - radius, cy - radius, radius * 2, radius * 2),
        90 * 16,
        -round(360 * 16 * clamped),
    )


def compute_cursor_badge_rect(
    cx: int,
    cy: int,
    badge_w: int,
    badge_h: int,
    *,
    bounds: QRect | None = None,
    offset_x: int = 22,
    prefer_left: bool = False,
    avoid_rect: QRect | None = None,
) -> QRect:
    """Place cursor status badge inside ``bounds``, flipping sides to prevent clipping/overlap."""
    right_x = cx + offset_x
    left_x = cx - offset_x - badge_w
    top_y = cy - badge_h // 2
    candidates = (left_x, right_x) if prefer_left else (right_x, left_x)

    if bounds is None:
        chosen_x = candidates[0]
        if (
            avoid_rect is not None
            and QRect(chosen_x, top_y, badge_w, badge_h).intersects(avoid_rect)
            and not QRect(candidates[1], top_y, badge_w, badge_h).intersects(avoid_rect)
        ):
            chosen_x = candidates[1]
        return QRect(chosen_x, top_y, badge_w, badge_h)

    margin_x = 4 if bounds.width() >= badge_w + 8 else 0
    margin_y = 4 if bounds.height() >= badge_h + 8 else 0
    min_x = bounds.left() + margin_x
    max_x = max(min_x, bounds.left() + bounds.width() - badge_w - margin_x)
    min_y = bounds.top() + margin_y
    max_y = max(min_y, bounds.top() + bounds.height() - badge_h - margin_y)
    chosen_y = max(min_y, min(top_y, max_y))

    fits = [cand_x for cand_x in candidates if min_x <= cand_x <= max_x]
    if avoid_rect is not None:
        non_overlapping = [
            cand_x
            for cand_x in fits
            if not QRect(cand_x, chosen_y, badge_w, badge_h).intersects(avoid_rect)
        ]
        if non_overlapping:
            return QRect(non_overlapping[0], chosen_y, badge_w, badge_h)
    if fits:
        return QRect(fits[0], chosen_y, badge_w, badge_h)

    clamped_x = max(min_x, min(candidates[0], max_x))
    return QRect(clamped_x, chosen_y, badge_w, badge_h)


def draw_dual_coded_cursor(
    painter: QPainter,
    center: QPointF,
    state: InteractionState,
    *,
    progress: float = 0.0,
    bounds: QRect | None = None,
    prefer_left: bool = False,
    avoid_rect: QRect | None = None,
) -> QRect | None:
    """Render a dual-coded cursor (color + shape/line style + progress arc + text badge)."""
    style = get_state_style(state)
    if style.shape is CursorShape.HIDDEN:
        return None

    cx, cy = round(center.x()), round(center.y())
    accent = style.color
    fill = style.fill_color

    if style.shape is CursorShape.HOLLOW_RING:
        painter.setPen(QPen(accent, 2.0, style.pen_style))
        painter.setBrush(fill)
        painter.drawEllipse(cx - 12, cy - 12, 24, 24)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(cx - 3, cy - 3, 6, 6)

    elif style.shape is CursorShape.PROGRESS_RING_IN:
        painter.setPen(QPen(accent, 2.0, style.pen_style))
        painter.setBrush(fill)
        painter.drawEllipse(cx - 12, cy - 12, 24, 24)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        painter.drawEllipse(cx - 4, cy - 4, 8, 8)
        _draw_progress_arc(painter, cx, cy, 17, accent, progress)

    elif style.shape is CursorShape.FILLED_DOT_GLOW:
        # Outer luminous ring + filled solid core so State 2 (Inking) is unmistakable
        painter.setPen(QPen(QColor(255, 255, 255, 230), 2.5, style.pen_style))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(cx - 14, cy - 14, 28, 28)

        painter.setPen(QPen(accent, 2.0))
        painter.setBrush(fill)
        painter.drawEllipse(cx - 9, cy - 9, 18, 18)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(cx - 3, cy - 3, 6, 6)

    elif style.shape is CursorShape.PROGRESS_RING_OUT:
        painter.setPen(QPen(accent, 2.0, style.pen_style))
        painter.setBrush(fill)
        painter.drawEllipse(cx - 12, cy - 12, 24, 24)
        painter.setPen(QPen(QColor(255, 255, 255), 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(cx - 4, cy - 4, 8, 8)
        _draw_progress_arc(painter, cx, cy, 17, accent, progress)

    elif style.shape is CursorShape.DASHED_RING_COUNTDOWN:
        painter.setPen(QPen(accent, 2.0, style.pen_style))
        painter.setBrush(fill)
        painter.drawEllipse(cx - 13, cy - 13, 26, 26)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        painter.drawEllipse(cx - 3, cy - 3, 6, 6)
        _draw_progress_arc(painter, cx, cy, 18, accent, progress)

    elif style.shape is CursorShape.DOUBLE_RING_PROGRESS:
        painter.setPen(QPen(accent, 2.0, style.pen_style))
        painter.setBrush(fill)
        painter.drawEllipse(cx - 10, cy - 10, 20, 20)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(cx - 15, cy - 15, 30, 30)
        _draw_progress_arc(painter, cx, cy, 20, accent, progress)

    elif style.shape is CursorShape.CONFIRMED_BURST:
        painter.setPen(QPen(QColor(255, 255, 255, 230), 2.5, style.pen_style))
        painter.setBrush(fill)
        painter.drawEllipse(cx - 15, cy - 15, 30, 30)
        # Crisp white checkmark inside the confirmation flash ring
        check_pen = QPen(QColor(255, 255, 255), 2.5)
        check_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        check_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(check_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolyline(
            QPolygonF(
                [
                    QPointF(cx - 6, cy),
                    QPointF(cx - 1, cy + 5),
                    QPointF(cx + 7, cy - 5),
                ]
            )
        )

    # Dark-backed state text badge (never relies on color alone)
    badge_font = QFont()
    badge_font.setPointSize(8)
    badge_font.setBold(True)
    painter.setFont(badge_font)
    text_width = painter.fontMetrics().horizontalAdvance(style.label)
    badge_w = max(56, text_width + 14)
    tag_rect = compute_cursor_badge_rect(
        cx,
        cy,
        badge_w,
        20,
        bounds=bounds,
        offset_x=22,
        prefer_left=prefer_left,
        avoid_rect=avoid_rect,
    )
    painter.fillRect(tag_rect, QColor(*_BADGE_BG_RGBA))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(accent, 1.0))
    painter.drawRect(tag_rect)
    painter.setPen(accent)
    painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, style.label)
    return tag_rect
