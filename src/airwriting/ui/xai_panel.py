"""Lightweight XAI trajectory comparison panel (user normalized strokes vs canonical reference)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final, cast

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from airwriting.config import AppConfig, load_config
from airwriting.core.trajectory import CharacterSample, Stroke
from airwriting.recognition.starter_templates import get_reference_template
from airwriting.ui.visual_feedback import STROKE_COLOR_PALETTE, stroke_color

NormalizedStroke = tuple[tuple[float, float], ...]

_DEFAULT_PADDING: Final[float] = 0.14
_CANVAS_BG_RGB: Final[tuple[int, int, int]] = (15, 23, 42)
_REF_COLOR: Final[QColor] = QColor(148, 163, 184, 120)
_CASING_COLOR: Final[QColor] = QColor(2, 6, 23, 210)


def normalize_strokes_aspect_preserving(
    strokes: Sequence[Stroke],
    *,
    padding: float = _DEFAULT_PADDING,
) -> tuple[NormalizedStroke, ...]:
    """Normalize multi-stroke points into ``[padding, 1 - padding]^2`` keeping aspect ratio.

    Centers the bounding box at ``(0.5, 0.5)`` and scales uniformly by ``max(width, height)`` so
    narrow characters such as ``1``, ``I``, and ``L`` keep their proportions without distortion.
    """
    if (
        isinstance(padding, bool)
        or not isinstance(padding, (int, float))
        or not math.isfinite(padding)
        or not (0.0 <= float(padding) < 0.5)
    ):
        raise ValueError(f"padding must be finite and in [0.0, 0.5), got {padding!r}")

    if not strokes:
        return ()

    all_points: list[tuple[float, float]] = []
    raw_strokes: list[list[tuple[float, float]]] = []
    for stroke in strokes:
        if not stroke.points:
            raise ValueError("Each stroke must contain at least one point")
        pts: list[tuple[float, float]] = []
        for pt in stroke.points:
            x, y = float(pt.x), float(pt.y)
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("Stroke coordinates must contain finite numbers")
            pts.append((x, y))
            all_points.append((x, y))
        raw_strokes.append(pts)

    xs = [pt[0] for pt in all_points]
    ys = [pt[1] for pt in all_points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    span = max(max_x - min_x, max_y - min_y)
    usable = 1.0 - 2.0 * float(padding)

    if span <= 1e-9:
        return tuple(tuple((0.5, 0.5) for _ in stroke_pts) for stroke_pts in raw_strokes)

    scale = usable / span
    return tuple(
        tuple((0.5 + (x - cx) * scale, 0.5 + (y - cy) * scale) for x, y in stroke_pts)
        for stroke_pts in raw_strokes
    )


def _to_canvas_points(
    normalized_stroke: NormalizedStroke,
    square_rect: QRectF,
) -> list[QPointF]:
    return [
        QPointF(
            square_rect.left() + x * square_rect.width(),
            square_rect.top() + y * square_rect.height(),
        )
        for x, y in normalized_stroke
    ]


def _draw_start_marker(painter: QPainter, start: QPointF, color: QColor) -> None:
    painter.setPen(QPen(_CASING_COLOR, 1.5))
    painter.setBrush(QColor(255, 255, 255))
    painter.drawEllipse(start, 4.2, 4.2)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(start, 2.2, 2.2)


def _draw_direction_arrow(painter: QPainter, points: Sequence[QPointF], color: QColor) -> None:
    """Draw a filled directional arrowhead at the end of a stroke when geometry allows."""
    if len(points) < 2:
        return
    tip = points[-1]
    tail: QPointF | None = None
    for candidate in reversed(points[:-1]):
        if math.hypot(tip.x() - candidate.x(), tip.y() - candidate.y()) >= 1.5:
            tail = candidate
            break
    if tail is None:
        return

    angle = math.atan2(tip.y() - tail.y(), tip.x() - tail.x())
    arrow_len = 8.5
    spread = math.pi / 6.0
    wing_left = QPointF(
        tip.x() - arrow_len * math.cos(angle - spread),
        tip.y() - arrow_len * math.sin(angle - spread),
    )
    wing_right = QPointF(
        tip.x() - arrow_len * math.cos(angle + spread),
        tip.y() - arrow_len * math.sin(angle + spread),
    )
    triangle = QPolygonF([tip, wing_left, wing_right])
    painter.setPen(QPen(_CASING_COLOR, 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.setBrush(color)
    painter.drawPolygon(triangle)


def _draw_reference_strokes(
    painter: QPainter,
    square: QRectF,
    reference_strokes: tuple[NormalizedStroke, ...],
) -> None:
    ref_pen = QPen(_REF_COLOR, 4.0, Qt.PenStyle.DashLine)
    ref_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    ref_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    for norm_stroke in reference_strokes:
        pts = _to_canvas_points(norm_stroke, square)
        if len(pts) >= 2:
            painter.setPen(ref_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(QPolygonF(pts))
        if pts:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(203, 213, 225, 130))
            painter.drawEllipse(pts[0], 3.0, 3.0)


def _draw_user_strokes(
    painter: QPainter,
    square: QRectF,
    user_strokes: tuple[NormalizedStroke, ...],
) -> None:
    for stroke_idx, norm_stroke in enumerate(user_strokes):
        pts = _to_canvas_points(norm_stroke, square)
        if not pts:
            continue
        color = stroke_color(stroke_idx)
        if len(pts) >= 2:
            polyline = QPolygonF(pts)
            casing_pen = QPen(_CASING_COLOR, 4.6)
            casing_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            casing_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(casing_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(polyline)

            ink_pen = QPen(color, 2.6)
            ink_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            ink_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(ink_pen)
            painter.drawPolyline(polyline)

        _draw_start_marker(painter, pts[0], color)
        _draw_direction_arrow(painter, pts, color)


def _paint_comparison_canvas(
    painter: QPainter,
    bounds: QRectF,
    user_strokes: tuple[NormalizedStroke, ...],
    reference_strokes: tuple[NormalizedStroke, ...],
) -> None:
    """Shared painter routine used both on-screen and for offscreen ``QImage`` tests."""
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.fillRect(bounds, QColor(*_CANVAS_BG_RGB))

    side = max(20.0, min(bounds.width(), bounds.height()) - 8.0)
    square = QRectF(
        bounds.center().x() - side / 2.0,
        bounds.center().y() - side / 2.0,
        side,
        side,
    )

    painter.setPen(QPen(QColor(51, 65, 85), 1.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(square, 6.0, 6.0)

    # Subtle center crosshair helps judge stroke placement and symmetry
    guide_pen = QPen(QColor(51, 65, 85, 110), 1.0, Qt.PenStyle.DotLine)
    painter.setPen(guide_pen)
    painter.drawLine(
        QPointF(square.center().x(), square.top() + 4.0),
        QPointF(square.center().x(), square.bottom() - 4.0),
    )
    painter.drawLine(
        QPointF(square.left() + 4.0, square.center().y()),
        QPointF(square.right() - 4.0, square.center().y()),
    )

    if not user_strokes and not reference_strokes:
        painter.setPen(QColor(148, 163, 184))
        font = QFont()
        font.setPointSize(9)
        painter.setFont(font)
        painter.drawText(
            square.adjusted(8.0, 8.0, -8.0, -8.0),
            int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
            "Chốt ký tự để xem đối chiếu quỹ đạo.",
        )
        return

    _draw_reference_strokes(painter, square, reference_strokes)
    _draw_user_strokes(painter, square, user_strokes)


def _stroke_span(strokes: tuple[NormalizedStroke, ...]) -> tuple[float, float]:
    xs = [pt[0] for stroke in strokes for pt in stroke]
    ys = [pt[1] for stroke in strokes for pt in stroke]
    if not xs or not ys:
        return (0.0, 0.0)
    return (max(xs) - min(xs), max(ys) - min(ys))


def analyze_trajectory_guidance(
    user_strokes: tuple[NormalizedStroke, ...],
    reference_strokes: tuple[NormalizedStroke, ...],
    *,
    reference_label: str,
    confidence: float | None,
    user_stroke_count: int,
    ref_stroke_count: int,
    was_corrected: bool = False,
) -> str:
    """Generate actionable Vietnamese coaching feedback comparing user vs template geometry."""
    if not user_strokes or not reference_strokes:
        return ""

    if user_stroke_count < ref_stroke_count:
        missing = ref_stroke_count - user_stroke_count
        return (
            f"Thiếu {missing} nét so với mẫu '{reference_label}' ({user_stroke_count}/"
            f"{ref_stroke_count}) — chụm ngón viết thêm nét còn lại."
        )
    if user_stroke_count > ref_stroke_count:
        return (
            f"Dư nét so với mẫu '{reference_label}' ({user_stroke_count}/{ref_stroke_count}) "
            "— mở ngón gọn hơn để tránh ngắt quãng."
        )

    is_low_conf = confidence is not None and confidence < 70.0
    if len(reference_strokes) == 1 and len(user_strokes) == 1 and (is_low_conf or was_corrected):
        ref_pts = reference_strokes[0]
        usr_pts = user_strokes[0]
        if len(ref_pts) >= 2 and len(usr_pts) >= 2:
            ref_gap = math.hypot(ref_pts[0][0] - ref_pts[-1][0], ref_pts[0][1] - ref_pts[-1][1])
            usr_gap = math.hypot(usr_pts[0][0] - usr_pts[-1][0], usr_pts[0][1] - usr_pts[-1][1])
            if ref_gap <= 0.22 and usr_gap >= 0.34:
                return f"Vòng chữ '{reference_label}' chưa khép kín — nối sát điểm đầu/cuối."

    if is_low_conf or was_corrected:
        uw, uh = _stroke_span(user_strokes)
        rw, rh = _stroke_span(reference_strokes)
        if min(uw, uh, rw, rh) >= 0.12:
            ratio_diff = (uw / uh) / (rw / rh)
            if ratio_diff >= 1.75:
                return f"Nét chữ hơi dẹt ngang so với mẫu '{reference_label}' — kéo cao hơn chút."
            if ratio_diff <= 0.57:
                return f"Nét chữ hơi hẹp ngang so với mẫu '{reference_label}' — mở rộng ngang."

    if was_corrected:
        return f"Đã đổi sang '{reference_label}' — đối chiếu nét đứt để chỉnh độ nghiêng/bo góc."
    if is_low_conf:
        return (
            f"Độ tin cậy thấp — đối chiếu nét đứt '{reference_label}' hoặc chọn Top-3 ở đáy khung."
        )
    return f"✓ Đủ {ref_stroke_count} nét · Quỹ đạo khớp tốt với mẫu '{reference_label}'."


class _XAICanvasWidget(QWidget):
    """Square drawing surface rendering user strokes overlaid on canonical template strokes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        self._user_strokes: tuple[NormalizedStroke, ...] = ()
        self._reference_strokes: tuple[NormalizedStroke, ...] = ()
        self.setFixedSize(160, 160)

    def set_strokes(
        self,
        user_strokes: tuple[NormalizedStroke, ...],
        reference_strokes: tuple[NormalizedStroke, ...],
    ) -> None:
        self._user_strokes = user_strokes
        self._reference_strokes = reference_strokes
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        del event
        painter = QPainter(self)
        _paint_comparison_canvas(
            painter,
            QRectF(self.rect()),
            self._user_strokes,
            self._reference_strokes,
        )
        painter.end()


class XAIExplainPanel(QWidget):
    """Sidebar panel showing aspect-preserving user vs canonical trajectory overlay."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(cast(Any, parent))
        self._config: AppConfig = load_config() if config is None else config
        self._user_sample: CharacterSample | None = None
        self._reference_label: str | None = None
        self._reference_template: CharacterSample | None = None
        self._confidence: float | None = None
        self._user_norm: tuple[NormalizedStroke, ...] = ()
        self._ref_norm: tuple[NormalizedStroke, ...] = ()
        self._expanded: bool = True
        self._user_pinned: bool = False
        self._was_corrected: bool = False
        self._adaptive_note: str = ""

        self._summary_label = QLabel("Quỹ đạo đối chiếu", parent=self)
        self._summary_label.setWordWrap(True)
        self._summary_label.setStyleSheet("color: #E2E8F0; font-size: 12px; font-weight: 600;")

        self.toggle_button = QPushButton("Thu gọn ▾", parent=self)
        self.toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_button.setStyleSheet(
            "QPushButton { background-color: #0F172A; color: #93C5FD; "
            "border: 1px solid #334155; border-radius: 6px; padding: 3px 8px; "
            "font-size: 11px; font-weight: 600; } "
            "QPushButton:hover { border-color: #38BDF8; color: #E2E8F0; }"
        )
        self.toggle_button.clicked.connect(
            lambda: self.set_expanded(not self._expanded, user_action=True)
        )

        self._details_container = QWidget(self)
        self._canvas = _XAICanvasWidget(parent=self)
        self._legend_chips: list[QLabel] = []
        self._guidance_label = QLabel("", parent=self._details_container)
        self._guidance_label.setWordWrap(True)
        self._guidance_label.setStyleSheet(
            "background-color: #0F172A; color: #CBD5E1; border: 1px solid #334155; "
            "border-radius: 6px; padding: 5px 7px; font-size: 11px;"
        )
        self._guidance_label.setVisible(False)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        self._build_layout()
        self.set_expanded(True)

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        card = QFrame(self)
        card.setStyleSheet(
            "QFrame#xaiCard { background-color: #1E293B; border: 1px solid #334155; "
            "border-radius: 10px; }"
        )
        card.setObjectName("xaiCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)
        header_row.addWidget(self._summary_label, stretch=1)
        header_row.addWidget(self.toggle_button)
        layout.addLayout(header_row)

        details_layout = QVBoxLayout(self._details_container)
        details_layout.setContentsMargins(0, 2, 0, 0)
        details_layout.setSpacing(6)
        details_layout.addWidget(self._canvas, alignment=Qt.AlignmentFlag.AlignHCenter)

        legend_pill = QFrame(self._details_container)
        legend_pill.setStyleSheet(
            "QFrame { background-color: #0F172A; border: 1px solid #1E293B; border-radius: 6px; }"
        )
        legend_row = QHBoxLayout(legend_pill)
        legend_row.setContentsMargins(8, 3, 8, 3)
        legend_row.setSpacing(6)
        for idx, (r, g, b) in enumerate(STROKE_COLOR_PALETTE, start=1):
            label_suffix = "+" if idx == len(STROKE_COLOR_PALETTE) else ""
            chip = QLabel(f"● Nét {idx}{label_suffix}", parent=legend_pill)
            chip.setStyleSheet(
                f"color: rgb({r}, {g}, {b}); font-size: 10px; font-weight: bold; "
                "background: transparent; border: none;"
            )
            legend_row.addWidget(chip)
            self._legend_chips.append(chip)
        ref_chip = QLabel("┄ Mẫu chuẩn", parent=legend_pill)
        ref_chip.setStyleSheet(
            "color: #CBD5E1; font-size: 10px; background: transparent; border: none;"
        )
        legend_row.addWidget(ref_chip)
        self._legend_chips.append(ref_chip)
        legend_row.addStretch(1)
        details_layout.addWidget(legend_pill)
        details_layout.addWidget(self._guidance_label)

        layout.addWidget(self._details_container)
        root.addWidget(card)

    @property
    def is_expanded(self) -> bool:
        """Return whether the trajectory comparison canvas is currently visible."""
        return self._expanded

    @property
    def is_user_pinned(self) -> bool:
        """Return whether the user manually expanded the panel."""
        return self._user_pinned

    def set_expanded(self, expanded: bool, *, user_action: bool = False) -> None:
        """Show or collapse the trajectory comparison canvas and legend."""
        self._expanded = expanded
        if user_action:
            self._user_pinned = expanded
        self._details_container.setVisible(expanded)
        self.toggle_button.setText("Thu gọn ▾" if expanded else "Xem ▸")

    @property
    def user_sample(self) -> CharacterSample | None:
        """Return the committed user ``CharacterSample`` currently shown."""
        return self._user_sample

    @property
    def reference_label(self) -> str | None:
        """Return the label of the canonical background template currently displayed."""
        return self._reference_label

    @property
    def reference_template(self) -> CharacterSample | None:
        """Return the loaded canonical ``CharacterSample`` from starter templates (#38)."""
        return self._reference_template

    @property
    def user_normalized_strokes(self) -> tuple[NormalizedStroke, ...]:
        """Return cached aspect-normalized user strokes."""
        return self._user_norm

    @property
    def reference_normalized_strokes(self) -> tuple[NormalizedStroke, ...]:
        """Return cached aspect-normalized canonical template strokes."""
        return self._ref_norm

    @property
    def summary_text(self) -> str:
        """Return the human-readable comparison caption shown above the XAI canvas."""
        return self._summary_label.text()

    @property
    def guidance_text(self) -> str:
        """Return the actionable geometric/adaptive coaching tip below the XAI legend."""
        return self._guidance_label.text()

    @property
    def canvas(self) -> _XAICanvasWidget:
        """Return the internal square canvas widget."""
        return self._canvas

    def set_config(self, config: AppConfig) -> None:
        """Update active ``AppConfig`` and refresh loaded canonical template if any."""
        self._config = config
        if (
            self._reference_label is not None
            and self._reference_label in config.characters.all_labels
        ):
            self.set_reference_label(self._reference_label, confidence=self._confidence)

    def _load_normalized_reference(
        self, reference_label: str
    ) -> tuple[CharacterSample, tuple[NormalizedStroke, ...]]:
        template = get_reference_template(reference_label, self._config)
        return template, normalize_strokes_aspect_preserving(template.strokes)

    def _apply_reference_state(
        self,
        reference_label: str,
        template: CharacterSample,
        ref_norm: tuple[NormalizedStroke, ...],
        confidence: float | None,
    ) -> None:
        self._reference_label = reference_label
        self._reference_template = template
        self._ref_norm = ref_norm
        self._confidence = confidence

    def set_comparison(
        self,
        sample: CharacterSample,
        reference_label: str,
        *,
        confidence: float | None = None,
        was_corrected: bool = False,
        adaptive_note: str = "",
    ) -> None:
        """Update both user trajectory and canonical reference template after a Commit."""
        # Validate and normalize both inputs before mutating widget state.
        user_norm = normalize_strokes_aspect_preserving(sample.strokes)
        template, ref_norm = self._load_normalized_reference(reference_label)
        self._user_sample = sample
        self._user_norm = user_norm
        self._was_corrected = bool(was_corrected)
        self._adaptive_note = adaptive_note.strip()
        self._apply_reference_state(reference_label, template, ref_norm, confidence)
        self._update_display()

    def set_reference_label(
        self,
        reference_label: str,
        *,
        confidence: float | None = None,
        was_corrected: bool = False,
        adaptive_note: str = "",
    ) -> None:
        """Swap background canonical template while preserving the user's strokes."""
        template, ref_norm = self._load_normalized_reference(reference_label)
        self._was_corrected = bool(was_corrected)
        self._adaptive_note = adaptive_note.strip()
        self._apply_reference_state(reference_label, template, ref_norm, confidence)
        self._update_display()

    def clear(self) -> None:
        """Reset panel back to its empty placeholder state."""
        self._user_sample = None
        self._reference_label = None
        self._reference_template = None
        self._confidence = None
        self._user_norm = ()
        self._ref_norm = ()
        self._was_corrected = False
        self._adaptive_note = ""
        self._summary_label.setText("Quỹ đạo đối chiếu")
        self._guidance_label.clear()
        self._guidance_label.setVisible(False)
        self._canvas.set_strokes((), ())

    def render_canvas_image(self, size: int = 200) -> QImage:
        """Render the current trajectory comparison canvas offscreen for testing/export."""
        if size < 32:
            raise ValueError(f"size must be >= 32, got {size}")
        image = QImage(size, size, QImage.Format.Format_ARGB32)
        painter = QPainter(image)
        _paint_comparison_canvas(
            painter,
            QRectF(0.0, 0.0, float(size), float(size)),
            self._user_norm,
            self._ref_norm,
        )
        painter.end()
        return image

    def _update_display(self) -> None:
        ref_count = self._reference_template.num_strokes if self._reference_template else 0
        user_count = self._user_sample.num_strokes if self._user_sample else 0
        conf_suffix = f" ({self._confidence:.0f}%)" if self._confidence is not None else ""
        if self._user_sample is not None and self._reference_label is not None:
            self._summary_label.setText(
                f"Quỹ đạo: '{self._reference_label}'{conf_suffix} · {user_count}/{ref_count} nét"
            )
            guidance = analyze_trajectory_guidance(
                self._user_norm,
                self._ref_norm,
                reference_label=self._reference_label,
                confidence=self._confidence,
                user_stroke_count=user_count,
                ref_stroke_count=ref_count,
                was_corrected=self._was_corrected,
            )
            lines = [line for line in (self._adaptive_note, guidance) if line]
            combined = "\n".join(lines)
            self._guidance_label.setText(combined)
            self._guidance_label.setVisible(bool(combined))
        elif self._reference_label is not None:
            self._summary_label.setText(f"Quỹ đạo: '{self._reference_label}' · {ref_count} nét")
            self._guidance_label.clear()
            self._guidance_label.setVisible(False)
        else:
            self._guidance_label.clear()
            self._guidance_label.setVisible(False)
        self._canvas.set_strokes(self._user_norm, self._ref_norm)
