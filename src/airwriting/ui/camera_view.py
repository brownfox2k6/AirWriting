"""Aspect-ratio-preserving webcam viewport with Active ROI, dwell buttons, and ink canvas."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from PyQt6.QtCore import QPointF, QRect, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
)
from PyQt6.QtWidgets import QSizePolicy, QWidget

from airwriting.config import ROIConfig
from airwriting.core.roi import (
    ROIRect,
    denormalize_point_from_roi,
    fit_aspect_rect,
    roi_in_viewport,
)
from airwriting.core.tracking import TrackingResult, TrackingState
from airwriting.interaction.hand_pose import HandPose
from airwriting.interaction.state_machine import InteractionSnapshot, InteractionState
from airwriting.ui.dwell_buttons import (
    DwellButtonRegion,
    DwellButtonState,
    Top3DwellState,
)
from airwriting.ui.lab_lookup import LAB_NEW_LOOKUP_BUTTON_ID, LabLookupDwellState
from airwriting.ui.visual_feedback import draw_dual_coded_cursor, draw_stroke_polyline

OverlayRenderer = Callable[[QPainter, ROIRect, ROIRect], None]


class CameraViewWidget(QWidget):
    """Displays mirrored webcam frames with Active ROI, dwell buttons, and ink canvas."""

    dwell_button_clicked = pyqtSignal(str, arguments=["button_id"])
    top3_candidate_clicked = pyqtSignal(int, arguments=["rank_index"])
    lab_suggestion_clicked = pyqtSignal(str, arguments=["code"])
    lab_new_lookup_clicked = pyqtSignal(arguments=[])

    def __init__(self, roi: ROIConfig, *, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        self._roi = roi
        self._frame: QImage | None = None
        self._status_message: str = "Đang khởi động webcam..."
        self._overlay_renderer: OverlayRenderer | None = None
        self._tracking_result: TrackingResult | None = None
        self._hand_pose: HandPose = HandPose.UNKNOWN
        self._interaction_snapshot: InteractionSnapshot | None = None
        self._dwell_button_state: DwellButtonState | None = None
        self._top3_dwell_state: Top3DwellState | None = None
        self._lab_dwell_state: LabLookupDwellState | None = None
        self._feedback_banner: str = ""
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    @property
    def roi(self) -> ROIConfig:
        return self._roi

    @property
    def status_message(self) -> str:
        return self._status_message

    @property
    def tracking_result(self) -> TrackingResult | None:
        return self._tracking_result

    @property
    def hand_pose(self) -> HandPose:
        return self._hand_pose

    @property
    def interaction_snapshot(self) -> InteractionSnapshot | None:
        return self._interaction_snapshot

    @property
    def dwell_button_state(self) -> DwellButtonState | None:
        return self._dwell_button_state

    @property
    def top3_dwell_state(self) -> Top3DwellState | None:
        return self._top3_dwell_state

    @property
    def lab_dwell_state(self) -> LabLookupDwellState | None:
        return self._lab_dwell_state

    @property
    def feedback_banner(self) -> str:
        return self._feedback_banner

    def set_roi(self, roi: ROIConfig) -> None:
        self._roi = roi
        self.update()

    def set_frame(self, image: QImage) -> None:
        self._frame = image
        self._status_message = ""
        self.update()

    def set_tracking_result(self, result: TrackingResult | None) -> None:
        """Update the rendered fingertip tracking state and hover cursor position."""
        self._tracking_result = result
        self.update()

    def set_hand_pose(self, pose: HandPose) -> None:
        """Update the displayed M2 hand pose badge."""
        if pose is self._hand_pose:
            return
        self._hand_pose = pose
        self.update()

    def set_interaction_snapshot(self, snapshot: InteractionSnapshot | None) -> None:
        """Update the interaction state snapshot rendered on the direct multi-stroke canvas."""
        self._interaction_snapshot = snapshot
        self.update()

    def set_dwell_button_state(self, state: DwellButtonState | None) -> None:
        """Update the virtual top-edge dwell buttons and their progress indicators."""
        self._dwell_button_state = state
        self.update()

    def set_top3_dwell_state(self, state: Top3DwellState | None) -> None:
        """Update the touchless bottom-strip Top-3 candidate dwell cards."""
        self._top3_dwell_state = state
        self.update()

    def set_lab_dwell_state(self, state: LabLookupDwellState | None) -> None:
        """Update the touchless right-edge Lab Autocomplete / 'Tra mã mới' dwell cards."""
        self._lab_dwell_state = state
        self.update()

    def set_feedback_banner(self, message: str) -> None:
        """Show (or clear when empty) a short visual confirmation toast on the viewport."""
        self._feedback_banner = message
        self.update()

    def set_status_message(self, message: str) -> None:
        self._frame = None
        self._tracking_result = None
        self._hand_pose = HandPose.UNKNOWN
        self._interaction_snapshot = None
        self._top3_dwell_state = None
        self._lab_dwell_state = None
        self._feedback_banner = ""
        self._status_message = message
        self.update()

    def set_overlay_renderer(self, renderer: OverlayRenderer | None) -> None:
        """Attach an optional overlay hook `(painter, video_rect, roi_rect)` for future stages."""
        self._overlay_renderer = renderer
        self.update()

    def video_rect(self) -> ROIRect | None:
        """Return the letterboxed video rectangle inside this widget, or None if no frame."""
        if self._frame is None or self._frame.isNull():
            return None
        if self.width() <= 0 or self.height() <= 0:
            return None
        return fit_aspect_rect(
            self._frame.width(),
            self._frame.height(),
            self.width(),
            self.height(),
        )

    def active_roi_rect(self) -> ROIRect | None:
        """Return the Active ROI rectangle in widget pixel coordinates, or None if no frame."""
        v_rect = self.video_rect()
        if v_rect is None:
            return None
        return roi_in_viewport(self._roi, v_rect)

    def roi_point_to_widget_pos(self, nx: float, ny: float) -> tuple[int, int] | None:
        """Convert ROI-normalized ``(nx, ny)`` coordinates to widget pixel ``(x, y)``."""
        v_rect = self.video_rect()
        if v_rect is None:
            return None
        fx, fy = denormalize_point_from_roi(nx, ny, self._roi)
        return (round(v_rect.x + fx * v_rect.width), round(v_rect.y + fy * v_rect.height))

    def dwell_button_widget_rect(self, button_id: str) -> ROIRect | None:
        """Return widget pixel bounds for the named virtual dwell button, or None."""
        v_rect = self.video_rect()
        state = self._dwell_button_state
        if v_rect is None or state is None:
            return None
        for region in state.regions:
            if region.button_id == button_id:
                return self._region_to_widget_rect(region, v_rect)
        return None

    def feedback_banner_rect(self) -> ROIRect | None:
        """Return widget pixel bounds for the active feedback toast banner, or None."""
        if not self._feedback_banner:
            return None
        v_rect = self.video_rect()
        r_rect = self.active_roi_rect()
        if v_rect is None or r_rect is None:
            return None
        rect = self._compute_feedback_banner_rect(
            v_rect,
            r_rect,
            self._feedback_banner,
            self._feedback_banner_font(),
        )
        return ROIRect(x=rect.x(), y=rect.y(), width=rect.width(), height=rect.height())

    def cursor_widget_pos(self) -> tuple[int, int] | None:
        """Return widget pixel `(x, y)` of the hover cursor when in `State 1`, else None."""
        v_rect = self.video_rect()
        res = self._tracking_result
        if v_rect is None or res is None:
            return None
        if res.state is not TrackingState.HOVER or res.frame_point is None:
            return None
        fx, fy = res.frame_point
        return (round(v_rect.x + fx * v_rect.width), round(v_rect.y + fy * v_rect.height))

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            v_rect = self.video_rect()
            if v_rect is not None:
                pos = event.position()
                px, py = pos.x(), pos.y()
                if self._dwell_button_state is not None:
                    for region in self._dwell_button_state.regions:
                        rect = self._region_to_widget_rect(region, v_rect)
                        if rect.x <= px <= rect.right and rect.y <= py <= rect.bottom:
                            self.dwell_button_clicked.emit(region.button_id)
                            event.accept()
                            return
                if (
                    self._top3_dwell_state is not None
                    and self._top3_dwell_state.button_state is not None
                ):
                    for idx, region in enumerate(self._top3_dwell_state.button_state.regions):
                        rect = self._region_to_widget_rect(region, v_rect)
                        if rect.x <= px <= rect.right and rect.y <= py <= rect.bottom:
                            self.top3_candidate_clicked.emit(idx)
                            event.accept()
                            return
                if (
                    self._lab_dwell_state is not None
                    and self._lab_dwell_state.button_state is not None
                ):
                    for idx, region in enumerate(self._lab_dwell_state.button_state.regions):
                        rect = self._region_to_widget_rect(region, v_rect)
                        if rect.x <= px <= rect.right and rect.y <= py <= rect.bottom:
                            if region.button_id == LAB_NEW_LOOKUP_BUTTON_ID:
                                self.lab_new_lookup_clicked.emit()
                            elif idx < len(self._lab_dwell_state.suggestions):
                                self.lab_suggestion_clicked.emit(
                                    self._lab_dwell_state.suggestions[idx].code
                                )
                            event.accept()
                            return
        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent | None) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(18, 20, 24))

        v_rect = self.video_rect()
        if self._frame is not None and v_rect is not None:
            target = QRect(v_rect.x, v_rect.y, v_rect.width, v_rect.height)
            painter.drawImage(target, self._frame)

            r_rect = roi_in_viewport(self._roi, v_rect)
            self._draw_roi_overlay(painter, v_rect, r_rect)
            if self._dwell_button_state is not None:
                self._draw_dwell_buttons(painter, v_rect, self._dwell_button_state)
            if (
                self._top3_dwell_state is not None
                and self._top3_dwell_state.button_state is not None
            ):
                self._draw_dwell_buttons(
                    painter,
                    v_rect,
                    self._top3_dwell_state.button_state,
                    selected_index=self._top3_dwell_state.selected_index,
                    highlight_alternatives=self._top3_dwell_state.low_confidence,
                )
            if self._lab_dwell_state is not None and self._lab_dwell_state.button_state is not None:
                self._draw_dwell_buttons(
                    painter,
                    v_rect,
                    self._lab_dwell_state.button_state,
                )
            if self._interaction_snapshot is not None:
                self._draw_interaction_strokes(painter, v_rect, self._interaction_snapshot)
                self._draw_interaction_cursor(painter, v_rect, self._interaction_snapshot)
            else:
                self._draw_hover_cursor(painter)
            if self._feedback_banner:
                self._draw_feedback_banner(painter, v_rect, r_rect, self._feedback_banner)
            self._draw_hand_pose_badge(painter, v_rect)

            if self._overlay_renderer is not None:
                self._overlay_renderer(painter, v_rect, r_rect)
        else:
            painter.setPen(QColor(220, 224, 232))
            font = QFont()
            font.setPointSize(12)
            painter.setFont(font)
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._status_message or "Chưa có tín hiệu webcam.",
            )

        painter.end()

    def _roi_point_to_qpointf(self, nx: float, ny: float, video_rect: ROIRect) -> QPointF:
        fx, fy = denormalize_point_from_roi(nx, ny, self._roi)
        return QPointF(video_rect.x + fx * video_rect.width, video_rect.y + fy * video_rect.height)

    def _region_to_widget_rect(self, region: DwellButtonRegion, video_rect: ROIRect) -> ROIRect:
        top_left = self._roi_point_to_qpointf(region.x_min, region.y_min, video_rect)
        bottom_right = self._roi_point_to_qpointf(region.x_max, region.y_max, video_rect)
        x = round(top_left.x())
        y = round(top_left.y())
        width = max(1, round(bottom_right.x()) - x)
        height = max(1, round(bottom_right.y()) - y)
        return ROIRect(x=x, y=y, width=width, height=height)

    def _draw_dwell_buttons(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        state: DwellButtonState,
        *,
        selected_index: int | None = None,
        highlight_alternatives: bool = False,
    ) -> None:
        font = QFont()
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)

        for idx, region in enumerate(state.regions):
            rect = self._region_to_widget_rect(region, video_rect)
            qrect = QRect(rect.x, rect.y, rect.width, rect.height)
            is_hovered = state.hovered_id == region.button_id
            is_latched = state.latched_id == region.button_id
            is_selected = selected_index == idx
            is_alt_highlighted = highlight_alternatives and idx > 0 and not is_selected

            if is_selected:
                bg = QColor(6, 78, 59, 210)
            elif is_alt_highlighted:
                bg = QColor(69, 26, 3, 205)
            else:
                bg = QColor(30, 41, 59, 200) if is_hovered else QColor(15, 23, 42, 165)

            accent = QColor(16, 214, 146) if (is_latched or is_selected) else QColor(245, 158, 11)
            if is_hovered or is_selected or is_alt_highlighted:
                border = accent
            else:
                border = QColor(148, 163, 184, 200)
            painter.setBrush(bg)
            painter.setPen(
                QPen(border, 2 if (is_hovered or is_selected or is_alt_highlighted) else 1)
            )
            painter.drawRoundedRect(qrect, 6, 6)

            if is_hovered and state.progress > 0.0:
                fill_width = max(1, round(rect.width * min(1.0, max(0.0, state.progress))))
                fill_color = QColor(accent.red(), accent.green(), accent.blue(), 125)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(fill_color)
                painter.drawRoundedRect(QRect(rect.x, rect.y, fill_width, rect.height), 6, 6)

                bar_h = max(3, min(5, rect.height // 6))
                painter.fillRect(
                    QRect(rect.x, rect.bottom - bar_h, fill_width, bar_h),
                    accent,
                )

            painter.setPen(QColor(248, 250, 252))
            painter.drawText(qrect, Qt.AlignmentFlag.AlignCenter, region.label)

    @staticmethod
    def _feedback_banner_font() -> QFont:
        font = QFont()
        font.setPointSize(10)
        font.setBold(True)
        return font

    @staticmethod
    def _compute_feedback_banner_rect(
        video_rect: ROIRect,
        roi_rect: ROIRect,
        message: str,
        font: QFont,
    ) -> QRect:
        metrics = QFontMetrics(font)
        pad_x = 18
        pad_y = 6
        max_banner_w = max(120, video_rect.width - 24)
        max_text_w = max(80, max_banner_w - 2 * pad_x)
        flags = int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap)
        single_line_w = metrics.horizontalAdvance(message)
        text_bounds = metrics.boundingRect(QRect(0, 0, max_text_w, 1000), flags, message)
        needed_text_w = (
            max(text_bounds.width(), single_line_w)
            if single_line_w <= max_text_w
            else text_bounds.width()
        )
        banner_w = min(max_banner_w, max(120, needed_text_w + 2 * pad_x))
        banner_h = max(28, text_bounds.height() + 2 * pad_y)
        bx = roi_rect.x + (roi_rect.width - banner_w) // 2
        bx = max(
            video_rect.x + 12,
            min(bx, max(video_rect.x + 12, video_rect.right - 12 - banner_w)),
        )
        by = roi_rect.y + round(roi_rect.height * 0.16)
        by = min(by, max(video_rect.y + 8, video_rect.bottom - 8 - banner_h))
        return QRect(bx, by, banner_w, banner_h)

    def _draw_feedback_banner(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        roi_rect: ROIRect,
        message: str,
    ) -> None:
        font = self._feedback_banner_font()
        painter.setFont(font)

        banner_rect = self._compute_feedback_banner_rect(video_rect, roi_rect, message, font)

        painter.setBrush(QColor(16, 185, 129, 225))
        painter.setPen(QPen(QColor(236, 253, 245), 1))
        painter.drawRoundedRect(banner_rect, 6, 6)
        painter.setPen(QColor(15, 23, 42))
        painter.drawText(
            banner_rect.adjusted(10, 4, -10, -4),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            message,
        )

    def _draw_interaction_strokes(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        snapshot: InteractionSnapshot,
    ) -> None:
        # Render each stroke independently with stroke-order color & start-point marker
        for idx, stroke in enumerate(snapshot.completed_strokes):
            points = [self._roi_point_to_qpointf(pt.x, pt.y, video_rect) for pt in stroke.points]
            draw_stroke_polyline(painter, points, stroke_index=idx, is_active=False)
        if len(snapshot.active_stroke) >= 2:
            active_points = [
                self._roi_point_to_qpointf(pt.x, pt.y, video_rect) for pt in snapshot.active_stroke
            ]
            draw_stroke_polyline(
                painter,
                active_points,
                stroke_index=len(snapshot.completed_strokes),
                is_active=True,
            )

    def _draw_interaction_cursor(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        snapshot: InteractionSnapshot,
    ) -> None:
        if snapshot.state is InteractionState.OUT_OF_RANGE or snapshot.cursor_roi is None:
            return
        center = self._roi_point_to_qpointf(
            snapshot.cursor_roi[0],
            snapshot.cursor_roi[1],
            video_rect,
        )
        draw_dual_coded_cursor(painter, center, snapshot.state, progress=snapshot.progress)

    def _draw_roi_overlay(self, painter: QPainter, video_rect: ROIRect, roi_rect: ROIRect) -> None:
        # Subtle dimming outside the Active ROI within the video bounds
        shade = QColor(0, 0, 0, 85)
        vx, vy, vw = video_rect.x, video_rect.y, video_rect.width
        rx, ry, rw, rh = roi_rect.x, roi_rect.y, roi_rect.width, roi_rect.height

        painter.fillRect(QRect(vx, vy, vw, max(0, ry - vy)), shade)
        painter.fillRect(
            QRect(vx, roi_rect.bottom, vw, max(0, video_rect.bottom - roi_rect.bottom)),
            shade,
        )
        painter.fillRect(QRect(vx, ry, max(0, rx - vx), rh), shade)
        painter.fillRect(
            QRect(roi_rect.right, ry, max(0, video_rect.right - roi_rect.right), rh),
            shade,
        )

        # Crisp Active ROI border
        pen = QPen(QColor(0, 220, 130), 2)
        painter.setPen(pen)
        painter.drawRect(QRect(rx, ry, rw, rh))

        # Corner label badge (placed above ROI border when dwell buttons occupy top strip)
        badge_font = QFont()
        badge_font.setPointSize(9)
        badge_font.setBold(True)
        painter.setFont(badge_font)
        label_y = max(vy + 2, ry - 22) if self._dwell_button_state is not None else ry + 4
        label_rect = QRect(rx + 6, label_y, 110, 20)
        painter.fillRect(label_rect, QColor(0, 0, 0, 140))
        painter.setPen(QColor(0, 220, 130))
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, "ACTIVE ROI")

    def _draw_hover_cursor(self, painter: QPainter) -> None:
        cursor = self.cursor_widget_pos()
        if cursor is None:
            return
        cx, cy = cursor

        # Outer hollow ring + center dot signifying State 1 (Hover)
        ring_pen = QPen(QColor(225, 232, 240), 2)
        painter.setPen(ring_pen)
        painter.setBrush(QColor(180, 195, 210, 50))
        painter.drawEllipse(cx - 12, cy - 12, 24, 24)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(cx - 4, cy - 4, 8, 8)

        badge_font = QFont()
        badge_font.setPointSize(8)
        badge_font.setBold(True)
        painter.setFont(badge_font)
        tag_rect = QRect(cx + 14, cy - 10, 62, 18)
        painter.fillRect(tag_rect, QColor(18, 20, 24, 180))
        painter.setPen(QColor(225, 232, 240))
        painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, "HOVER")

    def _draw_hand_pose_badge(self, painter: QPainter, video_rect: ROIRect) -> None:
        badge_font = QFont()
        badge_font.setPointSize(9)
        badge_font.setBold(True)
        painter.setFont(badge_font)

        badge_width = min(290, max(140, video_rect.width - 16))
        badge_rect = QRect(video_rect.x + 8, video_rect.bottom - 30, badge_width, 22)
        painter.fillRect(badge_rect, QColor(15, 23, 42, 200))

        snap = self._interaction_snapshot
        if (
            self._hand_pose is HandPose.OPEN_PALM
            and snap is not None
            and snap.state is InteractionState.COMMIT_HOLD
            and snap.progress > 0.0
        ):
            fill_w = max(2, round((badge_width - 2) * min(1.0, snap.progress)))
            painter.fillRect(
                QRect(badge_rect.x() + 1, badge_rect.y() + 1, fill_w, badge_rect.height() - 2),
                QColor(245, 158, 11, 90),
            )

        pose_styles = {
            HandPose.ONE_FINGER: (QColor(0, 220, 130), "1 ngón — ĐANG VIẾT"),
            HandPose.TWO_FINGERS: (QColor(56, 189, 248), "2 ngón — NHẤC BÚT"),
            HandPose.OPEN_PALM: (QColor(245, 158, 11), "Xòe 5 ngón — GIỮ ĐỂ CHỐT"),
            HandPose.UNKNOWN: (QColor(180, 188, 200), "Không xác định"),
        }
        color, label = pose_styles[self._hand_pose]
        painter.setPen(QPen(color, 1))
        painter.drawRect(badge_rect)
        painter.drawText(
            badge_rect,
            Qt.AlignmentFlag.AlignCenter,
            f"DÁNG TAY: {label}",
        )
