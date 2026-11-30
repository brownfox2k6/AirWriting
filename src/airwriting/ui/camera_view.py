"""Aspect-ratio-preserving webcam viewport with crisp Active ROI and multi-stroke canvas."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

from PyQt6.QtCore import QPointF, QRect, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from airwriting.config import ROIConfig
from airwriting.core.roi import (
    ROIRect,
    denormalize_point_from_roi,
    fit_aspect_rect,
    roi_in_viewport,
)
from airwriting.core.tracking import TrackingResult, TrackingState
from airwriting.core.trajectory import TrajectoryPoint
from airwriting.interaction.hand_pose import HandPose
from airwriting.interaction.state_machine import InteractionSnapshot, InteractionState

OverlayRenderer = Callable[[QPainter, ROIRect, ROIRect], None]

_STATE_BADGE_LABELS: dict[InteractionState, str] = {
    InteractionState.OUT_OF_RANGE: "OUT",
    InteractionState.HOVER: "HOVER",
    InteractionState.DWELL_START: "DWELL",
    InteractionState.INKING: "INKING",
    InteractionState.DWELL_END: "END",
    InteractionState.WAITING_NEXT_STROKE: "WAIT",
    InteractionState.COMMIT_HOLD: "COMMIT",
    InteractionState.COMMITTED: "DONE",
}


class CameraViewWidget(QWidget):
    """Displays mirrored webcam frames with Active ROI overlay and multi-stroke ink canvas."""

    def __init__(self, roi: ROIConfig, *, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        self._roi = roi
        self._frame: QImage | None = None
        self._status_message: str = "Đang khởi động webcam..."
        self._overlay_renderer: OverlayRenderer | None = None
        self._tracking_result: TrackingResult | None = None
        self._hand_pose: HandPose = HandPose.UNKNOWN
        self._interaction_snapshot: InteractionSnapshot | None = None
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

    def set_status_message(self, message: str) -> None:
        self._frame = None
        self._tracking_result = None
        self._hand_pose = HandPose.UNKNOWN
        self._interaction_snapshot = None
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
            if self._interaction_snapshot is not None:
                self._draw_interaction_strokes(painter, v_rect, self._interaction_snapshot)
                self._draw_interaction_cursor(painter, v_rect, self._interaction_snapshot)
            else:
                self._draw_hover_cursor(painter)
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

    def _draw_stroke_polyline(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        points: Sequence[TrajectoryPoint],
        *,
        color: QColor,
        width: float,
    ) -> None:
        if len(points) < 2:
            return
        polyline = QPolygonF([self._roi_point_to_qpointf(pt.x, pt.y, video_rect) for pt in points])
        # 2-layer high-contrast stroke (dark outer casing + bright ink) for Figure-Ground clarity
        casing_pen = QPen(QColor(12, 16, 24, 215), width + 3.0)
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

    def _draw_interaction_strokes(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        snapshot: InteractionSnapshot,
    ) -> None:
        # Render each stroke as an independent polyline; never connect stroke i to stroke i+1
        completed_color = QColor(56, 189, 248)
        for stroke in snapshot.completed_strokes:
            self._draw_stroke_polyline(
                painter,
                video_rect,
                stroke.points,
                color=completed_color,
                width=4.0,
            )
        if len(snapshot.active_stroke) >= 2:
            self._draw_stroke_polyline(
                painter,
                video_rect,
                snapshot.active_stroke,
                color=QColor(52, 211, 153),
                width=5.0,
            )

    def _draw_interaction_cursor(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        snapshot: InteractionSnapshot,
    ) -> None:
        if snapshot.state is InteractionState.OUT_OF_RANGE or snapshot.cursor_roi is None:
            return
        pt = self._roi_point_to_qpointf(snapshot.cursor_roi[0], snapshot.cursor_roi[1], video_rect)
        cx, cy = round(pt.x()), round(pt.y())

        is_inking = snapshot.state is InteractionState.INKING
        ring_color = QColor(52, 211, 153) if is_inking else QColor(225, 232, 240)
        fill_color = QColor(52, 211, 153, 180) if is_inking else QColor(180, 195, 210, 50)

        painter.setPen(QPen(ring_color, 2))
        painter.setBrush(fill_color)
        painter.drawEllipse(cx - 12, cy - 12, 24, 24)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(cx - 4, cy - 4, 8, 8)

        progress = min(1.0, max(0.0, float(snapshot.progress)))
        if progress > 0.0:
            arc_pen = QPen(QColor(250, 204, 21), 3)
            arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(arc_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(
                QRect(cx - 17, cy - 17, 34, 34),
                90 * 16,
                -round(360 * 16 * progress),
            )

        label = _STATE_BADGE_LABELS.get(snapshot.state, snapshot.state.name)
        badge_font = QFont()
        badge_font.setPointSize(8)
        badge_font.setBold(True)
        painter.setFont(badge_font)
        tag_rect = QRect(cx + 16, cy - 10, 64, 18)
        painter.fillRect(tag_rect, QColor(18, 20, 24, 195))
        painter.setPen(ring_color)
        painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, label)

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

        # Corner label badge
        badge_font = QFont()
        badge_font.setPointSize(9)
        badge_font.setBold(True)
        painter.setFont(badge_font)
        label_rect = QRect(rx + 6, ry + 4, 110, 20)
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

        badge_width = min(250, max(120, video_rect.width - 16))
        badge_rect = QRect(video_rect.x + 8, video_rect.bottom - 30, badge_width, 22)
        painter.fillRect(badge_rect, QColor(18, 20, 24, 185))

        pose_colors = {
            HandPose.ONE_FINGER: QColor(0, 220, 130),
            HandPose.TWO_FINGERS: QColor(250, 204, 21),
            HandPose.OPEN_PALM: QColor(96, 165, 250),
            HandPose.UNKNOWN: QColor(180, 188, 200),
        }
        painter.setPen(pose_colors[self._hand_pose])
        painter.drawText(
            badge_rect,
            Qt.AlignmentFlag.AlignCenter,
            f"DÁNG TAY: {self._hand_pose.display_label}",
        )
