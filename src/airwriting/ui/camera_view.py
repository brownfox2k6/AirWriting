"""Aspect-ratio-preserving webcam viewport with Active ROI, dwell buttons, and ink canvas."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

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
from airwriting.interaction.hand_pose import HandDistanceStatus, HandPose
from airwriting.interaction.state_machine import InteractionSnapshot, InteractionState
from airwriting.ui.dwell_buttons import (
    DwellButtonId,
    DwellButtonRegion,
    DwellButtonState,
    Top3DwellState,
)
from airwriting.ui.lab_lookup import LAB_NEW_LOOKUP_BUTTON_ID, LabLookupDwellState
from airwriting.ui.visual_feedback import (
    compute_cursor_badge_rect,
    draw_dual_coded_cursor,
    draw_stroke_polyline,
)

OverlayRenderer = Callable[[QPainter, ROIRect, ROIRect], None]


@dataclass(frozen=True)
class CommitConfirmationHud:
    """Short-lived HUD card confirming the just-recognized character and confidence."""

    label: str
    confidence: float
    low_confidence: bool = False
    hint: str = ""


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
        self._hud_code_text: str | None = None
        self._hud_code_status: Literal["idle", "matched", "not_found"] = "idle"
        self._commit_confirmation: CommitConfirmationHud | None = None
        self._hand_distance: HandDistanceStatus = HandDistanceStatus.UNKNOWN
        self._onboarding_title: str = ""
        self._onboarding_lines: tuple[str, ...] = ()
        self._last_cursor_badge_rect: ROIRect | None = None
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

    @property
    def hud_code_text(self) -> str | None:
        return self._hud_code_text

    @property
    def hud_code_status(self) -> Literal["idle", "matched", "not_found"]:
        return self._hud_code_status

    @property
    def commit_confirmation(self) -> CommitConfirmationHud | None:
        return self._commit_confirmation

    @property
    def hand_distance(self) -> HandDistanceStatus:
        return self._hand_distance

    @property
    def onboarding_title(self) -> str:
        return self._onboarding_title

    @property
    def onboarding_lines(self) -> tuple[str, ...]:
        return self._onboarding_lines

    @property
    def cursor_badge_rect(self) -> ROIRect | None:
        return self._last_cursor_badge_rect

    @property
    def is_onboarding_visible(self) -> bool:
        """Return True when the ROI should show touchless onboarding hints (OUT_OF_RANGE)."""
        if self._frame is None or not (self._onboarding_title or self._onboarding_lines):
            return False
        if (
            self._tracking_result is not None
            and self._tracking_result.state is not TrackingState.OUT_OF_RANGE
        ):
            return False
        if self._interaction_snapshot is not None and (
            self._interaction_snapshot.completed_strokes or self._interaction_snapshot.active_stroke
        ):
            return False
        return self._commit_confirmation is None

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

    def set_code_hud(
        self,
        text: str | None,
        *,
        status: Literal["idle", "matched", "not_found"] = "idle",
    ) -> None:
        """Update the translucent 4-slot code HUD displayed along the Active ROI."""
        self._hud_code_text = text
        self._hud_code_status = status
        self.update()

    def set_commit_confirmation(self, hud: CommitConfirmationHud | None) -> None:
        """Show or clear the central character confirmation HUD card."""
        self._commit_confirmation = hud
        self.update()

    def set_hand_distance(self, status: HandDistanceStatus) -> None:
        """Update the 3D hand-to-camera distance indicator badge."""
        if status is self._hand_distance:
            return
        self._hand_distance = status
        self.update()

    def set_onboarding_guide(self, title: str, lines: Sequence[str] = ()) -> None:
        """Configure mechanism-specific onboarding guide lines rendered when idle in ROI."""
        self._onboarding_title = title.strip()
        self._onboarding_lines = tuple(line.strip() for line in lines if line.strip())
        self.update()

    def set_status_message(self, message: str) -> None:
        self._frame = None
        self._tracking_result = None
        self._hand_pose = HandPose.UNKNOWN
        self._hand_distance = HandDistanceStatus.UNKNOWN
        self._interaction_snapshot = None
        self._top3_dwell_state = None
        self._lab_dwell_state = None
        self._feedback_banner = ""
        self._commit_confirmation = None
        self._last_cursor_badge_rect = None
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

    def code_hud_rect(self) -> ROIRect | None:
        """Return widget pixel bounds for the 4-slot code HUD, or None when hidden."""
        if self._hud_code_text is None:
            return None
        v_rect = self.video_rect()
        r_rect = self.active_roi_rect()
        if v_rect is None or r_rect is None:
            return None
        rect = self._compute_code_hud_rect(v_rect, r_rect)
        return ROIRect(x=rect.x(), y=rect.y(), width=rect.width(), height=rect.height())

    def commit_confirmation_rect(self) -> ROIRect | None:
        """Return widget pixel bounds for the active commit confirmation HUD card, or None."""
        if self._commit_confirmation is None:
            return None
        v_rect = self.video_rect()
        r_rect = self.active_roi_rect()
        if v_rect is None or r_rect is None:
            return None
        rect = self._compute_commit_confirmation_rect(
            v_rect,
            r_rect,
            self._commit_confirmation,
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
        self._last_cursor_badge_rect = None

        v_rect = self.video_rect()
        if self._frame is not None and v_rect is not None:
            target = QRect(v_rect.x, v_rect.y, v_rect.width, v_rect.height)
            painter.drawImage(target, self._frame)

            r_rect = roi_in_viewport(self._roi, v_rect)
            self._draw_roi_overlay(painter, v_rect, r_rect)
            if self._hud_code_text is not None:
                self._draw_code_hud(painter, v_rect, r_rect, self._hud_code_text)
            if self._dwell_button_state is not None:
                self._draw_top_strip_separator(painter, v_rect)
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
            if self.is_onboarding_visible:
                self._draw_onboarding_overlay(painter, v_rect, r_rect)
            if self._interaction_snapshot is not None:
                self._draw_interaction_strokes(painter, v_rect, self._interaction_snapshot)
                self._draw_interaction_cursor(painter, v_rect, r_rect, self._interaction_snapshot)
            else:
                self._draw_hover_cursor(painter, v_rect, r_rect)
            if self._commit_confirmation is not None:
                self._draw_commit_confirmation(
                    painter,
                    v_rect,
                    r_rect,
                    self._commit_confirmation,
                )
            if self._feedback_banner:
                self._draw_feedback_banner(painter, v_rect, r_rect, self._feedback_banner)
            self._draw_hand_pose_badge(painter, v_rect)
            self._draw_hand_distance_badge(painter, v_rect)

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
            is_destructive = region.button_id == DwellButtonId.CLEAR_ALL

            if is_selected:
                bg = QColor(6, 78, 59, 210)
            elif is_alt_highlighted:
                bg = QColor(69, 26, 3, 205)
            elif is_destructive:
                bg = QColor(127, 29, 29, 205) if is_hovered else QColor(69, 10, 10, 175)
            else:
                bg = QColor(30, 41, 59, 200) if is_hovered else QColor(15, 23, 42, 165)

            if is_destructive and not is_selected:
                accent = QColor(239, 68, 68)
            elif is_latched or is_selected:
                accent = QColor(16, 214, 146)
            else:
                accent = QColor(245, 158, 11)
            if is_hovered or is_selected or is_alt_highlighted:
                border = accent
            elif is_destructive:
                border = QColor(248, 113, 113, 210)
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

    def _lab_avoid_rect(self, video_rect: ROIRect) -> QRect | None:
        if self._lab_dwell_state is None or self._lab_dwell_state.button_state is None:
            return None
        regions = self._lab_dwell_state.button_state.regions
        if not regions:
            return None
        combined: QRect | None = None
        for region in regions:
            rect = self._region_to_widget_rect(region, video_rect)
            qrect = QRect(rect.x, rect.y, rect.width, rect.height)
            combined = qrect if combined is None else combined.united(qrect)
        if combined is None:
            return None
        return combined.adjusted(-4, -4, 4, 4)

    def _draw_top_strip_separator(self, painter: QPainter, video_rect: ROIRect) -> None:
        left = self._roi_point_to_qpointf(0.02, 0.15, video_rect)
        right = self._roi_point_to_qpointf(0.98, 0.15, video_rect)
        pen = QPen(QColor(148, 163, 184, 120), 1, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(left, right)

    @staticmethod
    def _compute_code_hud_rect(video_rect: ROIRect, roi_rect: ROIRect) -> QRect:
        hud_w = min(142, max(108, roi_rect.width - 12))
        hud_h = 26
        hx = roi_rect.x + (roi_rect.width - hud_w) // 2
        if roi_rect.y - video_rect.y >= hud_h + 4:
            hy = roi_rect.y - hud_h - 4
            min_clear_x = roi_rect.x + 122
            if min_clear_x + hud_w <= video_rect.right - 4:
                hx = max(hx, min_clear_x)
        else:
            hy = roi_rect.y + 4
        hx = max(video_rect.x + 4, min(hx, max(video_rect.x + 4, video_rect.right - 4 - hud_w)))
        return QRect(hx, hy, hud_w, hud_h)

    def _draw_code_hud(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        roi_rect: ROIRect,
        text: str,
    ) -> None:
        hud_rect = self._compute_code_hud_rect(video_rect, roi_rect)
        status_colors = {
            "idle": (QColor(15, 23, 42, 205), QColor(148, 163, 184, 210)),
            "matched": (QColor(6, 78, 59, 220), QColor(16, 214, 146)),
            "not_found": (QColor(69, 26, 3, 220), QColor(245, 158, 11)),
        }
        bg, border = status_colors[self._hud_code_status]
        painter.setBrush(bg)
        painter.setPen(QPen(border, 1.5))
        painter.drawRoundedRect(hud_rect, 6, 6)

        cleaned = text.strip().upper()[:4]
        slots_total = 4
        pad_x = 6
        gap = 4
        slot_w = max(14, (hud_rect.width() - 2 * pad_x - gap * (slots_total - 1)) // slots_total)
        slot_h = hud_rect.height() - 6
        start_x = hud_rect.x() + (hud_rect.width() - (slot_w * slots_total + gap * 3)) // 2
        slot_y = hud_rect.y() + 3

        font = QFont()
        font.setPointSize(10)
        font.setBold(True)
        painter.setFont(font)

        active_slot = len(cleaned) if len(cleaned) < slots_total else -1
        for idx in range(slots_total):
            sx = start_x + idx * (slot_w + gap)
            slot_rect = QRect(sx, slot_y, slot_w, slot_h)
            char = cleaned[idx] if idx < len(cleaned) else "_"
            is_filled = idx < len(cleaned)
            is_next = idx == active_slot

            if is_filled:
                painter.setBrush(QColor(30, 41, 59, 230))
                slot_border = (
                    QColor(16, 214, 146)
                    if self._hud_code_status == "matched"
                    else QColor(148, 163, 184)
                )
            elif is_next:
                painter.setBrush(QColor(15, 23, 42, 230))
                slot_border = QColor(56, 189, 248)
            else:
                painter.setBrush(QColor(15, 23, 42, 175))
                slot_border = QColor(71, 85, 105)
            painter.setPen(QPen(slot_border, 1.5 if is_next else 1.0))
            painter.drawRoundedRect(slot_rect, 4, 4)
            painter.setPen(QColor(248, 250, 252) if is_filled else QColor(148, 163, 184))
            painter.drawText(slot_rect, Qt.AlignmentFlag.AlignCenter, char)

    @staticmethod
    def _compute_commit_confirmation_rect(
        video_rect: ROIRect,
        roi_rect: ROIRect,
        hud: CommitConfirmationHud,
    ) -> QRect:
        title_font = QFont()
        title_font.setPointSize(13)
        title_font.setBold(True)
        hint_font = QFont()
        hint_font.setPointSize(9)
        hint_font.setBold(True)

        title_text = (
            f"⚠ {hud.label} · {hud.confidence:.0f}%"
            if hud.low_confidence
            else f"✓ {hud.label} · {hud.confidence:.0f}%"
        )
        max_w = max(120, video_rect.width - 24)
        pad_x = 18
        pad_y = 8
        title_w = QFontMetrics(title_font).horizontalAdvance(title_text)
        title_h = QFontMetrics(title_font).height()
        hint_w = QFontMetrics(hint_font).horizontalAdvance(hud.hint) if hud.hint else 0
        hint_h = 0
        if hud.hint:
            hint_bounds = QFontMetrics(hint_font).boundingRect(
                QRect(0, 0, max(80, max_w - 2 * pad_x), 200),
                int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
                hud.hint,
            )
            hint_h = hint_bounds.height() + 4
        card_w = min(max_w, max(150, max(title_w, hint_w) + 2 * pad_x))
        card_h = max(36, title_h + hint_h + 2 * pad_y)
        cx = roi_rect.x + (roi_rect.width - card_w) // 2
        cx = max(video_rect.x + 12, min(cx, max(video_rect.x + 12, video_rect.right - 12 - card_w)))
        cy = roi_rect.y + round(roi_rect.height * 0.28)
        cy = min(cy, max(video_rect.y + 8, video_rect.bottom - 38 - card_h))
        return QRect(cx, cy, card_w, card_h)

    def _draw_commit_confirmation(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        roi_rect: ROIRect,
        hud: CommitConfirmationHud,
    ) -> None:
        card_rect = self._compute_commit_confirmation_rect(video_rect, roi_rect, hud)
        if hud.low_confidence:
            bg = QColor(69, 26, 3, 232)
            border = QColor(245, 158, 11)
            title_color = QColor(254, 240, 138)
            hint_color = QColor(253, 230, 138)
        else:
            bg = QColor(6, 78, 59, 232)
            border = QColor(16, 214, 146)
            title_color = QColor(236, 253, 245)
            hint_color = QColor(167, 243, 208)

        painter.setBrush(bg)
        painter.setPen(QPen(border, 2))
        painter.drawRoundedRect(card_rect, 8, 8)

        title_font = QFont()
        title_font.setPointSize(13)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(title_color)

        title_text = (
            f"⚠ {hud.label} · {hud.confidence:.0f}%"
            if hud.low_confidence
            else f"✓ {hud.label} · {hud.confidence:.0f}%"
        )
        if hud.hint:
            title_h = QFontMetrics(title_font).height() + 4
            title_rect = QRect(
                card_rect.x() + 10,
                card_rect.y() + 6,
                card_rect.width() - 20,
                title_h,
            )
            painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, title_text)

            hint_font = QFont()
            hint_font.setPointSize(9)
            hint_font.setBold(True)
            painter.setFont(hint_font)
            painter.setPen(hint_color)
            hint_rect = QRect(
                card_rect.x() + 10,
                title_rect.bottom() + 2,
                card_rect.width() - 20,
                max(16, card_rect.bottom() - title_rect.bottom() - 6),
            )
            painter.drawText(
                hint_rect,
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                hud.hint,
            )
        else:
            painter.drawText(card_rect, Qt.AlignmentFlag.AlignCenter, title_text)

    def _draw_onboarding_overlay(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        roi_rect: ROIRect,
    ) -> None:
        left_bound = roi_rect.x + 12
        right_bound = roi_rect.right - 12
        avoid = self._lab_avoid_rect(video_rect)
        if avoid is not None:
            if avoid.center().x() > roi_rect.x + roi_rect.width // 2:
                right_bound = min(right_bound, avoid.left() - 8)
            else:
                left_bound = max(left_bound, avoid.right() + 8)

        avail_w = max(160, right_bound - left_bound)
        card_w = min(360, avail_w)
        pad_x = 14
        pad_y = 10
        inner_w = max(100, card_w - 2 * pad_x)

        title_font = QFont()
        title_font.setPointSize(10)
        title_font.setBold(True)
        body_font = QFont()
        body_font.setPointSize(9)
        tip_font = QFont()
        tip_font.setPointSize(8)
        tip_font.setBold(True)

        flags = int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap)
        title_text = self._onboarding_title or "Hướng dẫn viết không chạm"
        title_h = (
            QFontMetrics(title_font)
            .boundingRect(QRect(0, 0, inner_w, 200), flags, title_text)
            .height()
        )
        body_metrics = QFontMetrics(body_font)
        line_rects = [
            body_metrics.boundingRect(QRect(0, 0, inner_w, 200), flags, line).height()
            for line in self._onboarding_lines
        ]
        tip_text = "Đưa đầu ngón trỏ vào khung xanh · Cách camera ~50–80 cm"
        tip_h = (
            QFontMetrics(tip_font).boundingRect(QRect(0, 0, inner_w, 200), flags, tip_text).height()
        )

        total_h = pad_y * 2 + title_h + 6 + sum(h + 3 for h in line_rects) + 4 + tip_h
        card_h = min(max(80, roi_rect.height - 64), total_h)
        cx = left_bound + max(0, (avail_w - card_w) // 2)
        top_min = roi_rect.y + round(roi_rect.height * 0.20)
        cy = top_min + max(0, (round(roi_rect.height * 0.62) - card_h) // 2)
        card_rect = QRect(cx, cy, card_w, card_h)

        painter.setBrush(QColor(15, 23, 42, 185))
        painter.setPen(QPen(QColor(56, 189, 248, 175), 1))
        painter.drawRoundedRect(card_rect, 8, 8)

        cur_y = card_rect.y() + pad_y
        painter.setFont(title_font)
        painter.setPen(QColor(125, 211, 252))
        painter.drawText(
            QRect(card_rect.x() + pad_x, cur_y, inner_w, title_h + 2), flags, title_text
        )
        cur_y += title_h + 6

        painter.setFont(body_font)
        painter.setPen(QColor(226, 232, 240))
        for line, lh in zip(self._onboarding_lines, line_rects, strict=True):
            if cur_y + lh > card_rect.bottom() - tip_h - pad_y:
                break
            painter.drawText(QRect(card_rect.x() + pad_x, cur_y, inner_w, lh + 2), flags, line)
            cur_y += lh + 3

        painter.setFont(tip_font)
        painter.setPen(QColor(110, 231, 183))
        painter.drawText(
            QRect(
                card_rect.x() + pad_x,
                max(cur_y + 2, card_rect.bottom() - tip_h - pad_y),
                inner_w,
                tip_h + 2,
            ),
            flags,
            tip_text,
        )

    def _draw_interaction_cursor(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        roi_rect: ROIRect,
        snapshot: InteractionSnapshot,
    ) -> None:
        if snapshot.state is InteractionState.OUT_OF_RANGE or snapshot.cursor_roi is None:
            return
        center = self._roi_point_to_qpointf(
            snapshot.cursor_roi[0],
            snapshot.cursor_roi[1],
            video_rect,
        )
        tag_rect = draw_dual_coded_cursor(
            painter,
            center,
            snapshot.state,
            progress=snapshot.progress,
            bounds=QRect(roi_rect.x, roi_rect.y, roi_rect.width, roi_rect.height),
            avoid_rect=self._lab_avoid_rect(video_rect),
        )
        if tag_rect is not None:
            self._last_cursor_badge_rect = ROIRect(
                x=tag_rect.x(),
                y=tag_rect.y(),
                width=tag_rect.width(),
                height=tag_rect.height(),
            )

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
        painter.setBrush(Qt.BrushStyle.NoBrush)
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

    def _draw_hover_cursor(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        roi_rect: ROIRect,
    ) -> None:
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
        tag_rect = compute_cursor_badge_rect(
            cx,
            cy,
            62,
            18,
            bounds=QRect(roi_rect.x, roi_rect.y, roi_rect.width, roi_rect.height),
            offset_x=14,
            avoid_rect=self._lab_avoid_rect(video_rect),
        )
        painter.fillRect(tag_rect, QColor(18, 20, 24, 180))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(203, 213, 225), 1))
        painter.drawRect(tag_rect)
        painter.setPen(QColor(225, 232, 240))
        painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, "HOVER")
        self._last_cursor_badge_rect = ROIRect(
            x=tag_rect.x(),
            y=tag_rect.y(),
            width=tag_rect.width(),
            height=tag_rect.height(),
        )

    def _draw_hand_pose_badge(self, painter: QPainter, video_rect: ROIRect) -> None:
        badge_font = QFont()
        badge_font.setPointSize(9)
        badge_font.setBold(True)
        painter.setFont(badge_font)

        max_w = (
            max(130, video_rect.width // 2 - 12)
            if self._hand_distance is not HandDistanceStatus.UNKNOWN
            else video_rect.width - 16
        )
        badge_width = min(290, max_w)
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
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, 1))
        painter.drawRect(badge_rect)
        painter.drawText(
            badge_rect,
            Qt.AlignmentFlag.AlignCenter,
            f"DÁNG TAY: {label}",
        )

    def _draw_hand_distance_badge(self, painter: QPainter, video_rect: ROIRect) -> None:
        if self._hand_distance is HandDistanceStatus.UNKNOWN:
            return
        dist_styles = {
            HandDistanceStatus.OPTIMAL: (
                QColor(16, 214, 146),
                f"● {HandDistanceStatus.OPTIMAL.display_label}",
            ),
            HandDistanceStatus.TOO_FAR: (
                QColor(245, 158, 11),
                f"↔ {HandDistanceStatus.TOO_FAR.display_label}",
            ),
            HandDistanceStatus.TOO_CLOSE: (
                QColor(248, 113, 113),
                f"↔ {HandDistanceStatus.TOO_CLOSE.display_label}",
            ),
        }
        color, text = dist_styles[self._hand_distance]
        badge_font = QFont()
        badge_font.setPointSize(9)
        badge_font.setBold(True)
        painter.setFont(badge_font)

        max_w = max(120, video_rect.width // 2 - 12)
        badge_w = min(max_w, max(120, QFontMetrics(badge_font).horizontalAdvance(text) + 18))
        badge_rect = QRect(video_rect.right - 8 - badge_w, video_rect.bottom - 30, badge_w, 22)
        painter.fillRect(badge_rect, QColor(15, 23, 42, 200))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, 1))
        painter.drawRect(badge_rect)
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, text)
