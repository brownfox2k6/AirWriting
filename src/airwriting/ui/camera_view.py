"""Aspect-ratio-preserving webcam viewport with pure writing ROI & outer dwell command belt."""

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
    QResizeEvent,
)
from PyQt6.QtWidgets import QPushButton, QSizePolicy, QWidget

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
from airwriting.ui.lab_lookup import (
    LAB_COPY_BUTTON_ID,
    LAB_NEW_LOOKUP_BUTTON_ID,
    LabLookupDwellState,
)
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


@dataclass(frozen=True)
class ExperimentTargetHud:
    """Focused participant HUD overlaid in the top margin during Experiment Runner trials."""

    target_char: str
    phase_label: str
    code_slots: tuple[str, ...] = ()
    attempt_text: str = ""
    status_text: str = ""
    status_kind: Literal["neutral", "ok", "error"] = "neutral"


class CameraViewWidget(QWidget):
    """Displays mirrored webcam frames with pure Active ROI, outer dwell belt, and ink canvas."""

    dwell_button_clicked = pyqtSignal(str, arguments=["button_id"])
    top3_candidate_clicked = pyqtSignal(int, arguments=["rank_index"])
    lab_suggestion_clicked = pyqtSignal(str, arguments=["code"])
    lab_new_lookup_clicked = pyqtSignal(arguments=[])
    lab_copy_clicked = pyqtSignal(arguments=[])
    retry_camera_clicked = pyqtSignal(arguments=[])

    def __init__(self, roi: ROIConfig, *, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        self._roi = roi
        self._frame: QImage | None = None
        self._status_message: str = "Đang khởi động webcam..."
        self._overlay_renderer: OverlayRenderer | None = None
        self._tracking_result: TrackingResult | None = None
        self._hand_pose: HandPose = HandPose.UNKNOWN
        self._show_hand_pose_badge: bool = False
        self._prefer_left_cursor: bool = False
        self._interaction_snapshot: InteractionSnapshot | None = None
        self._dwell_button_state: DwellButtonState | None = None
        self._top3_dwell_state: Top3DwellState | None = None
        self._lab_dwell_state: LabLookupDwellState | None = None
        self._feedback_banner: str = ""
        self._fatigue_banner: str = ""
        self._hud_code_text: str | None = None
        self._hud_code_status: Literal["idle", "matched", "not_found"] = "idle"
        self._commit_confirmation: CommitConfirmationHud | None = None
        self._experiment_hud: ExperimentTargetHud | None = None
        self._hand_distance: HandDistanceStatus = HandDistanceStatus.UNKNOWN
        self._onboarding_title: str = ""
        self._onboarding_lines: tuple[str, ...] = ()
        self._onboarding_compact_text: str = ""
        self._last_cursor_badge_rect: ROIRect | None = None

        self.retry_camera_button = QPushButton("↻ Thử lại camera", self)
        self.retry_camera_button.setProperty("role", "primary")
        self.retry_camera_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.retry_camera_button.setMinimumSize(170, 38)
        self.retry_camera_button.setVisible(False)
        self.retry_camera_button.clicked.connect(self.retry_camera_clicked.emit)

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
    def show_hand_pose_badge(self) -> bool:
        return self._show_hand_pose_badge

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
    def fatigue_banner(self) -> str:
        return self._fatigue_banner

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
    def experiment_hud(self) -> ExperimentTargetHud | None:
        return self._experiment_hud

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
        """Return True in Demo Mode when hand is outside ROI and canvas has no strokes."""
        if self._frame is None or self._experiment_hud is not None:
            return False
        if self._dwell_button_state is None:
            return False
        if not (self._onboarding_compact_text or self._onboarding_title or self._onboarding_lines):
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
        if not self.retry_camera_button.isHidden():
            self.retry_camera_button.setVisible(False)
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

    def set_show_hand_pose_badge(self, visible: bool) -> None:
        """Control whether the M2 hand pose chip is displayed on the camera viewport."""
        flag = bool(visible)
        if flag == self._show_hand_pose_badge:
            return
        self._show_hand_pose_badge = flag
        self.update()

    def set_prefer_left_cursor(self, prefer_left: bool) -> None:
        """Prefer placing the cursor state tag to the left for left-handed users."""
        flag = bool(prefer_left)
        if flag == self._prefer_left_cursor:
            return
        self._prefer_left_cursor = flag
        self.update()

    def set_interaction_snapshot(self, snapshot: InteractionSnapshot | None) -> None:
        """Update the interaction state snapshot rendered on the direct multi-stroke canvas."""
        self._interaction_snapshot = snapshot
        self.update()

    def set_dwell_button_state(self, state: DwellButtonState | None) -> None:
        """Update the outer top-belt dwell buttons and their progress indicators."""
        self._dwell_button_state = state
        self.update()

    def set_top3_dwell_state(self, state: Top3DwellState | None) -> None:
        """Update the touchless outer bottom-belt Top-3 candidate dwell cards."""
        self._top3_dwell_state = state
        self.update()

    def set_lab_dwell_state(self, state: LabLookupDwellState | None) -> None:
        """Update the touchless outer side-belt Lab Autocomplete / Copy / New Lookup cards."""
        self._lab_dwell_state = state
        self.update()

    def set_feedback_banner(self, message: str) -> None:
        """Show (or clear when empty) a short visual confirmation toast on the viewport."""
        self._feedback_banner = message
        self.update()

    def set_fatigue_banner(self, message: str) -> None:
        """Show (or clear when empty) a gentle Gorilla Arm ergonomic rest reminder."""
        if message == self._fatigue_banner:
            return
        self._fatigue_banner = message
        self.update()

    def set_code_hud(
        self,
        text: str | None,
        *,
        status: Literal["idle", "matched", "not_found"] = "idle",
    ) -> None:
        """Retained for API compatibility; hidden in Demo Mode to avoid sidebar duplication."""
        self._hud_code_text = text
        self._hud_code_status = status
        self.update()

    def set_commit_confirmation(self, hud: CommitConfirmationHud | None) -> None:
        """Show or clear the central character confirmation HUD card."""
        self._commit_confirmation = hud
        self.update()

    def set_experiment_hud(self, hud: ExperimentTargetHud | None) -> None:
        """Show or clear the focused participant target HUD in Experiment Runner."""
        self._experiment_hud = hud
        self.update()

    def set_hand_distance(self, status: HandDistanceStatus) -> None:
        """Update the 3D hand-to-camera distance indicator badge."""
        if status is self._hand_distance:
            return
        self._hand_distance = status
        self.update()

    def set_onboarding_guide(
        self,
        title: str,
        lines: Sequence[str] = (),
        *,
        compact_text: str = "",
    ) -> None:
        """Configure concise mechanism-specific onboarding cue rendered when idle in Demo Mode."""
        self._onboarding_title = title.strip()
        self._onboarding_lines = tuple(line.strip() for line in lines if line.strip())
        self._onboarding_compact_text = compact_text.strip()
        self.update()

    def set_status_message(self, message: str, *, show_retry: bool = False) -> None:
        self._frame = None
        self._tracking_result = None
        self._hand_pose = HandPose.UNKNOWN
        self._hand_distance = HandDistanceStatus.UNKNOWN
        self._interaction_snapshot = None
        self._top3_dwell_state = None
        self._lab_dwell_state = None
        self._feedback_banner = ""
        self._fatigue_banner = ""
        self._commit_confirmation = None
        self._last_cursor_badge_rect = None
        self._status_message = message
        self.retry_camera_button.setVisible(bool(show_retry))
        self._position_retry_button()
        self.update()

    def set_overlay_renderer(self, renderer: OverlayRenderer | None) -> None:
        """Attach an optional overlay hook `(painter, video_rect, roi_rect)` for extensions."""
        self._overlay_renderer = renderer
        self.update()

    def _position_retry_button(self) -> None:
        if self.retry_camera_button.isHidden():
            return
        bw = max(170, self.retry_camera_button.sizeHint().width())
        bh = max(38, self.retry_camera_button.sizeHint().height())
        cx = max(8, (self.width() - bw) // 2)
        cy = min(max(8, self.height() - bh - 12), self.height() // 2 + 28)
        self.retry_camera_button.setGeometry(cx, cy, bw, bh)

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        super().resizeEvent(event)
        self._position_retry_button()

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

    def frame_point_to_widget_pos(self, fx: float, fy: float) -> tuple[int, int] | None:
        """Convert frame-normalized ``(fx, fy)`` coordinates to widget pixel ``(x, y)``."""
        v_rect = self.video_rect()
        if v_rect is None:
            return None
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
        if not self._feedback_banner or self._commit_confirmation is not None:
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
        """Return None (Code HUD removed from camera in favor of unified sidebar display)."""
        return None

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
                            elif region.button_id == LAB_COPY_BUTTON_ID:
                                self.lab_copy_clicked.emit()
                            elif idx < len(self._lab_dwell_state.suggestions):
                                self.lab_suggestion_clicked.emit(
                                    self._lab_dwell_state.suggestions[idx].code
                                )
                            event.accept()
                            return
        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent | None) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(11, 17, 32))
        self._last_cursor_badge_rect = None

        v_rect = self.video_rect()
        if self._frame is not None and v_rect is not None:
            target = QRect(v_rect.x, v_rect.y, v_rect.width, v_rect.height)
            painter.drawImage(target, self._frame)

            r_rect = roi_in_viewport(self._roi, v_rect)
            self._draw_roi_overlay(painter, v_rect, r_rect)

            if self._experiment_hud is not None:
                self._draw_experiment_hud(painter, v_rect, r_rect, self._experiment_hud)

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

            if self.is_onboarding_visible:
                self._draw_onboarding_overlay(painter, v_rect, r_rect)

            if self._interaction_snapshot is not None:
                self._draw_interaction_strokes(painter, v_rect, self._interaction_snapshot)
                self._draw_interaction_cursor(painter, v_rect, r_rect, self._interaction_snapshot)
            else:
                self._draw_hover_cursor(painter, v_rect, r_rect)

            self._draw_outer_belt_cursor(painter, v_rect)

            # Single unified top-inside-ROI feedback zone: commit HUD takes precedence over toast
            if self._commit_confirmation is not None:
                self._draw_commit_confirmation(
                    painter,
                    v_rect,
                    r_rect,
                    self._commit_confirmation,
                )
            elif self._feedback_banner:
                self._draw_feedback_banner(painter, v_rect, r_rect, self._feedback_banner)
            elif self._fatigue_banner:
                self._draw_feedback_banner(
                    painter,
                    v_rect,
                    r_rect,
                    self._fatigue_banner,
                    accent="warning",
                )

            if self._show_hand_pose_badge and self._hand_pose is not HandPose.UNKNOWN:
                self._draw_hand_pose_badge(painter, r_rect)
            if self._hand_distance in (HandDistanceStatus.TOO_FAR, HandDistanceStatus.TOO_CLOSE):
                self._draw_hand_distance_badge(painter, r_rect)

            if self._overlay_renderer is not None:
                self._overlay_renderer(painter, v_rect, r_rect)
        else:
            painter.setPen(QColor(226, 232, 240))
            font = QFont()
            font.setPointSize(13)
            font.setBold(True)
            painter.setFont(font)
            bottom_pad = -48 if not self.retry_camera_button.isHidden() else -24
            text_rect = self.rect().adjusted(24, 24, -24, bottom_pad)
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._status_message or "Chưa có tín hiệu webcam.",
            )

        painter.end()

    def _roi_point_to_qpointf(self, nx: float, ny: float, video_rect: ROIRect) -> QPointF:
        fx, fy = denormalize_point_from_roi(nx, ny, self._roi)
        return QPointF(video_rect.x + fx * video_rect.width, video_rect.y + fy * video_rect.height)

    @staticmethod
    def _region_to_widget_rect(region: DwellButtonRegion, video_rect: ROIRect) -> ROIRect:
        """Map frame-normalized `[0, 1]^2` outer-belt region coordinates onto `video_rect`."""
        x1 = round(video_rect.x + region.x_min * video_rect.width)
        y1 = round(video_rect.y + region.y_min * video_rect.height)
        x2 = round(video_rect.x + region.x_max * video_rect.width)
        y2 = round(video_rect.y + region.y_max * video_rect.height)
        return ROIRect(x=x1, y=y1, width=max(1, x2 - x1), height=max(1, y2 - y1))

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
        font.setPointSize(10 if video_rect.width >= 600 else 9)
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
            is_copy = region.button_id == LAB_COPY_BUTTON_ID

            if is_selected:
                bg = QColor(6, 78, 59, 228)
            elif is_alt_highlighted:
                bg = QColor(69, 26, 3, 220)
            elif is_destructive:
                bg = QColor(127, 29, 29, 225) if is_hovered else QColor(69, 10, 10, 200)
            elif is_copy:
                bg = QColor(12, 74, 110, 225) if is_hovered else QColor(15, 23, 42, 215)
            else:
                bg = QColor(30, 41, 59, 225) if is_hovered else QColor(15, 23, 42, 205)

            if is_destructive and not is_selected:
                accent = QColor(239, 68, 68)
            elif is_latched or is_selected:
                accent = QColor(16, 214, 146)
            elif is_copy:
                accent = QColor(56, 189, 248)
            else:
                accent = QColor(245, 158, 11)

            if is_hovered or is_selected or is_alt_highlighted:
                border = accent
            elif is_destructive:
                border = QColor(248, 113, 113, 215)
            elif is_copy:
                border = QColor(56, 189, 248, 210)
            else:
                border = QColor(148, 163, 184, 210)

            painter.setBrush(bg)
            painter.setPen(
                QPen(border, 2 if (is_hovered or is_selected or is_alt_highlighted) else 1.2)
            )
            painter.drawRoundedRect(qrect, 8, 8)

            if is_hovered and state.progress > 0.0:
                fill_width = max(1, round(rect.width * min(1.0, max(0.0, state.progress))))
                fill_color = QColor(accent.red(), accent.green(), accent.blue(), 135)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(fill_color)
                painter.drawRoundedRect(QRect(rect.x, rect.y, fill_width, rect.height), 8, 8)

                bar_h = max(3, min(5, rect.height // 6))
                painter.fillRect(
                    QRect(rect.x, rect.bottom - bar_h, fill_width, bar_h),
                    accent,
                )

            painter.setPen(QColor(248, 250, 252))
            painter.drawText(
                qrect.adjusted(4, 2, -4, -2),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                region.label,
            )

    @staticmethod
    def _feedback_banner_font() -> QFont:
        font = QFont()
        font.setPointSize(11)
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
        pad_y = 7
        max_banner_w = max(120, roi_rect.width - 24)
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
        banner_h = max(30, text_bounds.height() + 2 * pad_y)
        bx = roi_rect.x + (roi_rect.width - banner_w) // 2
        bx = max(
            video_rect.x + 12,
            min(bx, max(video_rect.x + 12, video_rect.right - 12 - banner_w)),
        )
        by = roi_rect.y + 10
        by = min(by, max(video_rect.y + 8, roi_rect.bottom - 10 - banner_h))
        return QRect(bx, by, banner_w, banner_h)

    def _draw_feedback_banner(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        roi_rect: ROIRect,
        message: str,
        *,
        accent: Literal["success", "warning"] = "success",
    ) -> None:
        font = self._feedback_banner_font()
        painter.setFont(font)

        banner_rect = self._compute_feedback_banner_rect(video_rect, roi_rect, message, font)

        if accent == "warning":
            painter.setBrush(QColor(69, 26, 3, 232))
            painter.setPen(QPen(QColor(245, 158, 11), 1.5))
            text_color = QColor(253, 230, 138)
        else:
            painter.setBrush(QColor(6, 78, 59, 232))
            painter.setPen(QPen(QColor(16, 214, 146), 1.5))
            text_color = QColor(236, 253, 245)
        painter.drawRoundedRect(banner_rect, 8, 8)
        painter.setPen(text_color)
        painter.drawText(
            banner_rect.adjusted(10, 4, -10, -4),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            message,
        )

    @staticmethod
    def _compute_commit_confirmation_rect(
        video_rect: ROIRect,
        roi_rect: ROIRect,
        hud: CommitConfirmationHud,
    ) -> QRect:
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        hint_font = QFont()
        hint_font.setPointSize(10)
        hint_font.setBold(True)

        title_text = (
            f"⚠ {hud.label} · {hud.confidence:.0f}%"
            if hud.low_confidence
            else f"✓ {hud.label} · {hud.confidence:.0f}%"
        )
        max_w = max(120, roi_rect.width - 24)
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
        cy = roi_rect.y + 10
        cy = min(cy, max(video_rect.y + 8, roi_rect.bottom - 10 - card_h))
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
            bg = QColor(69, 26, 3, 236)
            border = QColor(245, 158, 11)
            title_color = QColor(254, 240, 138)
            hint_color = QColor(253, 230, 138)
        else:
            bg = QColor(6, 78, 59, 236)
            border = QColor(16, 214, 146)
            title_color = QColor(236, 253, 245)
            hint_color = QColor(167, 243, 208)

        painter.setBrush(bg)
        painter.setPen(QPen(border, 2))
        painter.drawRoundedRect(card_rect, 8, 8)

        title_font = QFont()
        title_font.setPointSize(14)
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
            hint_font.setPointSize(10)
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

    def _draw_experiment_hud(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        roi_rect: ROIRect,
        hud: ExperimentTargetHud,
    ) -> None:
        """Draw high-contrast participant target HUD cleanly in the top outer margin."""
        avail_top_h = max(0, roi_rect.y - video_rect.y - 6)
        bar_h = min(54, max(38, avail_top_h))
        bar_w = min(video_rect.width - 24, max(320, roi_rect.width + 80))
        bx = video_rect.x + (video_rect.width - bar_w) // 2
        by = max(video_rect.y + 4, roi_rect.y - bar_h - 4)
        bar_rect = QRect(bx, by, bar_w, bar_h)

        border_color = {
            "neutral": QColor(56, 189, 248),
            "ok": QColor(16, 214, 146),
            "error": QColor(239, 68, 68),
        }[hud.status_kind]
        painter.setBrush(QColor(15, 23, 42, 235))
        painter.setPen(QPen(border_color, 2))
        painter.drawRoundedRect(bar_rect, 8, 8)

        # Center: large target character
        char_font = QFont()
        char_font.setPointSize(22 if bar_h >= 44 else 18)
        char_font.setBold(True)
        painter.setFont(char_font)
        painter.setPen(QColor(248, 250, 252))
        center_w = 56
        center_rect = QRect(bar_rect.center().x() - center_w // 2, bar_rect.y(), center_w, bar_h)
        painter.drawText(center_rect, Qt.AlignmentFlag.AlignCenter, hud.target_char or "—")

        # Left: phase & code slots
        left_w = max(80, center_rect.left() - bar_rect.left() - 12)
        left_rect = QRect(bar_rect.left() + 10, bar_rect.y() + 4, left_w, bar_h - 8)
        slots_str = f"  [{' '.join(hud.code_slots)}]" if hud.code_slots else ""
        left_text = f"{hud.phase_label}{slots_str}"
        info_font = QFont()
        info_font.setPointSize(10)
        info_font.setBold(True)
        painter.setFont(info_font)
        painter.setPen(QColor(148, 163, 184))
        painter.drawText(
            left_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            left_text,
        )

        # Right: attempt & short status feedback
        right_w = max(80, bar_rect.right() - center_rect.right() - 12)
        right_rect = QRect(center_rect.right() + 4, bar_rect.y() + 4, right_w, bar_h - 8)
        right_parts = [p for p in (hud.status_text, hud.attempt_text) if p]
        right_text = " · ".join(right_parts)
        status_color = {
            "neutral": QColor(203, 213, 225),
            "ok": QColor(110, 231, 183),
            "error": QColor(254, 202, 202),
        }[hud.status_kind]
        painter.setPen(status_color)
        painter.drawText(
            right_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            right_text,
        )

    def _draw_interaction_strokes(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        snapshot: InteractionSnapshot,
    ) -> None:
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

    def _draw_onboarding_overlay(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        roi_rect: ROIRect,
    ) -> None:
        """Render a minimal 1-line icon onboarding pill centered inside the ROI."""
        del video_rect
        pill_text = self._onboarding_compact_text or (
            " · ".join(self._onboarding_lines) if self._onboarding_lines else self._onboarding_title
        )
        if not pill_text:
            return

        font = QFont()
        font.setPointSize(11 if roi_rect.width >= 360 else 10)
        font.setBold(True)
        painter.setFont(font)

        max_w = max(160, roi_rect.width - 28)
        pad_x = 18
        pad_y = 10
        flags = int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap)
        metrics = QFontMetrics(font)
        text_bounds = metrics.boundingRect(QRect(0, 0, max_w - 2 * pad_x, 120), flags, pill_text)
        single_w = metrics.horizontalAdvance(pill_text)
        content_max = max_w - 2 * pad_x
        body_w = single_w if single_w <= content_max else text_bounds.width()
        card_w = min(max_w, max(180, body_w + 2 * pad_x))
        card_h = max(38, text_bounds.height() + 2 * pad_y)
        cx = roi_rect.x + (roi_rect.width - card_w) // 2
        cy = roi_rect.y + (roi_rect.height - card_h) // 2
        card_rect = QRect(cx, cy, card_w, card_h)

        painter.setBrush(QColor(15, 23, 42, 200))
        painter.setPen(QPen(QColor(56, 189, 248, 190), 1.5))
        painter.drawRoundedRect(card_rect, 10, 10)

        painter.setPen(QColor(226, 232, 240))
        painter.drawText(card_rect.adjusted(10, 4, -10, -4), flags, pill_text)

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
            prefer_left=self._prefer_left_cursor,
        )
        if tag_rect is not None:
            self._last_cursor_badge_rect = ROIRect(
                x=tag_rect.x(),
                y=tag_rect.y(),
                width=tag_rect.width(),
                height=tag_rect.height(),
            )

    def _draw_outer_belt_cursor(self, painter: QPainter, video_rect: ROIRect) -> None:
        """Render a clean sky-blue cursor ring when pointing in the outer dwell command belt."""
        res = self._tracking_result
        if res is None or res.state is not TrackingState.OUT_OF_RANGE:
            return
        if (
            self._dwell_button_state is None
            and self._top3_dwell_state is None
            and self._lab_dwell_state is None
        ):
            return
        pt = res.raw_frame_point
        if pt is None:
            return
        fx, fy = pt
        if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0):
            return
        cx = round(video_rect.x + fx * video_rect.width)
        cy = round(video_rect.y + fy * video_rect.height)
        painter.setPen(QPen(QColor(56, 189, 248), 2.0))
        painter.setBrush(QColor(56, 189, 248, 55))
        painter.drawEllipse(cx - 11, cy - 11, 22, 22)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(248, 250, 252))
        painter.drawEllipse(cx - 3, cy - 3, 6, 6)

    def _roi_border_style(self) -> tuple[QColor, float]:
        snap = self._interaction_snapshot
        if snap is None or snap.state is InteractionState.OUT_OF_RANGE:
            if (
                self._tracking_result is not None
                and self._tracking_result.state is TrackingState.HOVER
            ):
                return (QColor(56, 189, 248, 210), 2.0)
            return (QColor(100, 116, 139, 190), 1.8)
        if snap.state is InteractionState.INKING:
            return (QColor(16, 214, 146), 3.0)
        if snap.state in (
            InteractionState.DWELL_START,
            InteractionState.DWELL_END,
            InteractionState.WAITING_NEXT_STROKE,
        ):
            return (QColor(245, 158, 11), 2.5)
        if snap.state in (InteractionState.COMMIT_HOLD, InteractionState.COMMITTED):
            return (QColor(56, 189, 248), 2.5)
        return (QColor(56, 189, 248, 210), 2.0)

    def _draw_roi_overlay(self, painter: QPainter, video_rect: ROIRect, roi_rect: ROIRect) -> None:
        # Subtle dimming outside the Active ROI within the video bounds
        shade = QColor(0, 0, 0, 95)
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

        # State-colored Active ROI border (no text badge needed)
        border_color, border_width = self._roi_border_style()
        pen = QPen(border_color, border_width)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(pen)
        painter.drawRoundedRect(QRect(rx, ry, rw, rh), 6, 6)

    def _draw_hover_cursor(
        self,
        painter: QPainter,
        video_rect: ROIRect,
        roi_rect: ROIRect,
    ) -> None:
        del video_rect
        cursor = self.cursor_widget_pos()
        if cursor is None:
            return
        cx, cy = cursor

        ring_pen = QPen(QColor(56, 189, 248), 2)
        painter.setPen(ring_pen)
        painter.setBrush(QColor(56, 189, 248, 45))
        painter.drawEllipse(cx - 12, cy - 12, 24, 24)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(cx - 4, cy - 4, 8, 8)

        badge_font = QFont()
        badge_font.setPointSize(9)
        badge_font.setBold(True)
        painter.setFont(badge_font)
        label = "DI CHUYỂN"
        badge_w = max(72, QFontMetrics(badge_font).horizontalAdvance(label) + 16)
        tag_rect = compute_cursor_badge_rect(
            cx,
            cy,
            badge_w,
            22,
            bounds=QRect(roi_rect.x, roi_rect.y, roi_rect.width, roi_rect.height),
            offset_x=16,
            prefer_left=self._prefer_left_cursor,
        )
        painter.setBrush(QColor(15, 23, 42, 205))
        painter.setPen(QPen(QColor(56, 189, 248), 1.2))
        painter.drawRoundedRect(tag_rect, 4, 4)
        painter.setPen(QColor(226, 232, 240))
        painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, label)
        self._last_cursor_badge_rect = ROIRect(
            x=tag_rect.x(),
            y=tag_rect.y(),
            width=tag_rect.width(),
            height=tag_rect.height(),
        )

    def _draw_hand_pose_badge(self, painter: QPainter, roi_rect: ROIRect) -> None:
        pose_styles = {
            HandPose.PINCH: (QColor(16, 214, 146), "🤏 Viết"),
            HandPose.RELEASED: (QColor(56, 189, 248), "✋ Nhấc"),
            HandPose.OPEN_PALM: (QColor(245, 158, 11), "🖐 Chốt"),
        }
        style = pose_styles.get(self._hand_pose)
        if style is None:
            return
        color, label = style

        badge_font = QFont()
        badge_font.setPointSize(10)
        badge_font.setBold(True)
        painter.setFont(badge_font)

        max_w = max(84, roi_rect.width // 2 - 12)
        badge_w = min(max_w, max(84, QFontMetrics(badge_font).horizontalAdvance(label) + 20))
        badge_rect = QRect(roi_rect.x + 8, roi_rect.bottom - 30, badge_w, 24)

        painter.setBrush(QColor(15, 23, 42, 215))
        painter.setPen(QPen(color, 1.4))
        painter.drawRoundedRect(badge_rect, 6, 6)

        snap = self._interaction_snapshot
        if (
            self._hand_pose is HandPose.OPEN_PALM
            and snap is not None
            and snap.state is InteractionState.COMMIT_HOLD
            and snap.progress > 0.0
        ):
            fill_w = max(2, round((badge_w - 2) * min(1.0, snap.progress)))
            painter.fillRect(
                QRect(badge_rect.x() + 1, badge_rect.y() + 1, fill_w, badge_rect.height() - 2),
                QColor(245, 158, 11, 95),
            )

        painter.setPen(color)
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, label)

    def _draw_hand_distance_badge(self, painter: QPainter, roi_rect: ROIRect) -> None:
        if self._hand_distance is HandDistanceStatus.TOO_FAR:
            color, text = QColor(245, 158, 11), "↔ Lại gần"
        elif self._hand_distance is HandDistanceStatus.TOO_CLOSE:
            color, text = QColor(248, 113, 113), "↔ Ra xa"
        else:
            return

        badge_font = QFont()
        badge_font.setPointSize(10)
        badge_font.setBold(True)
        painter.setFont(badge_font)

        max_w = max(92, roi_rect.width // 2 - 12)
        badge_w = min(max_w, max(92, QFontMetrics(badge_font).horizontalAdvance(text) + 20))
        badge_rect = QRect(roi_rect.right - 8 - badge_w, roi_rect.bottom - 30, badge_w, 24)
        painter.setBrush(QColor(15, 23, 42, 215))
        painter.setPen(QPen(color, 1.4))
        painter.drawRoundedRect(badge_rect, 6, 6)
        painter.setPen(color)
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, text)
