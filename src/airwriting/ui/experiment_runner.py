"""Qt presentation for scheduled experiments, facilitator hotkeys, rest countdown, and forms."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Literal, cast

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QKeyEvent
from PyQt6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from airwriting.experiment.runner_session import (
    DEFAULT_FACILITATOR_NOTE,
    RunnerSession,
    RunnerState,
    RunnerViewState,
)
from airwriting.ui.camera_view import ExperimentTargetHud
from airwriting.ui.questionnaire_forms import (
    BorgFormWidget,
    NasaTlxFormWidget,
    SusRankingFormWidget,
    SusRankingSubmission,
)
from airwriting.ui.theme import ACCENT_HOVER, BG_ELEVATED, BORDER_SUBTLE


def normalize_participant_id_input(raw: str) -> str:
    """Normalize shorthand/lowercase participant IDs (e.g., ``'p1'``, ``'1'`` -> ``'P01'``)."""
    cleaned = raw.strip().upper()
    if not cleaned:
        return ""
    if re.fullmatch(r"[0-9]+", cleaned):
        digits = cleaned
    elif re.fullmatch(r"P[0-9]+", cleaned):
        digits = cleaned[1:]
    else:
        return cleaned
    return f"P{int(digits):02d}" if len(digits) <= 2 else f"P{digits}"


def format_countdown_mmss(seconds: float) -> str:
    """Format remaining rest seconds as ``MM:SS`` (ceiling to whole seconds when > 0)."""
    remaining = max(0, math.ceil(seconds)) if seconds > 0.0 else 0
    minutes, secs = divmod(remaining, 60)
    return f"{minutes:02d}:{secs:02d}"


_FACILITATOR_IDLE_STYLE = (
    "QFrame { background-color: #0F172A; border: 1px solid #334155; "
    "border-radius: 6px; padding: 4px; } "
    "QLabel { color: #94A3B8; font-size: 11px; background: transparent; border: none; padding: 0; }"
)
_FACILITATOR_FLASH_STYLE = (
    "QFrame { background-color: #162032; border: 1px solid #475569; "
    "border-radius: 6px; padding: 4px; } "
    "QLabel { color: #CBD5E1; font-size: 11px; font-weight: 600; "
    "background: transparent; border: none; padding: 0; }"
)
DEFAULT_EXPERIMENT_OUTPUT_DIR = Path("data") / "experiments"

_PHASE_LABELS: dict[RunnerState, str] = {
    RunnerState.SETUP: "Thiết lập",
    RunnerState.PRE_BLOCK: "Trước block",
    RunnerState.WARM_UP: "Làm quen",
    RunnerState.FORMAL_CODES: "Ghi nhận chính thức",
    RunnerState.POST_BLOCK: "Sau block",
    RunnerState.REST_NEXT_BLOCK: "Nghỉ giữa block",
    RunnerState.END_SESSION: "Đánh giá cuối phiên",
    RunnerState.FINISHED: "Hoàn tất",
}

_MECHANISM_LABELS: dict[str, str] = {
    "M1_DWELL": "M1 · Giữ chọn",
    "M1": "M1 · Giữ chọn",
    "M2_GESTURE": "M2 · Chụm ngón",
    "M2": "M2 · Chụm ngón",
    "M3_SPACEBAR": "M3 · Phím Space",
    "M3": "M3 · Phím Space",
}

_MESSAGE_TRANSLATIONS: dict[str, str] = {
    "Prepare the first mechanism block.": "Sẵn sàng cho block cơ chế đầu tiên.",
    "Warm-up": "Giai đoạn làm quen (4 ký tự).",
    "Maximum attempts reached.": "Đã hết số lần thử tối đa.",
    "Rewrite the current character.": "Hãy viết lại ký tự hiện tại.",
    "Correct": "Đúng! Chuyển ký tự tiếp theo.",
    "Task Failed": "Chưa khớp ký tự mẫu.",
    "Experiment complete.": "Hoàn tất toàn bộ thực nghiệm.",
    "Rest before the next mechanism block.": "Nghỉ tay trước khi sang cơ chế tiếp theo.",
    "Next mechanism block is ready.": "Block cơ chế tiếp theo đã sẵn sàng.",
}


def _center_constrained(widget: QWidget, parent: QWidget, *, max_width: int = 860) -> QWidget:
    """Wrap ``widget`` in a responsive row centered up to ``max_width`` pixels."""
    widget.setMaximumWidth(max_width)
    container = QWidget(parent)
    row = QHBoxLayout(container)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(0)
    row.addStretch(1)
    row.addWidget(widget, stretch=100)
    row.addStretch(1)
    return container


def _format_runner_message(state: RunnerViewState) -> str:
    msg = state.message.strip()
    if not msg:
        return " "
    if msg in _MESSAGE_TRANSLATIONS:
        return _MESSAGE_TRANSLATIONS[msg]
    if msg.startswith("Incorrect: ") and "." in msg:
        predicted = msg[len("Incorrect: ") :].split(".", 1)[0].strip()
        return f"Chưa khớp (nhận thành '{predicted}'). Bấm R để viết lại."
    return msg


class _AdaptiveStackedLayout(QStackedLayout):
    """QStackedLayout whose geometry queries track only the active page."""

    def sizeHint(self) -> QSize:
        current = self.currentWidget()
        return current.sizeHint() if current is not None else super().sizeHint()

    def minimumSize(self) -> QSize:
        current = self.currentWidget()
        return current.minimumSizeHint() if current is not None else super().minimumSize()

    def hasHeightForWidth(self) -> bool:
        current = self.currentWidget()
        return current.hasHeightForWidth() if current is not None else False

    def heightForWidth(self, width: int) -> int:
        current = self.currentWidget()
        if current is None:
            return -1
        return (
            current.heightForWidth(width)
            if current.hasHeightForWidth()
            else current.sizeHint().height()
        )


class _AdaptiveStack(QWidget):
    """Stacked container backed by ``_AdaptiveStackedLayout``."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        self._stack_layout = _AdaptiveStackedLayout(self)
        self._stack_layout.setContentsMargins(0, 0, 0, 0)
        self._stack_layout.currentChanged.connect(self._on_current_changed)

    def addWidget(self, widget: QWidget) -> int:
        index = self._stack_layout.addWidget(widget)
        self._on_current_changed(self._stack_layout.currentIndex())
        return index

    def setCurrentWidget(self, widget: QWidget) -> None:
        if self._stack_layout.currentWidget() is widget:
            return
        self._stack_layout.setCurrentWidget(widget)
        self._invalidate_ancestors()

    def currentWidget(self) -> QWidget | None:
        return self._stack_layout.currentWidget()

    def _on_current_changed(self, current_index: int) -> None:
        for idx in range(self._stack_layout.count()):
            page = self._stack_layout.widget(idx)
            if page is None:
                continue
            policy = (
                QSizePolicy.Policy.Preferred if idx == current_index else QSizePolicy.Policy.Ignored
            )
            page.setSizePolicy(policy, policy)
        self._invalidate_ancestors()

    def _invalidate_ancestors(self) -> None:
        self._stack_layout.invalidate()
        self.updateGeometry()
        parent = self.parentWidget()
        while parent is not None:
            parent_layout = parent.layout()
            if parent_layout is not None:
                parent_layout.invalidate()
            parent.updateGeometry()
            if isinstance(parent, QScrollArea):
                break
            parent = parent.parentWidget()


class ExperimentRunnerWidget(QWidget):
    """Display scheduled trials, facilitator F1/F2/F3 controls, rest timer, and #40 forms."""

    state_changed = pyqtSignal(object, arguments=["state"])
    backspace_requested = pyqtSignal(arguments=[])
    rewrite_requested = pyqtSignal(arguments=[])
    facilitator_false_start_requested = pyqtSignal(arguments=[])
    facilitator_false_end_requested = pyqtSignal(arguments=[])
    facilitator_note_requested = pyqtSignal(str, arguments=["note"])
    create_session_requested = pyqtSignal(str, arguments=["output_dir"])
    layout_mode_changed = pyqtSignal(bool, arguments=["expanded"])

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._session: RunnerSession | None = None
        self._last_rendered_state: RunnerState | None = None
        self._last_rendered_block_index: int = 0
        self._last_rendered_view: RunnerViewState | None = None
        self._last_status_kind: Literal["neutral", "ok", "error"] | None = None
        self._last_flash_text: str = ""
        self._expanded_phase: bool = False

        # Shared session status header
        self.participant_input = QLineEdit("P01", self)
        self.participant_input.setObjectName("experimentParticipantId")
        self.participant_input.setPlaceholderText("VD: P01, P02...")
        self.participant_input.setMinimumWidth(0)
        self.participant_label = QLabel("P01", self)
        self.participant_label.hide()
        self.mechanism_label = QLabel("M2 · Chụm ngón", self)
        self.mechanism_label.setWordWrap(True)
        self.phase_label = QLabel("Thiết lập", self)
        self.phase_label.setWordWrap(True)
        self.block_progress_label = QLabel("—", self)
        self.block_progress_label.setWordWrap(True)
        self.message_label = QLabel(
            "Nhập mã người thử, chọn thư mục CSV và bấm 'Tạo phiên mới'.",
            self,
        )
        self.message_label.setWordWrap(True)

        # Session CSV folder initializer (visible in SETUP / FINISHED or when unconfigured)
        self.session_setup_bar = QFrame(self)
        self.session_setup_bar.setObjectName("sessionSetupBar")
        self.session_setup_bar.setFrameShape(QFrame.Shape.StyledPanel)
        self.session_setup_bar.setStyleSheet(
            f"QFrame#sessionSetupBar {{ background-color: {BG_ELEVATED}; "
            f"border: 1px solid {BORDER_SUBTLE}; border-radius: 6px; padding: 6px; }}"
        )
        dir_label = QLabel("Thư mục lưu CSV:", self.session_setup_bar)
        self.output_dir_input = QLineEdit(
            str(DEFAULT_EXPERIMENT_OUTPUT_DIR),
            self.session_setup_bar,
        )
        self.output_dir_input.setMinimumWidth(0)
        self.browse_output_dir_button = QPushButton("Chọn...", self.session_setup_bar)
        self.browse_output_dir_button.clicked.connect(self._browse_output_dir)
        self.create_session_button = QPushButton("Tạo phiên mới", self.session_setup_bar)
        self.create_session_button.clicked.connect(self._request_create_session)

        setup_layout = QVBoxLayout(self.session_setup_bar)
        setup_layout.setContentsMargins(6, 4, 6, 4)
        setup_layout.setSpacing(4)
        setup_layout.addWidget(dir_label)
        setup_row = QHBoxLayout()
        setup_row.setContentsMargins(0, 0, 0, 0)
        setup_row.setSpacing(4)
        setup_row.addWidget(self.output_dir_input, stretch=1)
        setup_row.addWidget(self.browse_output_dir_button)
        setup_layout.addLayout(setup_row)
        setup_layout.addWidget(self.create_session_button)

        # Page 0: Setup / Pre-block ready / Warm-up / Formal trial view
        self.target_label = QLabel("—", self)
        self.target_label.setObjectName("experimentTargetCharacter")
        self.target_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.target_label.setStyleSheet("font-size: 48px; font-weight: bold;")
        self.code_progress_label = QLabel("—", self)
        self.code_progress_label.setWordWrap(True)
        self.attempt_label = QLabel("—", self)
        self.attempt_label.setWordWrap(True)

        self.start_button = QPushButton("Bắt đầu phiên", self)
        self.start_button.setProperty("role", "primary")
        self.begin_block_button = QPushButton("Bắt đầu block", self)
        self.begin_block_button.setProperty("role", "primary")
        self.start_button.clicked.connect(self._start_session)
        self.begin_block_button.clicked.connect(self._begin_block)
        self.begin_block_button.setEnabled(False)

        # Discreet facilitator corner controls (F1/F2/F3, non-modal & silent)
        self.facilitator_bar = QFrame(self)
        self.facilitator_bar.setFrameShape(QFrame.Shape.StyledPanel)
        self.facilitator_bar.setStyleSheet(_FACILITATOR_IDLE_STYLE)
        self.facilitator_indicator_label = QLabel(
            "ĐPV [F1 FS: 0 | F2 FE: 0 | F3 Note: 0]",
            self.facilitator_bar,
        )
        self.facilitator_indicator_label.setWordWrap(True)
        self.facilitator_note_input = QLineEdit(self.facilitator_bar)
        self.facilitator_note_input.setMinimumWidth(0)
        self.facilitator_note_input.setPlaceholderText("Ghi chú sự cố (F3)...")
        self.facilitator_note_input.returnPressed.connect(lambda: self.trigger_facilitator_note())
        self.facilitator_note_button = QPushButton("F3", self.facilitator_bar)
        self.facilitator_note_button.setMaximumWidth(40)
        self.facilitator_note_button.clicked.connect(lambda: self.trigger_facilitator_note())

        fac_layout = QVBoxLayout(self.facilitator_bar)
        fac_layout.setContentsMargins(6, 4, 6, 4)
        fac_layout.setSpacing(4)
        fac_layout.addWidget(self.facilitator_indicator_label)
        fac_note_row = QHBoxLayout()
        fac_note_row.setContentsMargins(0, 0, 0, 0)
        fac_note_row.setSpacing(4)
        fac_note_row.addWidget(self.facilitator_note_input, stretch=1)
        fac_note_row.addWidget(self.facilitator_note_button)
        fac_layout.addLayout(fac_note_row)

        self._indicator_timer = QTimer(self)
        self._indicator_timer.setSingleShot(True)
        self._indicator_timer.timeout.connect(self._clear_facilitator_flash)

        self._trial_page = QWidget(self)
        trial_layout = QVBoxLayout(self._trial_page)
        trial_layout.setContentsMargins(0, 0, 0, 0)
        trial_layout.setSpacing(6)
        trial_layout.addWidget(self.target_label)
        trial_layout.addWidget(self.code_progress_label)
        trial_layout.addWidget(self.attempt_label)
        trial_layout.addWidget(self.start_button)
        trial_layout.addWidget(self.begin_block_button)
        trial_layout.addWidget(self.facilitator_bar)
        trial_layout.addStretch(1)

        # Page 1: PRE_BLOCK Borg CR10 form (#40)
        self._pre_borg_page = QWidget(self)
        self.pre_borg_form = BorgFormWidget(
            self._pre_borg_page,
            title="Borg CR10 — Trước block",
            prompt="Chọn mức độ mỏi tay hiện tại trước khi bắt đầu cơ chế này:",
        )
        self.pre_borg_form.submitted.connect(self._on_pre_borg_submitted)
        pre_borg_layout = QVBoxLayout(self._pre_borg_page)
        pre_borg_layout.setContentsMargins(0, 0, 0, 0)
        pre_borg_layout.addWidget(_center_constrained(self.pre_borg_form, self._pre_borg_page))
        pre_borg_layout.addStretch(1)

        # Page 2: POST_BLOCK / REST_NEXT_BLOCK (countdown + inline skip confirm + Borg/NASA-TLX)
        self._post_block_page = QWidget(self)
        post_inner = QWidget(self._post_block_page)
        self.rest_banner = QFrame(post_inner)
        self.rest_banner.setObjectName("restBanner")
        self.rest_banner.setFrameShape(QFrame.Shape.StyledPanel)
        self.rest_banner.setStyleSheet(
            f"QFrame#restBanner {{ background-color: {BG_ELEVATED}; "
            f"border: 1px solid {ACCENT_HOVER}; border-radius: 6px; padding: 6px; }} "
            "QLabel { color: #E0F2FE; font-weight: bold; }"
        )
        self.rest_countdown_label = QLabel("Nghỉ giữa block: 02:00", self.rest_banner)
        self.rest_countdown_label.setWordWrap(True)
        self.rest_countdown_label.setStyleSheet(
            "font-size: 20px; font-weight: bold; color: #38bdf8;"
        )
        self.rest_ergonomic_tip_label = QLabel(
            "Hãy hạ tay xuống bàn, thả lỏng vai và cổ tay trong thời gian nghỉ "
            "để giảm mỏi tay (Gorilla Arm).",
            self.rest_banner,
        )
        self.rest_ergonomic_tip_label.setWordWrap(True)
        self.rest_ergonomic_tip_label.setStyleSheet(
            "color: #cbd5e1; font-size: 13px; font-weight: normal;"
        )
        self.skip_rest_button = QPushButton("Bỏ qua nghỉ (Điều phối viên)", post_inner)
        self.skip_rest_button.setStyleSheet(
            "QPushButton { background-color: transparent; color: #94A3B8; "
            "border: 1px solid #334155; border-radius: 6px; padding: 4px 8px; "
            "font-size: 11px; } "
            "QPushButton:hover { color: #E2E8F0; border-color: #64748B; }"
        )
        self.skip_rest_button.clicked.connect(self._request_skip_rest_confirmation)

        self.skip_confirm_bar = QWidget(post_inner)
        self.skip_confirm_label = QLabel(
            "Xác nhận điều phối viên muốn bỏ qua thời gian nghỉ?",
            self.skip_confirm_bar,
        )
        self.skip_confirm_label.setWordWrap(True)
        self.confirm_skip_rest_button = QPushButton("Xác nhận bỏ qua", self.skip_confirm_bar)
        self.cancel_skip_rest_button = QPushButton("Hủy", self.skip_confirm_bar)
        self.confirm_skip_rest_button.clicked.connect(self._confirm_skip_rest)
        self.cancel_skip_rest_button.clicked.connect(self._cancel_skip_rest)
        skip_confirm_layout = QVBoxLayout(self.skip_confirm_bar)
        skip_confirm_layout.setContentsMargins(0, 4, 0, 0)
        skip_confirm_layout.setSpacing(4)
        skip_confirm_layout.addWidget(self.skip_confirm_label)
        skip_confirm_btns = QHBoxLayout()
        skip_confirm_btns.setContentsMargins(0, 0, 0, 0)
        skip_confirm_btns.addWidget(self.confirm_skip_rest_button)
        skip_confirm_btns.addWidget(self.cancel_skip_rest_button)
        skip_confirm_layout.addLayout(skip_confirm_btns)
        self.skip_confirm_bar.setVisible(False)

        rest_banner_layout = QVBoxLayout(self.rest_banner)
        rest_banner_layout.setContentsMargins(6, 6, 6, 6)
        rest_banner_layout.setSpacing(6)
        rest_banner_layout.addWidget(self.rest_countdown_label)
        rest_banner_layout.addWidget(self.rest_ergonomic_tip_label)

        self._post_form_stack = _AdaptiveStack(post_inner)
        self.post_borg_form = BorgFormWidget(
            self._post_form_stack,
            title="Borg CR10 — Sau block",
            prompt="Chọn mức độ mỏi tay ngay sau khi hoàn tất block này:",
        )
        self.post_borg_form.submitted.connect(self._on_post_borg_submitted)

        self.nasa_tlx_form = NasaTlxFormWidget(self._post_form_stack)
        self.nasa_tlx_form.submitted.connect(self._on_nasa_tlx_submitted)

        self._rest_only_label = QLabel(
            "Đã lưu Borg & NASA-TLX. Vui lòng nghỉ tay đến khi hết đồng hồ đếm ngược.",
            self._post_form_stack,
        )
        self._rest_only_label.setWordWrap(True)

        self._post_form_stack.addWidget(self.post_borg_form)
        self._post_form_stack.addWidget(self.nasa_tlx_form)
        self._post_form_stack.addWidget(self._rest_only_label)

        post_inner_layout = QVBoxLayout(post_inner)
        post_inner_layout.setContentsMargins(0, 0, 0, 0)
        post_inner_layout.setSpacing(8)
        post_inner_layout.addWidget(self.rest_banner)
        post_inner_layout.addWidget(self.skip_rest_button, alignment=Qt.AlignmentFlag.AlignRight)
        post_inner_layout.addWidget(self.skip_confirm_bar)
        post_inner_layout.addWidget(self._post_form_stack)

        post_block_layout = QVBoxLayout(self._post_block_page)
        post_block_layout.setContentsMargins(0, 0, 0, 0)
        post_block_layout.setSpacing(8)
        post_block_layout.addWidget(_center_constrained(post_inner, self._post_block_page))
        post_block_layout.addStretch(1)

        # Page 3: END_SESSION SUS + Preference Ranking (#40)
        self._end_session_page = QWidget(self)
        self.sus_ranking_form = SusRankingFormWidget(self._end_session_page)
        self.sus_ranking_form.submitted.connect(self._on_sus_submitted)
        end_session_layout = QVBoxLayout(self._end_session_page)
        end_session_layout.setContentsMargins(0, 0, 0, 0)
        end_session_layout.addWidget(
            _center_constrained(self.sus_ranking_form, self._end_session_page)
        )

        # Page 4: FINISHED summary
        self._finished_page = QWidget(self)
        self.finished_summary_label = QLabel("Hoàn tất phiên thực nghiệm.", self._finished_page)
        self.finished_summary_label.setWordWrap(True)
        finished_layout = QVBoxLayout(self._finished_page)
        finished_layout.setContentsMargins(0, 0, 0, 0)
        finished_layout.addWidget(self.finished_summary_label)
        finished_layout.addStretch(1)

        self._phase_stack = _AdaptiveStack(self)
        self._phase_stack.addWidget(self._trial_page)
        self._phase_stack.addWidget(self._pre_borg_page)
        self._phase_stack.addWidget(self._post_block_page)
        self._phase_stack.addWidget(self._end_session_page)
        self._phase_stack.addWidget(self._finished_page)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setVerticalSpacing(4)
        form.addRow("Mã người thử", self.participant_input)
        form.addRow("Cơ chế", self.mechanism_label)
        form.addRow("Giai đoạn", self.phase_label)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(5)
        layout.addLayout(form)
        layout.addWidget(self.block_progress_label)
        layout.addWidget(self.message_label)
        layout.addWidget(self.session_setup_bar)
        layout.addWidget(self._phase_stack, stretch=1)
        self._root_layout = layout

    @property
    def session(self) -> RunnerSession | None:
        return self._session

    @staticmethod
    def is_expanded_state(state: RunnerViewState | None) -> bool:
        """Return True during questionnaire, rest, or summary phases where camera is unused."""
        if state is None:
            return False
        if state.state is RunnerState.PRE_BLOCK:
            return state.questionnaires_enabled and not state.borg_pre_done
        return state.state in (
            RunnerState.POST_BLOCK,
            RunnerState.REST_NEXT_BLOCK,
            RunnerState.END_SESSION,
            RunnerState.FINISHED,
        )

    @property
    def is_expanded_phase(self) -> bool:
        """Return True when the widget is currently displaying an expanded phase."""
        return self._expanded_phase

    @staticmethod
    def build_participant_hud(state: RunnerViewState | None) -> ExperimentTargetHud | None:
        """Build an active-trial participant overlay HUD for CameraView, or None when idle."""
        if (
            state is None
            or state.state not in (RunnerState.WARM_UP, RunnerState.FORMAL_CODES)
            or not state.target_char
        ):
            return None
        phase_label = "Làm quen" if state.state is RunnerState.WARM_UP else f"Mã {state.code_index}"
        slot_count = len(state.code_chars) if state.code_chars else 4
        slots = tuple("✓" if idx < state.completed_in_code else "_" for idx in range(slot_count))
        attempt_text = (
            f"Lần thử {state.attempt_no}/{state.max_attempts}" if state.attempt_no else ""
        )
        raw_msg = state.message.strip()
        if raw_msg in ("", "Warm-up"):
            status_text = ""
        elif raw_msg.startswith("Incorrect: ") and "." in raw_msg:
            predicted = raw_msg[len("Incorrect: ") :].split(".", 1)[0].strip()
            status_text = f"Sai ('{predicted}') · Bấm R viết lại"
        else:
            status_text = _format_runner_message(state)
        status_kind: Literal["neutral", "ok", "error"] = "neutral"
        if raw_msg == "Correct":
            status_kind = "ok"
        elif raw_msg.startswith("Incorrect:") or raw_msg in (
            "Task Failed",
            "Maximum attempts reached.",
        ):
            status_kind = "error"
        return ExperimentTargetHud(
            target_char=state.target_char,
            phase_label=phase_label,
            code_slots=slots,
            attempt_text=attempt_text,
            status_text=status_text,
            status_kind=status_kind,
        )

    def _browse_output_dir(self) -> None:
        current = self.output_dir_input.text().strip() or str(DEFAULT_EXPERIMENT_OUTPUT_DIR)
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục lưu dữ liệu thực nghiệm",
            current,
        )
        if chosen:
            self.output_dir_input.setText(chosen)

    def _request_create_session(self) -> None:
        self.create_session_requested.emit(self.output_dir_input.text().strip())

    def set_status_message(
        self,
        text: str,
        *,
        kind: Literal["neutral", "ok", "error"] = "neutral",
    ) -> None:
        """Update status ``message_label`` text with high-contrast error/ready styling."""
        if self.message_label.text() != text:
            self.message_label.setText(text)
        if kind != self._last_status_kind:
            if kind == "error":
                self.message_label.setStyleSheet(
                    "background-color: #450A0A; color: #FECACA; border: 1px solid #EF4444; "
                    "border-radius: 6px; padding: 5px 7px; font-weight: 600;"
                )
            elif kind == "ok":
                self.message_label.setStyleSheet(
                    "background-color: #064E3B; color: #A7F3D0; border: 1px solid #10D692; "
                    "border-radius: 6px; padding: 5px 7px; font-weight: 600;"
                )
            else:
                self.message_label.setStyleSheet("")
            self._last_status_kind = kind

    def stop_timers(self) -> None:
        """Stop transient facilitator timers and restore idle corner bar styling."""
        self._indicator_timer.stop()
        self._last_flash_text = ""
        self.facilitator_bar.setStyleSheet(_FACILITATOR_IDLE_STYLE)

    def set_session(self, session: RunnerSession | None) -> None:
        """Attach a prepared session and render its current state."""
        self.stop_timers()
        self._session = session
        self._last_rendered_state = None
        self._last_rendered_block_index = 0
        self._last_rendered_view = None
        self.pre_borg_form.reset()
        self.post_borg_form.reset()
        self.nasa_tlx_form.reset()
        self.sus_ranking_form.reset()
        self.skip_confirm_bar.setVisible(False)
        self.facilitator_note_input.clear()
        self.start_button.setEnabled(session is not None and session.state is RunnerState.SETUP)
        self._render(session.view if session is not None else None)

    def set_view_state(self, state: RunnerViewState) -> None:
        self._render(state)

    def trigger_facilitator_flag(self, flag: Literal["false_start", "false_end"]) -> bool:
        """Record facilitator F1/F2 observation on the active trial with subtle corner flash."""
        if self._session is None:
            return False
        recorded = self._session.record_observer_flag(flag)
        if not recorded:
            return False
        tag = "F1 (FS)" if flag == "false_start" else "F2 (FE)"
        self._flash_facilitator(f"Đã ghi {tag}")
        self._render(self._session.view)
        if flag == "false_start":
            self.facilitator_false_start_requested.emit()
        else:
            self.facilitator_false_end_requested.emit()
        return True

    def trigger_facilitator_note(self, note: str | None = None) -> bool:
        """Record facilitator F3 technical note on the active trial without modal interruption."""
        if self._session is None:
            return False
        raw_note = self.facilitator_note_input.text() if note is None else note
        recorded = self._session.record_facilitator_note(raw_note)
        if not recorded:
            return False
        resolved = raw_note.strip() or DEFAULT_FACILITATOR_NOTE
        if note is None:
            self.facilitator_note_input.clear()
            if self.facilitator_note_input.hasFocus():
                self.facilitator_note_input.clearFocus()
        self._flash_facilitator("Đã ghi F3 (Note)")
        self._render(self._session.view)
        self.facilitator_note_requested.emit(resolved)
        return True

    def _flash_facilitator(self, tag: str) -> None:
        self._last_flash_text = tag
        self.facilitator_bar.setStyleSheet(_FACILITATOR_FLASH_STYLE)
        self._indicator_timer.start(800)

    def _clear_facilitator_flash(self) -> None:
        self._last_flash_text = ""
        self.facilitator_bar.setStyleSheet(_FACILITATOR_IDLE_STYLE)
        if self._session is not None:
            self._update_facilitator_label(self._session.view)

    def _update_facilitator_label(self, state: RunnerViewState) -> None:
        base = (
            f"ĐPV [F1 FS: {state.obs_false_start} | "
            f"F2 FE: {state.obs_false_end} | "
            f"F3 Note: {state.obs_note_count}]"
        )
        if self._last_flash_text:
            self.facilitator_indicator_label.setText(f"{base} · {self._last_flash_text}")
        else:
            self.facilitator_indicator_label.setText(base)

    def _start_session(self) -> None:
        if self._session is None:
            return
        participant_id = normalize_participant_id_input(self.participant_input.text())
        if participant_id and participant_id != self.participant_input.text():
            self.participant_input.setText(participant_id)
        try:
            state = self._session.start(participant_id)
        except (ValueError, RuntimeError) as exc:
            self.set_status_message(str(exc), kind="error")
            return
        self._render(state)
        self.state_changed.emit(state)

    def _begin_block(self) -> None:
        if self._session is None:
            return
        try:
            state = self._session.begin_block()
        except (ValueError, RuntimeError) as exc:
            self.message_label.setText(str(exc))
            return
        self._render(state)
        self.state_changed.emit(state)

    def _on_pre_borg_submitted(self, score: float) -> None:
        if self._session is None:
            return
        try:
            state = self._session.submit_pre_block_borg(score)
        except (ValueError, RuntimeError) as exc:
            self.message_label.setText(str(exc))
            return
        self._render(state)
        self.state_changed.emit(state)

    def _on_post_borg_submitted(self, score: float) -> None:
        if self._session is None:
            return
        try:
            state = self._session.submit_post_block_borg(score)
        except (ValueError, RuntimeError) as exc:
            self.message_label.setText(str(exc))
            return
        self._render(state)
        self.state_changed.emit(state)

    def _on_nasa_tlx_submitted(self, subscales: dict[str, float]) -> None:
        if self._session is None:
            return
        try:
            state = self._session.submit_post_block_nasa_tlx(subscales)
        except (ValueError, RuntimeError) as exc:
            self.message_label.setText(str(exc))
            return
        self._render(state)
        self.state_changed.emit(state)

    def _on_sus_submitted(self, payload: object) -> None:
        if self._session is None or not isinstance(payload, SusRankingSubmission):
            return
        try:
            state = self._session.submit_session_summary(
                sus_answers=payload.sus_answers,
                rank_1st=payload.rank_1st,
                rank_2nd=payload.rank_2nd,
                rank_3rd=payload.rank_3rd,
                comment=payload.comment,
            )
        except (ValueError, RuntimeError) as exc:
            self.message_label.setText(str(exc))
            return
        self._render(state)
        self.state_changed.emit(state)

    def _request_skip_rest_confirmation(self) -> None:
        self.skip_confirm_bar.setVisible(True)

    def _cancel_skip_rest(self) -> None:
        self.skip_confirm_bar.setVisible(False)

    def _confirm_skip_rest(self) -> None:
        self.skip_confirm_bar.setVisible(False)
        if self._session is None:
            return
        state = self._session.skip_rest()
        self._render(state)
        self.state_changed.emit(state)

    def _render(self, state: RunnerViewState | None) -> None:
        if (
            state is not None
            and state == self._last_rendered_view
            and self._last_status_kind == "neutral"
            and not self._last_flash_text
        ):
            return

        expanded = self.is_expanded_state(state)
        expanded_changed = expanded != self._expanded_phase
        if expanded_changed:
            self._expanded_phase = expanded
            if expanded:
                self._root_layout.setContentsMargins(32, 16, 32, 16)
            else:
                self._root_layout.setContentsMargins(6, 6, 6, 6)
            self.layout_mode_changed.emit(expanded)

        if state is None:
            self._last_rendered_view = None
            self.mechanism_label.setText("M2 · Chụm ngón")
            self.sus_ranking_form.set_ranking_enabled(False)
            self.participant_input.setEnabled(True)
            self.session_setup_bar.setVisible(True)
            self.start_button.setEnabled(False)
            self.begin_block_button.setEnabled(False)
            self.set_status_message(
                "Nhập mã người tham gia, chọn thư mục CSV và bấm 'Tạo phiên mới'.",
                kind="neutral",
            )
            self._phase_stack.setCurrentWidget(self._trial_page)
            self.updateGeometry()
            return

        prev_phase_widget = self._phase_stack.currentWidget()
        prev_post_widget = self._post_form_stack.currentWidget()
        self.sus_ranking_form.set_ranking_enabled(state.total_blocks > 1)

        state_changed = (
            state.state is not self._last_rendered_state
            or state.block_index != self._last_rendered_block_index
        )
        if state_changed:
            self.skip_confirm_bar.setVisible(False)
            if state.state is RunnerState.PRE_BLOCK and not state.borg_pre_done:
                self.pre_borg_form.reset()
            elif state.state is RunnerState.POST_BLOCK and not state.borg_post_done:
                self.post_borg_form.reset()
                self.nasa_tlx_form.reset()
            elif state.state is RunnerState.END_SESSION:
                self.sus_ranking_form.reset()
        self._last_rendered_state = state.state
        self._last_rendered_block_index = state.block_index

        self.participant_label.setText(state.participant_id or "—")
        if state.participant_id and state.state is not RunnerState.SETUP:
            self.participant_input.setText(state.participant_id)
        self.mechanism_label.setText(_MECHANISM_LABELS.get(state.mechanism, state.mechanism or "—"))
        self.phase_label.setText(
            _PHASE_LABELS.get(state.state, state.state.value.replace("_", " ").title())
        )
        self.target_label.setText(state.target_char or "—")
        self.attempt_label.setText(
            f"Lần thử {state.attempt_no}/{state.max_attempts}" if state.attempt_no else "—"
        )
        if state.code_chars:
            slots = ["✓" if index < state.completed_in_code else "_" for index in range(4)]
            self.code_progress_label.setText(f"Mã {state.code_index}: [{' '.join(slots)}]")
        else:
            self.code_progress_label.setText(
                "Làm quen: 4 ký tự" if state.phase == "warm_up" else "—"
            )
        self.block_progress_label.setText(
            f"Block {state.block_index}/{state.total_blocks}"
            if state.block_index and state.total_blocks
            else "—"
        )
        self.set_status_message(_format_runner_message(state), kind="neutral")
        show_setup = state.state in (RunnerState.SETUP, RunnerState.FINISHED)
        self.session_setup_bar.setVisible(show_setup)
        self.start_button.setEnabled(state.state is RunnerState.SETUP and self._session is not None)
        can_begin_block = state.state is RunnerState.PRE_BLOCK and (
            not state.questionnaires_enabled or state.borg_pre_done
        )
        self.begin_block_button.setEnabled(can_begin_block)
        self.participant_input.setEnabled(show_setup)
        self._update_facilitator_label(state)

        # Select active phase page cleanly
        if state.state is RunnerState.PRE_BLOCK and state.questionnaires_enabled:
            if not state.borg_pre_done:
                self._phase_stack.setCurrentWidget(self._pre_borg_page)
            else:
                self._phase_stack.setCurrentWidget(self._trial_page)
        elif state.state in (RunnerState.POST_BLOCK, RunnerState.REST_NEXT_BLOCK):
            show_rest = state.rest_remaining_s > 0.0 or state.state is RunnerState.REST_NEXT_BLOCK
            self.rest_banner.setVisible(show_rest)
            self.skip_rest_button.setVisible(show_rest)
            countdown_text = f"Nghỉ giữa block: {format_countdown_mmss(state.rest_remaining_s)}"
            if self.rest_countdown_label.text() != countdown_text:
                self.rest_countdown_label.setText(countdown_text)
            if not show_rest:
                self.skip_confirm_bar.setVisible(False)
            if state.state is RunnerState.POST_BLOCK:
                if not state.borg_post_done:
                    self._post_form_stack.setCurrentWidget(self.post_borg_form)
                else:
                    self._post_form_stack.setCurrentWidget(self.nasa_tlx_form)
            else:
                self._rest_only_label.setText(
                    "Đã lưu Borg & NASA-TLX. Vui lòng nghỉ tay đến khi hết đồng hồ đếm ngược."
                    if state.questionnaires_enabled
                    else "Vui lòng nghỉ tay đến khi hết đồng hồ đếm ngược."
                )
                self._post_form_stack.setCurrentWidget(self._rest_only_label)
            self._phase_stack.setCurrentWidget(self._post_block_page)
        elif state.state is RunnerState.END_SESSION:
            self._phase_stack.setCurrentWidget(self._end_session_page)
        elif state.state is RunnerState.FINISHED:
            summary_lines = [f"Hoàn tất phiên thực nghiệm cho {state.participant_id or '—'}."]
            if self._session is not None:
                summary_lines.append(f"Dữ liệu thử nghiệm: {self._session.official_csv_path.name}")
                if self._session.block_questionnaires_path is not None:
                    summary_lines.append(
                        f"Bảng hỏi từng block: {self._session.block_questionnaires_path.name}"
                    )
                if self._session.session_summary_path is not None:
                    summary_lines.append(
                        f"Tổng hợp phiên: {self._session.session_summary_path.name}"
                    )
            self.finished_summary_label.setText("\n".join(summary_lines))
            self._phase_stack.setCurrentWidget(self._finished_page)
        else:
            self._phase_stack.setCurrentWidget(self._trial_page)
        if (
            state_changed
            or expanded_changed
            or self._phase_stack.currentWidget() is not prev_phase_widget
            or self._post_form_stack.currentWidget() is not prev_post_widget
        ):
            self.updateGeometry()
        self._last_rendered_view = state

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is None:
            super().keyPressEvent(event)
            return
        if event.isAutoRepeat():
            event.accept()
            return
        key = event.key()
        if key == Qt.Key.Key_F1:
            self.trigger_facilitator_flag("false_start")
            event.accept()
            return
        if key == Qt.Key.Key_F2:
            self.trigger_facilitator_flag("false_end")
            event.accept()
            return
        if key == Qt.Key.Key_F3:
            self.trigger_facilitator_note()
            event.accept()
            return
        if key == Qt.Key.Key_Backspace:
            self.backspace_requested.emit()
            event.accept()
            return
        if key == Qt.Key.Key_R:
            self.rewrite_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent | None) -> None:
        self.stop_timers()
        super().closeEvent(event)
