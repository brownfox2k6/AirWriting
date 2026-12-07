"""Qt presentation for the pure-Python scheduled experiment session."""

from __future__ import annotations

from typing import Any, cast

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QFormLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from airwriting.experiment.runner_session import RunnerSession, RunnerState, RunnerViewState


class ExperimentRunnerWidget(QWidget):
    """Display target and progress while forwarding keyboard actions to MainWindow."""

    state_changed = pyqtSignal(object, arguments=["state"])
    backspace_requested = pyqtSignal(arguments=[])
    rewrite_requested = pyqtSignal(arguments=[])

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._session: RunnerSession | None = None

        self.participant_input = QLineEdit("P00", self)
        self.participant_input.setObjectName("experimentParticipantId")
        self.participant_label = QLabel("P00", self)
        self.mechanism_label = QLabel("—", self)
        self.phase_label = QLabel("Setup", self)
        self.target_label = QLabel("—", self)
        self.target_label.setObjectName("experimentTargetCharacter")
        self.target_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.target_label.setStyleSheet("font-size: 72px; font-weight: bold;")
        self.code_progress_label = QLabel("—", self)
        self.attempt_label = QLabel("—", self)
        self.block_progress_label = QLabel("—", self)
        self.message_label = QLabel("Enter a participant ID to begin.", self)
        self.message_label.setWordWrap(True)

        self.start_button = QPushButton("Start participant", self)
        self.begin_block_button = QPushButton("Begin block", self)
        self.start_button.clicked.connect(self._start_session)
        self.begin_block_button.clicked.connect(self._begin_block)

        form = QFormLayout()
        form.addRow("Participant", self.participant_input)
        form.addRow("Mechanism", self.mechanism_label)
        form.addRow("Phase", self.phase_label)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.target_label)
        layout.addWidget(self.code_progress_label)
        layout.addWidget(self.attempt_label)
        layout.addWidget(self.block_progress_label)
        layout.addWidget(self.message_label)
        layout.addWidget(self.start_button)
        layout.addWidget(self.begin_block_button)
        layout.addStretch(1)
        self.begin_block_button.setEnabled(False)

    @property
    def session(self) -> RunnerSession | None:
        return self._session

    def set_session(self, session: RunnerSession | None) -> None:
        """Attach a prepared session and render its current state."""
        self._session = session
        self.start_button.setEnabled(session is not None and session.state is RunnerState.SETUP)
        self._render(session.view if session is not None else None)

    def set_view_state(self, state: RunnerViewState) -> None:
        self._render(state)

    def _start_session(self) -> None:
        if self._session is None:
            return
        try:
            state = self._session.start(self.participant_input.text().strip())
        except (ValueError, RuntimeError) as exc:
            self.message_label.setText(str(exc))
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

    def _render(self, state: RunnerViewState | None) -> None:
        if state is None:
            self.start_button.setEnabled(False)
            self.begin_block_button.setEnabled(False)
            return
        self.participant_label.setText(state.participant_id or "—")
        if state.participant_id:
            self.participant_input.setText(state.participant_id)
        self.mechanism_label.setText(state.mechanism or "—")
        self.phase_label.setText(state.state.value.replace("_", " ").title())
        self.target_label.setText(state.target_char or "—")
        self.attempt_label.setText(
            f"Attempt {state.attempt_no}/{state.max_attempts}" if state.attempt_no else "—"
        )
        if state.code_chars:
            slots = ["✓" if index < state.completed_in_code else "_" for index in range(4)]
            self.code_progress_label.setText(f"Code {state.code_index}: [{' '.join(slots)}]")
        else:
            self.code_progress_label.setText(
                "Warm-up: 4 characters" if state.phase == "warm_up" else "—"
            )
        self.block_progress_label.setText(
            f"Block {state.block_index}/{state.total_blocks}"
            if state.block_index and state.total_blocks
            else "—"
        )
        self.message_label.setText(state.message or " ")
        self.start_button.setEnabled(state.state is RunnerState.SETUP and self._session is not None)
        self.begin_block_button.setEnabled(state.state is RunnerState.PRE_BLOCK)
        self.participant_input.setEnabled(state.state is RunnerState.SETUP)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is None:
            super().keyPressEvent(event)
            return
        if event.isAutoRepeat():
            event.accept()
            return
        if event.key() == Qt.Key.Key_Backspace:
            self.backspace_requested.emit()
            event.accept()
            return
        if event.key() == Qt.Key.Key_R:
            self.rewrite_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)
