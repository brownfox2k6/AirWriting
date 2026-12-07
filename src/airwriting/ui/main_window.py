"""Main PyQt6 application window with Demo Mode switcher, live threshold tuning, and controls."""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

from PyQt6.QtCore import QEvent, QObject, QSignalBlocker, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QImage, QKeyEvent, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from airwriting.config import AppConfig, load_config, save_config, validate_config
from airwriting.core.camera import CameraWorker, FrameSource, Handedness, OpenCVFrameSource
from airwriting.core.collector import DEFAULT_COLLECTION_DIR
from airwriting.core.tracking import HandDetector, HandTracker, TrackingResult, TrackingState
from airwriting.core.trajectory import Stroke
from airwriting.experiment.runner_session import RunnerSession, RunnerState, RunnerViewState
from airwriting.experiment.telemetry import TelemetryCsvWriter
from airwriting.interaction.hand_pose import HandPose, PoseDebouncer, classify_hand_pose
from airwriting.interaction.m1_dwell import M1DwellMechanism
from airwriting.interaction.m2_gesture import M2GestureMechanism
from airwriting.interaction.m3_spacebar import M3SpacebarMechanism
from airwriting.interaction.state_machine import (
    InteractionMechanism,
    InteractionSnapshot,
    InteractionState,
)
from airwriting.recognition.base import Recognizer
from airwriting.ui.camera_view import CameraViewWidget
from airwriting.ui.data_collector import DataCollectorWidget
from airwriting.ui.dwell_buttons import (
    DwellButtonController,
    DwellButtonId,
    DwellButtonState,
    OutputTextBuffer,
)
from airwriting.ui.earcons import EarconPlayer
from airwriting.ui.experiment_runner import ExperimentRunnerWidget
from airwriting.ui.threshold_panel import DemoMechanismId, ThresholdPanel, get_mechanism_guide

DEFAULT_DEMO_CONFIG_PATH = Path.home() / ".config" / "airwriting" / "demo_config.json"


class AppMode(StrEnum):
    """Top-level workspace modes hosted by MainWindow."""

    DEMO = "demo"
    DATA_COLLECTOR = "data_collector"
    EXPERIMENT_RUNNER = "experiment_runner"


class MainWindow(QMainWindow):
    """Primary AirWriting PyQt6 window hosting Demo Mode & Data Collector Mode."""

    handedness_changed = pyqtSignal(object, arguments=["handedness"])
    text_changed = pyqtSignal(str, arguments=["text"])
    dwell_action_triggered = pyqtSignal(str, arguments=["button_id"])
    sample_committed = pyqtSignal(object, arguments=["sample"])
    mechanism_changed = pyqtSignal(object, arguments=["mechanism_id"])
    config_changed = pyqtSignal(object, arguments=["config"])
    app_mode_changed = pyqtSignal(object, arguments=["mode"])

    def __init__(
        self,
        config: AppConfig,
        *,
        frame_source_factory: Callable[[], FrameSource] | None = None,
        hand_detector_factory: Callable[[], HandDetector] | None = None,
        interaction_mechanism: InteractionMechanism | None = None,
        dwell_button_controller: DwellButtonController | None = None,
        earcon_player: EarconPlayer | None = None,
        config_save_path: Path | str | None = None,
        collection_output_dir: Path | str | None = None,
        experiment_session: RunnerSession | None = None,
        camera_index: int = 0,
        auto_start: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._config_save_path = (
            Path(config_save_path) if config_save_path is not None else DEFAULT_DEMO_CONFIG_PATH
        )
        self._collection_output_dir = (
            Path(collection_output_dir)
            if collection_output_dir is not None
            else DEFAULT_COLLECTION_DIR
        )
        self._app_mode = AppMode.DEMO
        self._experiment_session = experiment_session
        self._camera_index = camera_index
        self._frame_source_factory: Callable[[], FrameSource] = (
            frame_source_factory
            if frame_source_factory is not None
            else lambda: OpenCVFrameSource(camera_index=self._camera_index)
        )
        self._hand_detector_factory = hand_detector_factory
        self._interaction_mechanism: InteractionMechanism | None = (
            interaction_mechanism
            if interaction_mechanism is not None
            else M3SpacebarMechanism(config)
        )
        self._active_mechanism_id = self._infer_mechanism_id(self._interaction_mechanism)
        self._interaction_snapshot: InteractionSnapshot | None = None
        self._last_interaction_state: InteractionState | None = None
        self._earcon_player = earcon_player if earcon_player is not None else EarconPlayer()
        self._dwell_buttons: DwellButtonController = (
            dwell_button_controller
            if dwell_button_controller is not None
            else DwellButtonController()
        )
        self._text_buffer = OutputTextBuffer()
        self._feedback_message = ""
        self._handedness = Handedness.RIGHT
        self._fps = 0.0
        self._frame_aspect_ratio = 1.0
        self._tracking_result: TrackingResult | None = None
        self._hand_pose = HandPose.UNKNOWN
        self._pose_debouncer = PoseDebouncer(debounce_s=config.m2_gesture.debounce_s)
        self._tracker: HandTracker | None = None
        self._worker: CameraWorker | None = None

        self.setWindowTitle("AirWriting — Demo Mode (Trạm tra cứu & Cơ chế M1/M2/M3)")
        self.resize(1120, 740)

        self._camera_view = CameraViewWidget(config.roi, parent=self)
        self._camera_view.set_dwell_button_state(
            DwellButtonState(regions=self._dwell_buttons.regions)
        )
        self._camera_view.dwell_button_clicked.connect(self._handle_dwell_action)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._tracking_state_label = QLabel(TrackingState.OUT_OF_RANGE.display_label, parent=self)
        self._pose_label = QLabel(f"Dáng tay: {HandPose.UNKNOWN.display_label}", parent=self)
        self._fps_label = QLabel("FPS: 0.0", parent=self)
        self._handedness_label = QLabel(
            f"Tay thuận: {self._handedness.display_label}",
            parent=self,
        )

        self.right_hand_button = QPushButton("Phải", parent=self)
        self.right_hand_button.setCheckable(True)
        self.right_hand_button.setChecked(True)

        self.left_hand_button = QPushButton("Trái", parent=self)
        self.left_hand_button.setCheckable(True)

        self._hand_group = QButtonGroup(self)
        self._hand_group.setExclusive(True)
        self._hand_group.addButton(self.right_hand_button)
        self._hand_group.addButton(self.left_hand_button)

        self.right_hand_button.clicked.connect(lambda: self.set_handedness(Handedness.RIGHT))
        self.left_hand_button.clicked.connect(lambda: self.set_handedness(Handedness.LEFT))

        self.retry_button = QPushButton("Thử lại", parent=self)
        self.retry_button.clicked.connect(self.start_camera)

        self.audio_toggle_button = QPushButton(parent=self)
        self.audio_toggle_button.setCheckable(True)
        self.audio_toggle_button.setChecked(self._earcon_player.enabled)
        self._update_audio_toggle_label(self._earcon_player.enabled)
        self.audio_toggle_button.toggled.connect(self._set_audio_enabled)

        # Demo Mode output text buffer bar & fallback click/keyboard controls
        self._output_label = QLabel("Chuỗi:", parent=self)
        self.output_text_display = QLineEdit(parent=self)
        self.output_text_display.setReadOnly(True)
        self.output_text_display.setPlaceholderText("Các ký tự đã commit sẽ hiện ở đây...")

        self.undo_stroke_button = QPushButton("Undo 1 nét", parent=self)
        self.undo_stroke_button.clicked.connect(self.undo_last_stroke)

        self.clear_canvas_button = QPushButton("Clear chữ", parent=self)
        self.clear_canvas_button.clicked.connect(self.clear_canvas)

        self.backspace_button = QPushButton("Backspace", parent=self)
        self.backspace_button.clicked.connect(self.backspace_character)

        self.clear_text_button = QPushButton("Xóa chuỗi", parent=self)
        self.clear_text_button.clicked.connect(self.clear_output_text)

        self.copy_button = QPushButton("Copy", parent=self)
        self.copy_button.clicked.connect(self.copy_text_to_clipboard)

        self._feedback_label = QLabel("", parent=self)
        self._feedback_timer = QTimer(self)
        self._feedback_timer.setSingleShot(True)
        self._feedback_timer.timeout.connect(self._clear_feedback)

        # Hot-swappable M1/M2/M3 mechanism controls, dynamic guide & collapsible threshold tuner
        self.m1_button = QPushButton("M1 Dwell", parent=self)
        self.m2_button = QPushButton("M2 Cử chỉ", parent=self)
        self.m3_button = QPushButton("M3 Space", parent=self)
        self._mechanism_buttons: dict[DemoMechanismId, QPushButton] = {
            DemoMechanismId.M1: self.m1_button,
            DemoMechanismId.M2: self.m2_button,
            DemoMechanismId.M3: self.m3_button,
        }
        self._mechanism_group = QButtonGroup(self)
        self._mechanism_group.setExclusive(True)
        for mech_id, button in self._mechanism_buttons.items():
            button.setCheckable(True)
            button.setChecked(mech_id is self._active_mechanism_id)
            self._mechanism_group.addButton(button)
            button.clicked.connect(lambda _checked=False, mid=mech_id: self.select_mechanism(mid))

        self.instruction_body_label = QLabel(
            get_mechanism_guide(self._active_mechanism_id, config=config).formatted_summary(),
            parent=self,
        )
        self.instruction_body_label.setWordWrap(True)

        self.settings_toggle_button = QPushButton("Tinh chỉnh ngưỡng ▸", parent=self)
        self.settings_toggle_button.setCheckable(True)
        self.settings_toggle_button.setChecked(False)
        self.settings_toggle_button.toggled.connect(self._set_threshold_panel_visible)

        self.threshold_panel = ThresholdPanel(config, parent=self)
        self.threshold_panel.setVisible(False)
        self.threshold_panel.config_changed.connect(self.apply_config)
        self.threshold_panel.save_requested.connect(self.save_current_config)
        self.threshold_panel.reset_requested.connect(self.reset_default_config)

        # Workspace mode switcher (Demo Mode vs Data Collector Mode)
        self.demo_mode_button = QPushButton("Demo Mode", parent=self)
        self.demo_mode_button.setCheckable(True)
        self.demo_mode_button.setChecked(True)

        self.collector_mode_button = QPushButton("Thu thập dữ liệu", parent=self)
        self.collector_mode_button.setCheckable(True)

        self.experiment_mode_button = QPushButton("Experiment Runner", parent=self)
        self.experiment_mode_button.setCheckable(True)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self.demo_mode_button)
        self._mode_group.addButton(self.collector_mode_button)
        self._mode_group.addButton(self.experiment_mode_button)

        self.demo_mode_button.clicked.connect(lambda: self.set_app_mode(AppMode.DEMO))
        self.collector_mode_button.clicked.connect(
            lambda: self.set_app_mode(AppMode.DATA_COLLECTOR)
        )
        self.experiment_mode_button.clicked.connect(
            lambda: self.set_app_mode(AppMode.EXPERIMENT_RUNNER)
        )

        self.data_collector_widget = DataCollectorWidget(
            config,
            output_dir=self._collection_output_dir,
            parent=self,
        )
        self.data_collector_widget.sample_saved.connect(
            lambda path: self._show_feedback(f"Đã lưu mẫu: {Path(path).name}")
        )
        self.data_collector_widget.sample_discarded.connect(
            lambda: self._show_feedback("Đã hủy mẫu — viết lại")
        )

        self.experiment_runner_widget = ExperimentRunnerWidget(parent=self)
        self.experiment_runner_widget.set_session(experiment_session)
        self.experiment_runner_widget.state_changed.connect(self._on_runner_state_changed)
        self.experiment_runner_widget.backspace_requested.connect(self._runner_backspace)
        self.experiment_runner_widget.rewrite_requested.connect(self._runner_rewrite)
        self._runner_timer = QTimer(self)
        self._runner_timer.setInterval(200)
        self._runner_timer.timeout.connect(self._tick_runner)

        self._setup_shortcuts()
        self._build_layout()
        for child in self.findChildren(QWidget):
            child.installEventFilter(self)

        if auto_start:
            self.start_camera()

    @staticmethod
    def _infer_mechanism_id(mechanism: InteractionMechanism | None) -> DemoMechanismId:
        if mechanism is None:
            return DemoMechanismId.M3
        name = mechanism.name.upper()
        if name.startswith("M1"):
            return DemoMechanismId.M1
        if name.startswith("M2"):
            return DemoMechanismId.M2
        return DemoMechanismId.M3

    def _set_threshold_panel_visible(self, visible: bool) -> None:
        self.threshold_panel.setVisible(visible)
        self.settings_toggle_button.setText(
            "Tinh chỉnh ngưỡng ▾" if visible else "Tinh chỉnh ngưỡng ▸"
        )

    def _setup_shortcuts(self) -> None:
        self._undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self._undo_shortcut.activated.connect(self.undo_last_stroke)

        self._clear_shortcut = QShortcut(QKeySequence("Escape"), self)
        self._clear_shortcut.activated.connect(self.clear_canvas)

        self._backspace_shortcut = QShortcut(QKeySequence("Backspace"), self)
        self._backspace_shortcut.activated.connect(self.backspace_character)

        self._copy_shortcut = QShortcut(QKeySequence("Ctrl+Shift+C"), self)
        self._copy_shortcut.activated.connect(self.copy_text_to_clipboard)

    def _build_layout(self) -> None:
        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        controls.addWidget(self.demo_mode_button)
        controls.addWidget(self.collector_mode_button)
        controls.addWidget(self.experiment_mode_button)
        controls.addWidget(self._handedness_label)
        controls.addWidget(self.right_hand_button)
        controls.addWidget(self.left_hand_button)
        controls.addStretch(1)
        controls.addWidget(self._tracking_state_label)
        controls.addWidget(self._pose_label)
        controls.addWidget(self._fps_label)
        controls.addWidget(self.audio_toggle_button)
        controls.addWidget(self.retry_button)

        self._output_bar_widget = QWidget(central)
        output_bar = QHBoxLayout(self._output_bar_widget)
        output_bar.setContentsMargins(0, 0, 0, 0)
        output_bar.setSpacing(8)
        output_bar.addWidget(self._output_label)
        output_bar.addWidget(self.output_text_display, stretch=1)
        output_bar.addWidget(self.undo_stroke_button)
        output_bar.addWidget(self.clear_canvas_button)
        output_bar.addWidget(self.backspace_button)
        output_bar.addWidget(self.clear_text_button)
        output_bar.addWidget(self.copy_button)
        output_bar.addWidget(self._feedback_label)

        sidebar = QWidget(self)
        sidebar.setMinimumWidth(300)
        sidebar.setMaximumWidth(370)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(10)

        switcher_group = QGroupBox("Cơ chế tương tác", parent=sidebar)
        switcher_row = QHBoxLayout(switcher_group)
        switcher_row.setSpacing(6)
        switcher_row.addWidget(self.m1_button)
        switcher_row.addWidget(self.m2_button)
        switcher_row.addWidget(self.m3_button)

        self._demo_panel = QWidget(sidebar)
        demo_layout = QVBoxLayout(self._demo_panel)
        demo_layout.setContentsMargins(0, 0, 0, 0)
        demo_layout.setSpacing(10)
        guide_group = QGroupBox("Hướng dẫn thao tác nhanh", parent=self._demo_panel)
        guide_layout = QVBoxLayout(guide_group)
        guide_layout.addWidget(self.instruction_body_label)
        demo_layout.addWidget(guide_group)
        demo_layout.addWidget(self.settings_toggle_button)
        demo_layout.addWidget(self.threshold_panel)
        demo_layout.addStretch(1)

        self._collector_panel = QWidget(sidebar)
        collector_layout = QVBoxLayout(self._collector_panel)
        collector_layout.setContentsMargins(0, 0, 0, 0)
        collector_layout.setSpacing(8)
        collector_layout.addWidget(self.data_collector_widget)
        collector_layout.addStretch(1)

        self._experiment_panel = QWidget(sidebar)
        experiment_layout = QVBoxLayout(self._experiment_panel)
        experiment_layout.setContentsMargins(0, 0, 0, 0)
        experiment_layout.addWidget(self.experiment_runner_widget)
        experiment_layout.addStretch(1)

        self._mode_stack = QStackedWidget(sidebar)
        self._mode_stack.addWidget(self._demo_panel)
        self._mode_stack.addWidget(self._collector_panel)
        self._mode_stack.addWidget(self._experiment_panel)

        sidebar_layout.addWidget(switcher_group)
        sidebar_layout.addWidget(self._mode_stack, stretch=1)
        self._sidebar_layout = sidebar_layout

        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._camera_view, stretch=1)
        body.addWidget(sidebar)

        root_layout.addLayout(controls)
        root_layout.addWidget(self._output_bar_widget)
        root_layout.addLayout(body, stretch=1)
        self.setCentralWidget(central)

    @property
    def handedness(self) -> Handedness:
        return self._handedness

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def camera_view(self) -> CameraViewWidget:
        return self._camera_view

    @property
    def status_message(self) -> str:
        return self._camera_view.status_message

    @property
    def tracking_result(self) -> TrackingResult | None:
        return self._tracking_result

    @property
    def tracking_state(self) -> TrackingState:
        if self._tracking_result is None:
            return TrackingState.OUT_OF_RANGE
        return self._tracking_result.state

    @property
    def hand_pose(self) -> HandPose:
        return self._hand_pose

    @property
    def output_text(self) -> str:
        return self._text_buffer.text

    @property
    def feedback_message(self) -> str:
        return self._feedback_message

    @property
    def interaction_mechanism(self) -> InteractionMechanism | None:
        return self._interaction_mechanism

    @property
    def interaction_snapshot(self) -> InteractionSnapshot | None:
        return self._interaction_snapshot

    @property
    def dwell_button_controller(self) -> DwellButtonController:
        return self._dwell_buttons

    @property
    def active_mechanism_id(self) -> DemoMechanismId:
        return self._active_mechanism_id

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def app_mode(self) -> AppMode:
        return self._app_mode

    @property
    def experiment_session(self) -> RunnerSession | None:
        return self._experiment_session

    def configure_experiment(
        self,
        official_csv_path: Path | str,
        *,
        warmup_csv_path: Path | str | None = None,
        recognizer: Recognizer | None = None,
        mobilenet_checkpoint: Path | str | None = None,
    ) -> RunnerSession:
        """Create a runner session with caller-selected output paths and optional recognizer."""
        if (
            warmup_csv_path is not None
            and Path(warmup_csv_path).resolve() == Path(official_csv_path).resolve()
        ):
            raise ValueError("Official and warm-up telemetry must use separate CSV files")
        if self._experiment_session is not None:
            self._experiment_session.close()
        official_writer = TelemetryCsvWriter(official_csv_path)
        warmup_writer: TelemetryCsvWriter | None = None
        try:
            if warmup_csv_path is not None:
                warmup_writer = TelemetryCsvWriter(warmup_csv_path)
            session = RunnerSession(
                self._config,
                recognizer=recognizer,
                mobilenet_checkpoint=mobilenet_checkpoint,
                official_writer=official_writer,
                warmup_writer=warmup_writer,
            )
        except Exception:
            official_writer.close()
            if warmup_writer is not None:
                warmup_writer.close()
            raise
        self.set_experiment_session(session)
        return session

    def set_experiment_session(self, session: RunnerSession | None) -> None:
        """Attach a session; the runner never chooses or regenerates schedule data itself."""
        if self._experiment_session is not None and self._experiment_session is not session:
            self._experiment_session.close()
        self._experiment_session = session
        self.experiment_runner_widget.set_session(session)
        self._update_mechanism_controls()

    def _runner_block_active(self) -> bool:
        return self._experiment_session is not None and self._experiment_session.state not in (
            RunnerState.SETUP,
            RunnerState.FINISHED,
        )

    def _update_mechanism_controls(self) -> None:
        enabled = not self._runner_block_active()
        for button in self._mechanism_buttons.values():
            button.setEnabled(enabled)

    def _on_runner_state_changed(self, state: RunnerViewState) -> None:
        self.experiment_runner_widget.set_view_state(state)
        session = self._experiment_session
        if session is None:
            return
        if state.state is RunnerState.PRE_BLOCK and session.schedule is not None:
            block = session.schedule.blocks[state.block_index - 1]
            mechanism_id = DemoMechanismId(block.mechanism)
            if self._interaction_mechanism is not None:
                self._interaction_mechanism.reset()
            self._dwell_buttons.reset()
            self._reset_hand_pose()
            self.set_interaction_mechanism(self._create_mechanism(mechanism_id))
            self.mechanism_changed.emit(mechanism_id)
        self._update_mechanism_controls()

    def _tick_runner(self) -> None:
        session = self._experiment_session
        if session is None or self._app_mode is not AppMode.EXPERIMENT_RUNNER:
            return
        previous = session.state
        state = session.tick()
        self.experiment_runner_widget.set_view_state(state)
        if state.state is not previous:
            self._on_runner_state_changed(state)

    def _runner_rewrite(self) -> None:
        session = self._experiment_session
        if session is None or session.state not in (
            RunnerState.WARM_UP,
            RunnerState.FORMAL_CODES,
        ):
            return
        snapshot = self._interaction_snapshot
        active_stroke = (
            Stroke(points=tuple(snapshot.active_stroke))
            if snapshot is not None and snapshot.active_stroke
            else None
        )
        state = session.rewrite_current(active_stroke=active_stroke)
        if self._interaction_mechanism is not None:
            self._interaction_mechanism.clear()
        self._publish_interaction_snapshot(None)
        self.experiment_runner_widget.set_view_state(state)

    def _runner_backspace(self) -> None:
        session = self._experiment_session
        if (
            session is None
            or self._interaction_mechanism is None
            or session.state not in (RunnerState.WARM_UP, RunnerState.FORMAL_CODES)
            or session.awaiting_rewrite
        ):
            return
        snapshot = self._interaction_snapshot
        active_stroke = (
            Stroke(points=tuple(snapshot.active_stroke))
            if snapshot is not None and snapshot.active_stroke
            else None
        )
        removed = self._interaction_mechanism.undo_last_stroke()
        session.record_backspace(removed=removed, active_stroke=active_stroke)
        if removed:
            self._refresh_snapshot_after_undo()

    def _runner_snapshot(self, snapshot: InteractionSnapshot) -> None:
        session = self._experiment_session
        if session is None or self._app_mode is not AppMode.EXPERIMENT_RUNNER:
            return
        session.on_interaction_snapshot(snapshot, timestamp_s=self._tracking_timestamp())
        if snapshot.committed_sample is not None:
            state = session.on_committed_sample(
                snapshot.committed_sample,
                timestamp_s=self._tracking_timestamp(),
            )
            if not state.awaiting_rewrite and self._interaction_mechanism is not None:
                self._interaction_mechanism.clear()
                self._publish_interaction_snapshot(None)
            self.experiment_runner_widget.set_view_state(state)
            self._update_mechanism_controls()

    def _tracking_timestamp(self) -> float | None:
        return None if self._tracking_result is None else self._tracking_result.timestamp

    def set_app_mode(self, mode: AppMode) -> None:
        """Switch between Demo, Data Collector, and Experiment Runner cleanly."""
        for btn, target in (
            (self.demo_mode_button, AppMode.DEMO),
            (self.collector_mode_button, AppMode.DATA_COLLECTOR),
            (self.experiment_mode_button, AppMode.EXPERIMENT_RUNNER),
        ):
            blocker = QSignalBlocker(btn)
            btn.setChecked(mode is target)
            del blocker
        if mode is self._app_mode:
            return
        self._app_mode = mode
        self._reset_interaction_state()
        self._dwell_buttons.reset()
        self._camera_view.set_dwell_button_state(
            DwellButtonState(regions=self._dwell_buttons.regions)
        )
        self._mode_stack.setCurrentWidget(
            {
                AppMode.DEMO: self._demo_panel,
                AppMode.DATA_COLLECTOR: self._collector_panel,
                AppMode.EXPERIMENT_RUNNER: self._experiment_panel,
            }[mode]
        )
        self._output_bar_widget.setVisible(mode is AppMode.DEMO)
        self._backspace_shortcut.setEnabled(mode is not AppMode.EXPERIMENT_RUNNER)
        self.setWindowTitle(
            {
                AppMode.DEMO: "AirWriting — Demo Mode (Trạm tra cứu & Cơ chế M1/M2/M3)",
                AppMode.DATA_COLLECTOR: "AirWriting — Data Collector Mode (Thu thập quỹ đạo JSON)",
                AppMode.EXPERIMENT_RUNNER: "AirWriting — Experiment Runner",
            }[mode]
        )
        if mode is AppMode.EXPERIMENT_RUNNER:
            self._runner_timer.start()
        else:
            self._runner_timer.stop()
        self._update_mechanism_controls()
        self.app_mode_changed.emit(mode)

    def _create_mechanism(self, mechanism_id: DemoMechanismId) -> InteractionMechanism:
        if mechanism_id is DemoMechanismId.M1:
            return M1DwellMechanism(self._config)
        if mechanism_id is DemoMechanismId.M2:
            return M2GestureMechanism(self._config, aspect_ratio=self._frame_aspect_ratio)
        return M3SpacebarMechanism(self._config)

    def select_mechanism(self, mechanism_id: DemoMechanismId) -> InteractionMechanism:
        """Hot-swap between M1, M2, and M3 cleanly, resetting strokes & updating the guide."""
        if self._runner_block_active():
            if self._interaction_mechanism is not None:
                return self._interaction_mechanism
            return self._create_mechanism(mechanism_id)
        if self._interaction_mechanism is not None:
            self._interaction_mechanism.reset()
        self._dwell_buttons.reset()
        self._camera_view.set_dwell_button_state(
            DwellButtonState(regions=self._dwell_buttons.regions)
        )
        self._reset_hand_pose()

        new_mechanism = self._create_mechanism(mechanism_id)
        self.set_interaction_mechanism(new_mechanism)
        self.mechanism_changed.emit(mechanism_id)
        return new_mechanism

    def apply_config(self, config: AppConfig) -> None:
        """Validate & apply ``AppConfig`` immediately to tracker, debouncer, & mechanism."""
        validate_config(config)
        self._config = config
        self._pose_debouncer.set_debounce_s(config.m2_gesture.debounce_s)
        if self._tracker is not None:
            self._tracker.set_one_euro_config(config.one_euro)
        if isinstance(
            self._interaction_mechanism,
            (M1DwellMechanism, M2GestureMechanism, M3SpacebarMechanism),
        ):
            self._interaction_mechanism.update_config(config)
        self.threshold_panel.set_config(config)
        self.data_collector_widget.set_config(config)
        self.instruction_body_label.setText(
            get_mechanism_guide(self._active_mechanism_id, config=config).formatted_summary()
        )
        self.config_changed.emit(config)

    def save_current_config(self, path: Path | str | None = None) -> Path:
        """Persist current tuned parameters to ``path`` (or ``config_save_path``)."""
        destination = Path(path) if path is not None else self._config_save_path
        save_config(self._config, destination)
        self._show_feedback(f"Đã lưu cấu hình: {destination.name}")
        return destination

    def reset_default_config(self) -> AppConfig:
        """Restore all live thresholds and panel inputs back to default configuration."""
        defaults = load_config()
        self.apply_config(defaults)
        self._show_feedback("Đã khôi phục mặc định")
        return defaults

    def set_interaction_mechanism(self, mechanism: InteractionMechanism | None) -> None:
        """Attach or swap the active InteractionMechanism seam."""
        self._interaction_mechanism = mechanism
        if mechanism is not None:
            self._active_mechanism_id = self._infer_mechanism_id(mechanism)
            for mid, button in self._mechanism_buttons.items():
                blocker = QSignalBlocker(button)
                button.setChecked(mid is self._active_mechanism_id)
                del blocker
            self.instruction_body_label.setText(
                get_mechanism_guide(
                    self._active_mechanism_id, config=self._config
                ).formatted_summary()
            )
        self._publish_interaction_snapshot(None)

    def _update_audio_toggle_label(self, enabled: bool) -> None:
        self.audio_toggle_button.setText("Âm thanh: Bật" if enabled else "Âm thanh: Tắt")

    def _set_audio_enabled(self, enabled: bool) -> None:
        self._earcon_player.set_enabled(enabled)
        self._update_audio_toggle_label(enabled)

    def _publish_interaction_snapshot(self, snapshot: InteractionSnapshot | None) -> None:
        if snapshot is None:
            self._interaction_snapshot = None
            self._last_interaction_state = None
        else:
            previous_state = self._last_interaction_state or InteractionState.HOVER
            self._earcon_player.notify_transition(previous_state, snapshot.state)
            self._last_interaction_state = snapshot.state
            self._interaction_snapshot = snapshot
        self._camera_view.set_interaction_snapshot(snapshot)
        if snapshot is not None:
            self._runner_snapshot(snapshot)

    def set_handedness(self, handedness: Handedness) -> None:
        """Update dominant writing hand immediately and emit `handedness_changed`."""
        self.right_hand_button.setChecked(handedness is Handedness.RIGHT)
        self.left_hand_button.setChecked(handedness is Handedness.LEFT)
        if handedness is self._handedness:
            return
        self._handedness = handedness
        self._handedness_label.setText(f"Tay thuận: {handedness.display_label}")
        if self._tracker is not None:
            self._tracker.set_dominant_hand(handedness)
        self._reset_hand_pose()
        self.handedness_changed.emit(handedness)

    def append_character(self, text: str) -> None:
        """Append committed character(s) to the Demo Mode output text buffer."""
        if not text:
            return
        self._text_buffer.append(text)
        self._sync_output_text()

    def backspace_character(self) -> bool:
        """Delete the last character in the output text buffer."""
        removed = self._text_buffer.backspace()
        if removed:
            self._sync_output_text()
        return removed

    def clear_output_text(self) -> None:
        """Clear all characters from the output text buffer."""
        if self._text_buffer.is_empty:
            return
        self._text_buffer.clear()
        self._sync_output_text()

    def undo_last_stroke(self) -> bool:
        """Undo the active stroke or the most recent completed stroke on the canvas."""
        if self._interaction_mechanism is None:
            return False
        removed = self._interaction_mechanism.undo_last_stroke()
        if removed:
            self._refresh_snapshot_after_undo()
            self._show_feedback("Đã hoàn tác 1 nét")
        return removed

    def clear_canvas(self) -> None:
        """Clear all active and completed strokes currently drawn on the canvas."""
        if self._interaction_mechanism is None:
            return
        self._interaction_mechanism.clear()
        if self._interaction_snapshot is not None:
            cleared = InteractionSnapshot(
                state=InteractionState.HOVER
                if self._interaction_snapshot.cursor_roi is not None
                else InteractionState.OUT_OF_RANGE,
                mechanism_name=self._interaction_mechanism.name,
                completed_strokes=(),
                active_stroke=(),
                cursor_roi=self._interaction_snapshot.cursor_roi,
                progress=0.0,
                committed_sample=None,
            )
            self._publish_interaction_snapshot(cleared)
        self._show_feedback("Đã xóa chữ đang viết")

    def copy_text_to_clipboard(self) -> str:
        """Copy the current output text buffer to QApplication.clipboard() with visual feedback."""
        text = self.output_text
        if not text:
            self._show_feedback("Chuỗi đang trống")
            return ""
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self._show_feedback("Đã sao chép!")
        return text

    def _sync_output_text(self) -> None:
        text = self._text_buffer.text
        self.output_text_display.setText(text)
        self.text_changed.emit(text)

    def _refresh_snapshot_after_undo(self) -> None:
        snap = self._interaction_snapshot
        if snap is None or self._interaction_mechanism is None:
            return
        if snap.active_stroke:
            new_completed = snap.completed_strokes
            new_active: tuple = ()
        elif snap.completed_strokes:
            new_completed = snap.completed_strokes[:-1]
            new_active = ()
        else:
            return
        new_state = (
            InteractionState.WAITING_NEXT_STROKE if new_completed else InteractionState.HOVER
        )
        updated = InteractionSnapshot(
            state=new_state if snap.cursor_roi is not None else InteractionState.OUT_OF_RANGE,
            mechanism_name=self._interaction_mechanism.name,
            completed_strokes=new_completed,
            active_stroke=new_active,
            cursor_roi=snap.cursor_roi,
            progress=0.0,
            committed_sample=None,
        )
        self._publish_interaction_snapshot(updated)

    def _show_feedback(self, message: str, duration_ms: int = 2000) -> None:
        self._feedback_message = message
        self._feedback_label.setText(message)
        self._camera_view.set_feedback_banner(message)
        self._feedback_timer.start(duration_ms)

    def _clear_feedback(self) -> None:
        self._feedback_message = ""
        self._feedback_label.setText("")
        self._camera_view.set_feedback_banner("")

    def _handle_dwell_action(self, button_id: str) -> None:
        handlers: dict[str, Callable[[], object]] = {
            DwellButtonId.UNDO: self.undo_last_stroke,
            DwellButtonId.CLEAR: self.clear_canvas,
            DwellButtonId.COPY: self.copy_text_to_clipboard,
        }
        action = handlers.get(button_id)
        if action is not None:
            action()
        self.dwell_action_triggered.emit(button_id)

    def process_tracking_result(self, result: TrackingResult) -> InteractionSnapshot | None:
        """Advance tracking display, virtual dwell buttons, and the interaction mechanism."""
        self._set_tracking_result(result)
        if isinstance(self._interaction_mechanism, M2GestureMechanism):
            self._interaction_mechanism.set_aspect_ratio(self._frame_aspect_ratio)
        raw_pose = classify_hand_pose(result.landmarks, aspect_ratio=self._frame_aspect_ratio)
        stable_pose = self._pose_debouncer.update(raw_pose, result.timestamp)
        self._set_hand_pose(stable_pose)

        hover_roi = result.roi_point if result.state is TrackingState.HOVER else None
        dwell_state = self._dwell_buttons.update(hover_roi, timestamp_s=result.timestamp)
        self._camera_view.set_dwell_button_state(dwell_state)

        if dwell_state.triggered_id is not None:
            self._handle_dwell_action(dwell_state.triggered_id)

        if self._interaction_mechanism is None:
            return None

        runner_ink_enabled = self._app_mode is not AppMode.EXPERIMENT_RUNNER or (
            self._experiment_session is not None
            and self._experiment_session.state in (RunnerState.WARM_UP, RunnerState.FORMAL_CODES)
            and not self._experiment_session.awaiting_rewrite
        )
        snapshot = self._interaction_mechanism.update(
            result,
            timestamp_s=result.timestamp,
            suppress_ink=dwell_state.suppress_ink or not runner_ink_enabled,
        )
        self._publish_interaction_snapshot(snapshot)

        if snapshot.committed_sample is not None:
            if self._app_mode is AppMode.DATA_COLLECTOR:
                roi_rect = self._camera_view.active_roi_rect()
                roi_size = (
                    (roi_rect.width, roi_rect.height)
                    if roi_rect is not None
                    else snapshot.committed_sample.roi_size
                )
                self.data_collector_widget.set_pending_sample(
                    snapshot.committed_sample,
                    roi_size=roi_size,
                )
            self.sample_committed.emit(snapshot.committed_sample)

        return snapshot

    def start_camera(self) -> None:
        """Start (or restart) the background webcam capture and tracking worker."""
        self.stop_camera()
        self._fps = 0.0
        self._fps_label.setText("FPS: 0.0")
        self._set_tracking_result(None)
        self._reset_hand_pose()
        self._dwell_buttons.reset()
        self._camera_view.set_dwell_button_state(
            DwellButtonState(regions=self._dwell_buttons.regions)
        )
        self._camera_view.set_status_message("Đang kết nối webcam...")

        tracker: HandTracker | None = None
        if self._hand_detector_factory is not None:
            tracker = HandTracker(
                self._hand_detector_factory(),
                self._config.roi,
                self._config.one_euro,
                dominant_hand=self._handedness,
            )
        self._tracker = tracker

        worker = CameraWorker(
            self._frame_source_factory(),
            mirror=True,
            hand_tracker=tracker,
            parent=self,
        )
        worker.frame_ready.connect(self._on_frame_ready)
        worker.tracking_ready.connect(self._on_tracking_ready)
        worker.error_occurred.connect(self._on_camera_error)
        self._worker = worker
        worker.start()

    def stop_camera(self) -> None:
        """Stop the background capture worker and release camera/tracker cleanly."""
        if self._worker is not None:
            worker = self._worker
            self._worker = None
            try:
                worker.frame_ready.disconnect(self._on_frame_ready)
            except TypeError:
                pass
            try:
                worker.tracking_ready.disconnect(self._on_tracking_ready)
            except TypeError:
                pass
            try:
                worker.error_occurred.disconnect(self._on_camera_error)
            except TypeError:
                pass
            worker.stop()
            worker.deleteLater()
        self._reset_interaction_state()
        self._tracker = None
        self._set_tracking_result(None)
        self._reset_hand_pose()
        self._dwell_buttons.reset()

    def _set_tracking_result(self, result: TrackingResult | None) -> None:
        self._tracking_result = result
        state = result.state if result is not None else TrackingState.OUT_OF_RANGE
        self._tracking_state_label.setText(state.display_label)
        self._camera_view.set_tracking_result(result)

    def _set_hand_pose(self, pose: HandPose) -> None:
        self._hand_pose = pose
        self._pose_label.setText(f"Dáng tay: {pose.display_label}")
        self._camera_view.set_hand_pose(pose)

    def _reset_hand_pose(self) -> None:
        self._pose_debouncer.reset()
        self._set_hand_pose(HandPose.UNKNOWN)

    def _reset_interaction_state(self) -> None:
        if self._interaction_mechanism is not None:
            self._interaction_mechanism.reset()
        self._publish_interaction_snapshot(None)

    def _on_frame_ready(self, image: QImage, fps: float) -> None:
        self._fps = fps
        if image.height() > 0:
            self._frame_aspect_ratio = image.width() / image.height()
        self._fps_label.setText(f"FPS: {fps:.1f}")
        self._camera_view.set_frame(image)

    def _on_tracking_ready(self, result: TrackingResult) -> None:
        self.process_tracking_result(result)

    def _on_camera_error(self, message: str) -> None:
        self._reset_interaction_state()
        self._fps = 0.0
        self._fps_label.setText("FPS: 0.0")
        self._set_tracking_result(None)
        self._reset_hand_pose()
        self._dwell_buttons.reset()
        self._camera_view.set_status_message(message)

    def _handle_collector_review_key(self, key: int) -> bool:
        if self._app_mode is not AppMode.DATA_COLLECTOR:
            return False
        return self.data_collector_widget.handle_review_key(key)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is None:
            super().keyPressEvent(event)
            return
        if event.isAutoRepeat():
            event.accept()
            return
        if self._handle_collector_review_key(event.key()):
            event.accept()
            return
        if self._app_mode is AppMode.EXPERIMENT_RUNNER:
            if event.key() == Qt.Key.Key_Backspace:
                self._runner_backspace()
                event.accept()
                return
            if event.key() == Qt.Key.Key_R:
                self._runner_rewrite()
                event.accept()
                return
        if isinstance(self._interaction_mechanism, M3SpacebarMechanism):
            if event.key() == Qt.Key.Key_Space:
                self._interaction_mechanism.on_space_pressed()
                event.accept()
                return
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._interaction_mechanism.on_enter_pressed()
                event.accept()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent | None) -> None:
        if event is None:
            super().keyReleaseEvent(event)
            return
        if event.isAutoRepeat():
            event.accept()
            return
        if isinstance(self._interaction_mechanism, M3SpacebarMechanism):
            if event.key() == Qt.Key.Key_Space:
                self._interaction_mechanism.on_space_released()
                event.accept()
                return
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                event.accept()
                return
        super().keyReleaseEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent | None) -> bool:
        if event is None or isinstance(watched, QAbstractSpinBox):
            return False
        if isinstance(watched, QLineEdit) and not watched.isReadOnly():
            return False
        if isinstance(event, QKeyEvent):
            if (
                self._app_mode is AppMode.DATA_COLLECTOR
                and event.type() is QEvent.Type.KeyPress
                and not event.isAutoRepeat()
                and self._handle_collector_review_key(event.key())
            ):
                event.accept()
                return True
            if (
                self._app_mode is AppMode.EXPERIMENT_RUNNER
                and event.type() is QEvent.Type.KeyPress
                and not event.isAutoRepeat()
                and event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_R)
            ):
                self.keyPressEvent(event)
                return True
            if isinstance(self._interaction_mechanism, M3SpacebarMechanism):
                if event.isAutoRepeat():
                    event.accept()
                    return True
                if event.type() is QEvent.Type.KeyPress:
                    if event.key() in (
                        Qt.Key.Key_Space,
                        Qt.Key.Key_Return,
                        Qt.Key.Key_Enter,
                    ):
                        self.keyPressEvent(event)
                        return True
                elif event.type() is QEvent.Type.KeyRelease:
                    if event.key() in (
                        Qt.Key.Key_Space,
                        Qt.Key.Key_Return,
                        Qt.Key.Key_Enter,
                    ):
                        self.keyReleaseEvent(event)
                        return True
        return False

    def closeEvent(self, event: QCloseEvent | None) -> None:
        self._feedback_timer.stop()
        self._runner_timer.stop()
        self.stop_camera()
        if self._experiment_session is not None:
            self._experiment_session.close()
        super().closeEvent(event)


# alo
# asdasdasdasd
