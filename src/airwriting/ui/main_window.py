"""Main PyQt6 application window with Demo Mode switcher, live threshold tuning, and controls."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from PyQt6.QtCore import QEvent, QObject, QSignalBlocker, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QImage, QKeyEvent, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from airwriting.config import AppConfig, load_config, save_config, validate_config
from airwriting.core.camera import (
    DEFAULT_TARGET_FPS,
    CameraWorker,
    FrameSource,
    Handedness,
    OpenCVFrameSource,
)
from airwriting.core.collector import DEFAULT_COLLECTION_DIR
from airwriting.core.tracking import HandDetector, HandTracker, TrackingResult, TrackingState
from airwriting.core.trajectory import CharacterSample, Stroke
from airwriting.experiment.runner_session import (
    DEFAULT_RUNNER_MECHANISMS,
    Clock,
    RunnerSession,
    RunnerState,
    RunnerViewState,
)
from airwriting.experiment.schedule import generate_participant_schedule
from airwriting.experiment.telemetry import TelemetryCsvWriter
from airwriting.interaction.fatigue import (
    FatigueStatus,
    GorillaArmMonitor,
    PersonalConfusionTracker,
)
from airwriting.interaction.hand_pose import (
    DEFAULT_PINCH_RELEASE_DEBOUNCE_S,
    HandDistanceStatus,
    HandPose,
    PoseDebouncer,
    classify_hand_distance,
    classify_hand_pose,
)
from airwriting.interaction.m1_dwell import M1DwellMechanism
from airwriting.interaction.m2_gesture import M2GestureMechanism
from airwriting.interaction.m3_spacebar import M3SpacebarMechanism
from airwriting.interaction.state_machine import (
    InteractionMechanism,
    InteractionSnapshot,
    InteractionState,
)
from airwriting.recognition.base import Prediction, Recognizer
from airwriting.recognition.dollar_p import preprocess_sample_for_recognition
from airwriting.recognition.factory import DEFAULT_MOBILENET_CHECKPOINT, create_recognizer
from airwriting.ui.camera_view import (
    CameraViewWidget,
    ChemicalDossierOverlay,
    CommitConfirmationHud,
)
from airwriting.ui.data_collector import DataCollectorWidget
from airwriting.ui.dwell_buttons import (
    DwellButtonController,
    DwellButtonId,
    DwellButtonState,
    OutputTextBuffer,
    Top3DwellController,
    default_demo_dwell_durations,
)
from airwriting.ui.earcons import EarconPlayer
from airwriting.ui.experiment_runner import (
    DEFAULT_EXPERIMENT_OUTPUT_DIR,
    ExperimentRunnerWidget,
    normalize_participant_id_input,
)
from airwriting.ui.lab_lookup import (
    MAX_SESSION_HISTORY,
    IncompatibilityAlert,
    LabCatalog,
    LabDossierTab,
    LabLookupDwellController,
    LabLookupPanel,
    LabSampleRecord,
    check_incompatibility,
)
from airwriting.ui.theme import build_app_stylesheet
from airwriting.ui.threshold_panel import DemoMechanismId, ThresholdPanel, get_mechanism_guide
from airwriting.ui.xai_panel import XAIExplainPanel

DEFAULT_DEMO_CONFIG_PATH = Path.home() / ".config" / "airwriting" / "demo_config.json"
UNDO_CLEAR_WINDOW_MS = 4000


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
    predictions_ready = pyqtSignal(list, arguments=["predictions"])
    lab_sample_found = pyqtSignal(object, arguments=["record"])

    def __init__(
        self,
        config: AppConfig,
        *,
        frame_source_factory: Callable[[], FrameSource] | None = None,
        hand_detector_factory: Callable[[], HandDetector] | None = None,
        interaction_mechanism: InteractionMechanism | None = None,
        dwell_button_controller: DwellButtonController | None = None,
        top3_dwell_controller: Top3DwellController | None = None,
        lab_catalog: LabCatalog | None = None,
        lab_dwell_controller: LabLookupDwellController | None = None,
        recognizer: Recognizer | None = None,
        recognizer_factory: Callable[[AppConfig], Recognizer] | None = None,
        earcon_player: EarconPlayer | None = None,
        config_save_path: Path | str | None = None,
        collection_output_dir: Path | str | None = None,
        experiment_session: RunnerSession | None = None,
        camera_index: int = 0,
        target_fps: float = DEFAULT_TARGET_FPS,
        auto_start: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setStyleSheet(build_app_stylesheet())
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
        self._configured_runner_block_index: int | None = None
        self._camera_index = camera_index
        self._target_fps = target_fps
        self._experiment_expanded: bool = False
        self._frame_source_factory: Callable[[], FrameSource] = (
            frame_source_factory
            if frame_source_factory is not None
            else lambda: OpenCVFrameSource(
                camera_index=self._camera_index,
                target_fps=self._target_fps,
            )
        )
        self._hand_detector_factory = hand_detector_factory
        self._frame_aspect_ratio = 1.0
        self._interaction_mechanism: InteractionMechanism | None = (
            interaction_mechanism
            if interaction_mechanism is not None
            else M2GestureMechanism(config, aspect_ratio=self._frame_aspect_ratio)
        )
        self._active_mechanism_id = self._infer_mechanism_id(self._interaction_mechanism)
        self._interaction_snapshot: InteractionSnapshot | None = None
        self._last_interaction_state: InteractionState | None = None
        self._earcon_player = earcon_player if earcon_player is not None else EarconPlayer()
        self._dwell_buttons: DwellButtonController = (
            dwell_button_controller
            if dwell_button_controller is not None
            else DwellButtonController(per_button_durations=default_demo_dwell_durations())
        )
        self._top3_dwell: Top3DwellController = (
            top3_dwell_controller if top3_dwell_controller is not None else Top3DwellController()
        )
        self._lab_catalog: LabCatalog = (
            lab_catalog if lab_catalog is not None else LabCatalog.from_json()
        )
        self._lab_dwell: LabLookupDwellController = (
            lab_dwell_controller if lab_dwell_controller is not None else LabLookupDwellController()
        )
        self._active_dossier_record: LabSampleRecord | None = None
        self._active_dossier_tab: LabDossierTab = LabDossierTab.OVERVIEW
        self._session_lookup_history: list[LabSampleRecord] = []
        self._active_incompatibilities: tuple[IncompatibilityAlert, ...] = ()
        self._xai_auto_collapsed_for_dossier: bool = False
        self._custom_recognizer_injected: bool = recognizer is not None
        self._recognizer: Recognizer | None = recognizer
        self._recognizer_factory: Callable[[AppConfig], Recognizer] = (
            recognizer_factory if recognizer_factory is not None else create_recognizer
        )
        self._last_predictions: tuple[Prediction, ...] = ()
        self._selected_prediction_index: int | None = None
        self._is_low_confidence: bool = False
        self._can_replace_last_char: bool = False
        self._facilitator_drawer_open: bool = False
        self._text_buffer = OutputTextBuffer()
        self._feedback_message = ""
        self._undo_clear_buffer = ""
        self._undo_clear_expected_current = ""
        self._handedness = Handedness.RIGHT
        self._fps = 0.0
        self._tracking_result: TrackingResult | None = None
        self._hand_pose = HandPose.UNKNOWN
        self._hand_distance = HandDistanceStatus.UNKNOWN
        self._pose_debouncer = PoseDebouncer(
            debounce_s=config.m2_gesture.debounce_s,
            release_debounce_s=DEFAULT_PINCH_RELEASE_DEBOUNCE_S,
        )
        self._fatigue_monitor = GorillaArmMonitor()
        self._confusion_tracker = PersonalConfusionTracker()
        self._tracker: HandTracker | None = None
        self._worker: CameraWorker | None = None

        self.setWindowTitle("AirWriting — Trạm tra cứu không chạm")
        self.resize(1200, 760)

        self._camera_view = CameraViewWidget(config.roi, parent=self)
        self._camera_view.set_dwell_button_state(
            DwellButtonState(regions=self._dwell_buttons.regions)
        )
        self._camera_view.dwell_button_clicked.connect(self._handle_dwell_action)
        self._camera_view.top3_candidate_clicked.connect(self.select_prediction_rank)
        self._camera_view.lab_suggestion_clicked.connect(self.select_lab_suggestion)
        self._camera_view.lab_tab_clicked.connect(self.select_lab_dossier_tab)
        self._camera_view.lab_new_lookup_clicked.connect(self.start_new_lab_lookup)
        self._camera_view.lab_copy_clicked.connect(self.copy_text_to_clipboard)
        self._camera_view.retry_camera_clicked.connect(self.start_camera)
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

        # Minimal Demo Mode header controls & Facilitator Drawer toggle
        self._station_title_label = QLabel("Trạm tra cứu Lab", parent=self)
        title_font = self._station_title_label.font()
        title_font.setPointSize(11)
        title_font.setBold(True)
        self._station_title_label.setFont(title_font)

        self.mechanism_badge_label = QLabel("", parent=self)
        self.mechanism_badge_label.setStyleSheet(
            "background-color: #1E293B; color: #E2E8F0; border: 1px solid #334155; "
            "border-radius: 10px; padding: 3px 10px; font-size: 12px; font-weight: bold;"
        )
        self.compact_hint_label = QLabel("", parent=self)
        self.compact_hint_label.hide()

        self.facilitator_drawer_button = QPushButton("⚙ Điều phối", parent=self)
        self.facilitator_drawer_button.setCheckable(True)
        self.facilitator_drawer_button.setChecked(False)
        self.facilitator_drawer_button.setToolTip("Mở/đóng công cụ điều phối (Ctrl+,)")
        self.facilitator_drawer_button.toggled.connect(self.set_facilitator_drawer_visible)

        self._feedback_label = QLabel("", parent=self)
        self._feedback_label.setWordWrap(True)
        self._feedback_label.hide()
        self._feedback_timer = QTimer(self)
        self._feedback_timer.setSingleShot(True)
        self._feedback_timer.timeout.connect(self._clear_feedback)
        self._undo_clear_timer = QTimer(self)
        self._undo_clear_timer.setSingleShot(True)
        self._undo_clear_timer.timeout.connect(self._expire_undo_clear_buffer)
        self._commit_hud_timer = QTimer(self)
        self._commit_hud_timer.setSingleShot(True)
        self._commit_hud_timer.timeout.connect(self._clear_commit_confirmation)

        # Hot-swappable M1/M2/M3 mechanism controls, dynamic guide & collapsible threshold tuner
        self.m1_button = QPushButton(DemoMechanismId.M1.short_label, parent=self)
        self.m2_button = QPushButton(DemoMechanismId.M2.short_label, parent=self)
        self.m3_button = QPushButton(DemoMechanismId.M3.short_label, parent=self)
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

        self.clear_history_button = QPushButton("Xóa nhật ký phiên", parent=self)
        self.clear_history_button.clicked.connect(self.clear_lab_history)

        self.mobilenet_model_button = QPushButton("MobileNetV3", parent=self)
        self.dollar_p_model_button = QPushButton("$P", parent=self)
        self._model_buttons: dict[Literal["dollar_p", "mobilenet_v3"], QPushButton] = {
            "mobilenet_v3": self.mobilenet_model_button,
            "dollar_p": self.dollar_p_model_button,
        }
        self._model_group = QButtonGroup(self)
        self._model_group.setExclusive(True)
        for model_id, button in self._model_buttons.items():
            button.setCheckable(True)
            button.setChecked(model_id == config.recognition.active_model)
            self._model_group.addButton(button)
            button.clicked.connect(
                lambda _checked=False, mid=model_id: self.select_recognition_model(mid)
            )

        self.lab_lookup_panel = LabLookupPanel(
            self._lab_catalog,
            touchless_only=True,
            parent=self,
        )
        self.lab_lookup_panel.suggestion_selected.connect(self.select_lab_suggestion)
        self.lab_lookup_panel.new_lookup_requested.connect(self.start_new_lab_lookup)

        self.low_confidence_banner = QLabel("", parent=self)
        self.low_confidence_banner.setWordWrap(True)
        self.low_confidence_banner.setStyleSheet(
            "background-color: #451a03; color: #fde68a; border: 1px solid #f59e0b; "
            "border-radius: 6px; padding: 6px 8px; font-weight: bold;"
        )
        self.low_confidence_banner.setVisible(False)

        self.xai_panel = XAIExplainPanel(config=config, parent=self)

        self.threshold_panel = ThresholdPanel(config, parent=self)
        self.threshold_panel.setVisible(False)
        self.threshold_panel.config_changed.connect(self.apply_config)
        self.threshold_panel.save_requested.connect(self.save_current_config)
        self.threshold_panel.reset_requested.connect(self.reset_default_config)

        # Workspace mode switcher (Demo Mode vs Data Collector vs Experiment Runner)
        self.demo_mode_button = QPushButton("Tra cứu Lab", parent=self)
        self.demo_mode_button.setCheckable(True)
        self.demo_mode_button.setChecked(True)

        self.collector_mode_button = QPushButton("Thu thập mẫu", parent=self)
        self.collector_mode_button.setCheckable(True)

        self.experiment_mode_button = QPushButton("Thực nghiệm HCI", parent=self)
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
        self.experiment_runner_widget.create_session_requested.connect(
            self.create_experiment_session_from_ui
        )
        self.experiment_runner_widget.layout_mode_changed.connect(self._sync_experiment_layout)
        self._runner_timer = QTimer(self)
        self._runner_timer.setInterval(200)
        self._runner_timer.timeout.connect(self._tick_runner)

        self._setup_shortcuts()
        self._build_layout()
        self._refresh_header_guide()
        self._sync_code_hud()
        self.set_facilitator_drawer_visible(False)
        for child in self.findChildren(QWidget):
            child.installEventFilter(self)

        if auto_start:
            self.start_camera()

    @staticmethod
    def _infer_mechanism_id(mechanism: InteractionMechanism | None) -> DemoMechanismId:
        if mechanism is None:
            return DemoMechanismId.M2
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
        self._clear_shortcut.activated.connect(self._handle_escape_shortcut)

        self._backspace_shortcut = QShortcut(QKeySequence("Backspace"), self)
        self._backspace_shortcut.activated.connect(self.backspace_character)

        self._copy_shortcut = QShortcut(QKeySequence("Ctrl+Shift+C"), self)
        self._copy_shortcut.activated.connect(self.copy_text_to_clipboard)

        self._facilitator_shortcut = QShortcut(QKeySequence("Ctrl+,"), self)
        self._facilitator_shortcut.activated.connect(self.toggle_facilitator_drawer)

    def _build_layout(self) -> None:
        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(8)

        # Ultra-slim minimal header visible at all times (only 1 button in Demo Mode)
        self._minimal_header = QWidget(central)
        header_row = QHBoxLayout(self._minimal_header)
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)
        header_row.addWidget(self._station_title_label)
        header_row.addWidget(self.mechanism_badge_label)
        header_row.addStretch(1)
        header_row.addWidget(self.facilitator_drawer_button)

        # Collapsible Facilitator Drawer (hidden by default in Demo Mode)
        self._facilitator_drawer = QFrame(central)
        self._facilitator_drawer.setFrameShape(QFrame.Shape.StyledPanel)
        self._facilitator_drawer.setObjectName("facilitatorDrawer")
        self._facilitator_drawer.setStyleSheet(
            "QFrame#facilitatorDrawer { "
            "background-color: #1E293B; "
            "border: 1px solid #334155; "
            "border-radius: 8px; "
            "}"
        )
        drawer_layout = QVBoxLayout(self._facilitator_drawer)
        drawer_layout.setContentsMargins(10, 8, 10, 8)
        drawer_layout.setSpacing(8)

        drawer_row_1 = QHBoxLayout()
        drawer_row_1.setSpacing(8)
        drawer_row_1.addWidget(self.demo_mode_button)
        drawer_row_1.addWidget(self.collector_mode_button)
        drawer_row_1.addWidget(self.experiment_mode_button)
        drawer_row_1.addWidget(self._handedness_label)
        drawer_row_1.addWidget(self.right_hand_button)
        drawer_row_1.addWidget(self.left_hand_button)
        drawer_row_1.addStretch(1)
        drawer_row_1.addWidget(self._tracking_state_label)
        drawer_row_1.addWidget(self._fps_label)
        drawer_row_1.addWidget(self._pose_label)
        drawer_row_1.addWidget(self.audio_toggle_button)
        drawer_row_1.addWidget(self.retry_button)

        drawer_row_2 = QHBoxLayout()
        drawer_row_2.setSpacing(8)
        self._mechanism_selector_widget = QWidget(self._facilitator_drawer)
        mech_row = QHBoxLayout(self._mechanism_selector_widget)
        mech_row.setContentsMargins(0, 0, 0, 0)
        mech_row.setSpacing(8)
        mech_label = QLabel("Cơ chế:", parent=self._mechanism_selector_widget)
        mech_row.addWidget(mech_label)
        mech_row.addWidget(self.m1_button)
        mech_row.addWidget(self.m2_button)
        mech_row.addWidget(self.m3_button)
        self._mechanism_selector_widget.setVisible(False)
        drawer_row_2.addWidget(self._mechanism_selector_widget)
        drawer_row_2.addWidget(self.settings_toggle_button)
        model_label = QLabel("Nhận diện:", parent=self._facilitator_drawer)
        drawer_row_2.addWidget(model_label)
        drawer_row_2.addWidget(self.mobilenet_model_button)
        drawer_row_2.addWidget(self.dollar_p_model_button)
        drawer_row_2.addWidget(self.clear_history_button)
        drawer_row_2.addStretch(1)

        drawer_layout.addLayout(drawer_row_1)
        drawer_layout.addLayout(drawer_row_2)
        drawer_layout.addWidget(self.instruction_body_label)
        drawer_layout.addWidget(self.threshold_panel)

        sidebar = QWidget(self)
        sidebar.setMinimumWidth(312)
        sidebar.setMaximumWidth(320)
        self._sidebar = sidebar
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(8)

        self._demo_panel = QWidget(sidebar)
        demo_layout = QVBoxLayout(self._demo_panel)
        demo_layout.setContentsMargins(0, 0, 0, 0)
        demo_layout.setSpacing(8)
        demo_layout.addWidget(self.lab_lookup_panel)
        demo_layout.addWidget(self.low_confidence_banner)
        demo_layout.addWidget(self.xai_panel)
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
        self._demo_scroll = QScrollArea(sidebar)
        self._demo_scroll.setWidgetResizable(True)
        self._demo_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._demo_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._demo_scroll.setWidget(self._demo_panel)
        self._collector_scroll = QScrollArea(sidebar)
        self._collector_scroll.setWidgetResizable(True)
        self._collector_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._collector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._collector_scroll.setWidget(self._collector_panel)
        self._experiment_scroll = QScrollArea(sidebar)
        self._experiment_scroll.setWidgetResizable(True)
        self._experiment_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._experiment_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._experiment_scroll.setWidget(self._experiment_panel)
        self._mode_stack.addWidget(self._demo_scroll)
        self._mode_stack.addWidget(self._collector_scroll)
        self._mode_stack.addWidget(self._experiment_scroll)

        sidebar_layout.addWidget(self._mode_stack, stretch=1)
        self._sidebar_layout = sidebar_layout

        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._camera_view, stretch=1)
        body.addWidget(sidebar)
        self._body_layout = body

        root_layout.addWidget(self._minimal_header)
        root_layout.addWidget(self._facilitator_drawer)
        root_layout.addLayout(body, stretch=1)
        self.setCentralWidget(central)

    @property
    def is_experiment_expanded(self) -> bool:
        return self._experiment_expanded

    @property
    def hand_distance(self) -> HandDistanceStatus:
        return self._hand_distance

    @property
    def fatigue_status(self) -> FatigueStatus:
        return self._fatigue_monitor.status

    @property
    def confusion_tracker(self) -> PersonalConfusionTracker:
        return self._confusion_tracker

    @property
    def can_restore_cleared_text(self) -> bool:
        return bool(
            self._app_mode is AppMode.DEMO
            and self._undo_clear_buffer
            and self.output_text == self._undo_clear_expected_current
        )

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
    def recognizer(self) -> Recognizer | None:
        """Active character Recognizer (lazily instantiated from AppConfig on first access)."""
        return self._ensure_recognizer()

    @property
    def last_predictions(self) -> tuple[Prediction, ...]:
        """Most recent Top-K recognition predictions emitted in Demo Mode."""
        return self._last_predictions

    @property
    def top3_dwell_controller(self) -> Top3DwellController:
        return self._top3_dwell

    @property
    def lab_catalog(self) -> LabCatalog:
        return self._lab_catalog

    @property
    def lab_dwell_controller(self) -> LabLookupDwellController:
        return self._lab_dwell

    @property
    def active_dossier_record(self) -> LabSampleRecord | None:
        """Currently open Kiosk Chemical Dossier record, or None when closed."""
        return self._active_dossier_record

    @property
    def active_dossier_tab(self) -> LabDossierTab:
        """Currently selected Progressive Disclosure tab inside the Kiosk Dossier."""
        return self._active_dossier_tab

    @property
    def session_lookup_history(self) -> tuple[LabSampleRecord, ...]:
        """Up to 5 most recent unique chemical lookups in the current session."""
        return tuple(self._session_lookup_history)

    @property
    def active_incompatibilities(self) -> tuple[IncompatibilityAlert, ...]:
        """Cross-chemical incompatibility alerts detected against session history."""
        return self._active_incompatibilities

    @property
    def is_facilitator_drawer_open(self) -> bool:
        """Whether the collapsible Facilitator Drawer is currently expanded."""
        return self._facilitator_drawer_open

    @property
    def selected_prediction_index(self) -> int | None:
        return self._selected_prediction_index

    @property
    def is_low_confidence(self) -> bool:
        return self._is_low_confidence

    @property
    def can_replace_last_char(self) -> bool:
        return self._can_replace_last_char

    def set_facilitator_drawer_visible(self, visible: bool) -> None:
        """Show or hide the Facilitator Drawer containing mode/mechanism/threshold controls."""
        expanded = bool(visible)
        self._facilitator_drawer_open = expanded
        self._facilitator_drawer.setVisible(expanded)
        blocker = QSignalBlocker(self.facilitator_drawer_button)
        self.facilitator_drawer_button.setChecked(expanded)
        del blocker
        self.facilitator_drawer_button.setText("⚙ Thu gọn" if expanded else "⚙ Điều phối")

    def toggle_facilitator_drawer(self) -> None:
        """Toggle the collapsible Facilitator Drawer."""
        self.set_facilitator_drawer_visible(not self._facilitator_drawer_open)

    def _refresh_header_guide(self) -> None:
        guide = get_mechanism_guide(self._active_mechanism_id, config=self._config)
        self.instruction_body_label.setText(guide.formatted_summary())
        self.compact_hint_label.setText(guide.compact_hint())
        if self._app_mode is AppMode.DEMO:
            self.mechanism_badge_label.setText(f"Tay {self._handedness.display_label}")
        else:
            self.mechanism_badge_label.setText(
                f"{self._active_mechanism_id.short_label} · Tay {self._handedness.display_label}"
            )
        compact_icons = {
            DemoMechanismId.M2: "🤏 Chụm viết  ·  ✋ Mở nhấc  ·  ⏱ Ngưng / hạ tay chốt",
            DemoMechanismId.M1: "● Giữ viết  ·  ○ Giữ nhấc  ·  ⏱ Tự chốt",
            DemoMechanismId.M3: "␣ Giữ viết  ·  ␣ Nhả  ·  ↵ Chốt",
        }[self._active_mechanism_id]
        self._camera_view.set_onboarding_guide(
            f"{guide.title} · Tay {self._handedness.display_label}",
            (
                f"Hạ bút: {guide.pen_down}",
                f"Nhấc bút: {guide.pen_up}",
                f"Chốt ký tự: {guide.commit}",
            ),
            compact_text=compact_icons,
        )
        self._camera_view.set_show_hand_pose_badge(self._active_mechanism_id is DemoMechanismId.M2)
        self._camera_view.set_prefer_left_cursor(self._handedness is Handedness.LEFT)

    def _sync_code_hud(self) -> None:
        self._camera_view.set_code_hud(None)

    def _show_commit_confirmation(
        self,
        label: str,
        confidence: float,
        *,
        low_confidence: bool,
    ) -> None:
        hud = CommitConfirmationHud(
            label=label,
            confidence=confidence,
            low_confidence=low_confidence,
            hint="Chọn Top-3 ở đáy khung ↓" if low_confidence else "",
        )
        self._camera_view.set_commit_confirmation(hud)
        self._commit_hud_timer.start(1800 if low_confidence else 1100)

    def _clear_commit_confirmation(self) -> None:
        if self._commit_hud_timer.isActive():
            self._commit_hud_timer.stop()
        if self._camera_view.commit_confirmation is not None:
            self._camera_view.set_commit_confirmation(None)

    def _arm_text_undo(self, previous_text: str) -> None:
        if (
            self._app_mode is not AppMode.DEMO
            or not previous_text
            or previous_text == self.output_text
        ):
            return
        self._undo_clear_buffer = previous_text
        self._undo_clear_expected_current = self.output_text
        self._undo_clear_timer.start(UNDO_CLEAR_WINDOW_MS)
        self._dwell_buttons.set_button_label(DwellButtonId.UNDO, "↶ Khôi phục")
        self._camera_view.set_dwell_button_state(self._dwell_buttons.current_idle_state())

    def _expire_undo_clear_buffer(self) -> None:
        if not self._undo_clear_buffer and not self._undo_clear_timer.isActive():
            return
        self._undo_clear_timer.stop()
        self._undo_clear_buffer = ""
        self._undo_clear_expected_current = ""
        self._dwell_buttons.set_button_label(DwellButtonId.UNDO, "↶ Lùi nét")
        if self._app_mode is AppMode.DEMO:
            self._camera_view.set_dwell_button_state(self._dwell_buttons.current_idle_state())

    def restore_cleared_text(self) -> bool:
        """Restore the recently wiped/deleted output code before the soft-undo window expires."""
        if not self.can_restore_cleared_text:
            return False
        restored = self._undo_clear_buffer
        self._expire_undo_clear_buffer()
        self._text_buffer.clear()
        self._text_buffer.append(restored)
        self._sync_output_text()
        self._show_feedback(f"Đã khôi phục mã: {restored}")
        return True

    def _sync_lab_lookup(
        self,
        text: str,
        *,
        emit_found: bool = True,
        preserve_dwell_guard: bool = False,
        force_open_code: str | None = None,
    ) -> None:
        matched = self.lab_lookup_panel.set_query(text, force_open_code=force_open_code)
        self._sync_code_hud()
        if self._app_mode is not AppMode.DEMO:
            self._lab_dwell.clear()
            self._camera_view.set_lab_dwell_state(None)
            self._camera_view.set_chemical_dossier(None)
            return

        should_open = matched is not None and self.lab_lookup_panel.should_open_dossier
        if should_open and matched is not None:
            if emit_found:
                self._session_lookup_history = [
                    matched,
                    *[item for item in self._session_lookup_history if item.code != matched.code],
                ][:MAX_SESSION_HISTORY]
            alerts = check_incompatibility(matched, self._session_lookup_history)
            if (
                self._active_dossier_record is None
                or self._active_dossier_record.code != matched.code
            ):
                self._active_dossier_tab = LabDossierTab.OVERVIEW
            self._active_dossier_record = matched
            self._active_incompatibilities = alerts
            self.lab_lookup_panel.set_session_history(self._session_lookup_history, alerts)
            self._camera_view.set_chemical_dossier(
                ChemicalDossierOverlay(
                    record=matched,
                    active_tab=self._active_dossier_tab,
                    incompatibilities=alerts,
                )
            )
            lab_idle = self._lab_dwell.set_dossier_tabs(active_tab=self._active_dossier_tab)
            self._camera_view.set_lab_dwell_state(lab_idle)
            if self.xai_panel.is_expanded:
                self.xai_panel.set_expanded(False)
                self._xai_auto_collapsed_for_dossier = True
            if emit_found:
                self.lab_sample_found.emit(matched)
                self._earcon_player.notify_lab_lookup(
                    matched.hazard_level,
                    has_incompatibility=bool(alerts),
                )
            return

        self._active_dossier_record = None
        self._active_incompatibilities = ()
        self._camera_view.set_chemical_dossier(None)
        self.lab_lookup_panel.set_session_history(self._session_lookup_history, ())
        if (
            self._xai_auto_collapsed_for_dossier
            and bool(text.strip())
            and not self.xai_panel.is_expanded
        ):
            self.xai_panel.set_expanded(True)
            self._xai_auto_collapsed_for_dossier = False

        if self.lab_lookup_panel.suggestions:
            lab_idle = self._lab_dwell.set_suggestions(
                self.lab_lookup_panel.suggestions,
                include_copy=bool(text.strip()),
                exact_match_code=(matched.code if matched is not None else None),
            )
            self._camera_view.set_lab_dwell_state(lab_idle)
        elif bool(text.strip()):
            lab_idle = self._lab_dwell.set_action_buttons(
                show_copy=True,
                show_new_lookup=True,
            )
            self._camera_view.set_lab_dwell_state(lab_idle)
        else:
            self._lab_dwell.clear(preserve_post_trigger_guard=preserve_dwell_guard)
            self._camera_view.set_lab_dwell_state(None)

    def select_lab_dossier_tab(self, tab: LabDossierTab | str) -> bool:
        """Switch the active Progressive Disclosure tab inside the open Kiosk Dossier."""
        if self._app_mode is not AppMode.DEMO or self._active_dossier_record is None:
            return False
        resolved = tab if isinstance(tab, LabDossierTab) else LabDossierTab(tab)
        self._active_dossier_tab = resolved
        lab_idle = self._lab_dwell.set_active_tab(resolved)
        self._camera_view.set_lab_dwell_state(lab_idle)
        self._camera_view.set_chemical_dossier(
            ChemicalDossierOverlay(
                record=self._active_dossier_record,
                active_tab=resolved,
                incompatibilities=self._active_incompatibilities,
            )
        )
        return True

    def cycle_lab_dossier_tab(self) -> bool:
        """Cycle through Overview -> Safety -> First Aid tabs on the open Kiosk Dossier."""
        if self._app_mode is not AppMode.DEMO or self._active_dossier_record is None:
            return False
        order = (LabDossierTab.OVERVIEW, LabDossierTab.SAFETY, LabDossierTab.FIRST_AID)
        next_idx = (order.index(self._active_dossier_tab) + 1) % len(order)
        return self.select_lab_dossier_tab(order[next_idx])

    def clear_lab_history(self) -> None:
        """Clear recent chemical lookup history and refresh active incompatibility state."""
        self._session_lookup_history = []
        self._active_incompatibilities = ()
        self.lab_lookup_panel.set_session_history((), ())
        if self._app_mode is AppMode.DEMO and self._active_dossier_record is not None:
            self._camera_view.set_chemical_dossier(
                ChemicalDossierOverlay(
                    record=self._active_dossier_record,
                    active_tab=self._active_dossier_tab,
                    incompatibilities=(),
                )
            )
        self._show_feedback("Đã xóa nhật ký tra cứu phiên")

    def _handle_escape_shortcut(self) -> None:
        snap = self._interaction_snapshot
        if snap is not None and (snap.active_stroke or snap.completed_strokes):
            self.clear_canvas()
            return
        if self._app_mode is AppMode.DEMO and self._active_dossier_record is not None:
            self.start_new_lab_lookup()
            return
        self.clear_canvas()

    def _clear_canvas_strokes(self) -> None:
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

    def select_lab_suggestion(self, code: str) -> LabSampleRecord | None:
        """Auto-fill a selected lab catalog code from Autocomplete and open its dossier."""
        if self._app_mode is not AppMode.DEMO:
            return None
        record = self._lab_catalog.lookup_exact(code)
        if record is None:
            return None
        self._expire_undo_clear_buffer()
        self._invalidate_last_replacement()
        self._clear_canvas_strokes()
        self._text_buffer.clear()
        self._text_buffer.append(record.code)
        self._sync_lab_lookup(record.code, emit_found=True, force_open_code=record.code)
        self.text_changed.emit(record.code)
        self._show_feedback(f"Đã chọn mã mẫu: {record.code}")
        return record

    def start_new_lab_lookup(self, *, preserve_dwell_guard: bool = False) -> None:
        """Clear the active lab lookup code and canvas strokes so a new code can be entered."""
        if self._app_mode is not AppMode.DEMO:
            return
        self._expire_undo_clear_buffer()
        self._invalidate_last_replacement()
        if not self._text_buffer.is_empty:
            self._text_buffer.clear()
            self._sync_lab_lookup("", emit_found=False, preserve_dwell_guard=preserve_dwell_guard)
            self.text_changed.emit("")
        else:
            self._sync_lab_lookup("", emit_found=False, preserve_dwell_guard=preserve_dwell_guard)
        self._clear_canvas_strokes()
        self.xai_panel.clear()
        if self._xai_auto_collapsed_for_dossier and not self.xai_panel.is_expanded:
            self.xai_panel.set_expanded(True)
            self._xai_auto_collapsed_for_dossier = False
        self._show_feedback("Sẵn sàng tra mã mới")

    def set_recognizer(self, recognizer: Recognizer | None) -> None:
        """Attach or replace the character Recognizer seam."""
        self._recognizer = recognizer
        self._custom_recognizer_injected = recognizer is not None

    def _ensure_recognizer(self) -> Recognizer | None:
        if self._recognizer is not None:
            return self._recognizer
        try:
            self._recognizer = self._recognizer_factory(self._config)
        except (FileNotFoundError, ValueError) as exc:
            self._show_feedback(f"Chưa nạp được bộ nhận diện: {exc}")
            return None
        return self._recognizer

    def _refresh_low_confidence_banner(self) -> None:
        threshold_pct = self._config.recognition.confidence_threshold * 100.0
        self._is_low_confidence = (
            bool(self._last_predictions) and self._last_predictions[0].confidence < threshold_pct
        )
        if self._can_replace_last_char and self._is_low_confidence:
            top1 = self._last_predictions[0]
            self.low_confidence_banner.setText(
                f"Độ tin cậy thấp ({top1.label}: {top1.confidence:.0f}%) — giữ chọn lại ở đáy khung"
            )
            self.low_confidence_banner.setVisible(True)
        else:
            self.low_confidence_banner.setVisible(False)

    def _invalidate_last_replacement(self) -> None:
        self._can_replace_last_char = False
        self._selected_prediction_index = None
        self._clear_commit_confirmation()
        self._refresh_low_confidence_banner()
        self._top3_dwell.clear()
        self._camera_view.set_top3_dwell_state(None)

    def select_prediction_rank(self, rank_index: int) -> bool:
        """Replace the most recently appended character with candidate ``rank_index`` (0..2)."""
        if not self._can_replace_last_char or not (0 <= rank_index < len(self._last_predictions)):
            return False
        self._apply_prediction_replacement(rank_index)
        return True

    def _apply_prediction_replacement(self, rank_index: int) -> None:
        if not self._can_replace_last_char or not (0 <= rank_index < len(self._last_predictions)):
            return
        chosen = self._last_predictions[rank_index]
        predicted_top1 = self._last_predictions[0].label
        if self._text_buffer.replace_last(chosen.label):
            self._selected_prediction_index = rank_index
            self._expire_undo_clear_buffer()
            self._sync_output_text()
            if self._top3_dwell.is_active:
                self._top3_dwell.set_selected_index(rank_index)
            if chosen.label != predicted_top1:
                self._confusion_tracker.record_correction(predicted_top1, chosen.label)
            adaptive_note = self._confusion_tracker.adaptive_hint_for(
                chosen.label,
                [pred.label for pred in self._last_predictions if pred.label != chosen.label],
            )
            if not adaptive_note and chosen.label != predicted_top1:
                adaptive_note = self._confusion_tracker.adaptive_hint_for(
                    predicted_top1,
                    [chosen.label],
                )
            try:
                self.xai_panel.set_reference_label(
                    chosen.label,
                    confidence=chosen.confidence,
                    was_corrected=(chosen.label != predicted_top1),
                    adaptive_note=adaptive_note,
                )
            except KeyError:
                self.xai_panel.clear()
            self._show_feedback(f"Đã chọn Top-{rank_index + 1}: {chosen.label}")
            self._show_commit_confirmation(
                chosen.label,
                chosen.confidence,
                low_confidence=False,
            )

    def _live_roi_aspect_ratio(self) -> float:
        roi = self._config.roi
        roi_w = max(1e-6, roi.x_max - roi.x_min)
        roi_h = max(1e-6, roi.y_max - roi.y_min)
        return self._frame_aspect_ratio * (roi_w / roi_h)

    def _recognize_committed_sample(self, sample: CharacterSample) -> list[Prediction]:
        recognizer = self._ensure_recognizer()
        if recognizer is None:
            return []
        cleaned_sample = preprocess_sample_for_recognition(
            sample,
            roi_aspect_ratio=self._live_roi_aspect_ratio(),
        )
        predictions = recognizer.predict_top_k(cleaned_sample, k=self._config.recognition.top_k)
        if not predictions:
            return []

        self._last_predictions = tuple(predictions)
        self._selected_prediction_index = 0
        self._can_replace_last_char = True
        self._expire_undo_clear_buffer()
        self._text_buffer.append(predictions[0].label)
        self._sync_output_text()
        self._refresh_low_confidence_banner()
        self._show_commit_confirmation(
            predictions[0].label,
            predictions[0].confidence,
            low_confidence=self._is_low_confidence,
        )

        adaptive_note = self._confusion_tracker.adaptive_hint_for(
            predictions[0].label,
            [pred.label for pred in predictions[1:]],
        )
        try:
            self.xai_panel.set_comparison(
                cleaned_sample,
                predictions[0].label,
                confidence=predictions[0].confidence,
                adaptive_note=adaptive_note,
            )
        except KeyError:
            self.xai_panel.clear()
        if self._is_low_confidence:
            self.xai_panel.set_expanded(True)
        top3_idle = self._top3_dwell.set_candidates(
            [(pred.label, pred.confidence) for pred in predictions],
            selected_index=0,
            low_confidence=self._is_low_confidence,
        )
        self._camera_view.set_top3_dwell_state(top3_idle)
        self.predictions_ready.emit(list(predictions))
        return list(predictions)

    def experiment_session(self) -> RunnerSession | None:
        return self._experiment_session

    def configure_experiment(
        self,
        official_csv_path: Path | str,
        *,
        warmup_csv_path: Path | str | None = None,
        block_questionnaires_path: Path | str | None = None,
        session_summary_path: Path | str | None = None,
        enable_questionnaires: bool = True,
        recognizer: Recognizer | None = None,
        mobilenet_checkpoint: Path | str | None = None,
        mechanisms: Sequence[str] | None = DEFAULT_RUNNER_MECHANISMS,
        clock: Clock | None = None,
    ) -> RunnerSession:
        """Create a runner session with caller-selected output paths and optional recognizer."""
        official_path = Path(official_csv_path)
        if (
            warmup_csv_path is not None
            and Path(warmup_csv_path).resolve() == official_path.resolve()
        ):
            raise ValueError("Official and warm-up telemetry must use separate CSV files")
        resolved_block_q: Path | str | None = block_questionnaires_path
        resolved_session_s: Path | str | None = session_summary_path
        if not enable_questionnaires:
            if resolved_block_q is not None or resolved_session_s is not None:
                raise ValueError(
                    "Cannot pass questionnaire CSV paths when enable_questionnaires=False"
                )
        elif resolved_block_q is None and resolved_session_s is None:
            resolved_block_q = official_path.parent / "block_questionnaires.csv"
            resolved_session_s = official_path.parent / "session_summary.csv"
        elif (resolved_block_q is None) != (resolved_session_s is None):
            raise ValueError(
                "Both block_questionnaires_path and session_summary_path must be provided together"
            )
        if resolved_block_q is not None and resolved_session_s is not None:
            candidate_paths = [
                official_path.resolve(),
                Path(resolved_block_q).resolve(),
                Path(resolved_session_s).resolve(),
            ]
            if warmup_csv_path is not None:
                candidate_paths.append(Path(warmup_csv_path).resolve())
            if len(set(candidate_paths)) != len(candidate_paths):
                raise ValueError("Telemetry and questionnaire CSV outputs must use distinct files")

        if (
            self._experiment_session is not None
            and self._experiment_session.official_csv_path.resolve() == official_path.resolve()
        ):
            self._experiment_session.close()
        official_writer = TelemetryCsvWriter(official_path)
        warmup_writer: TelemetryCsvWriter | None = None
        resolved_checkpoint = mobilenet_checkpoint
        if (
            recognizer is None
            and resolved_checkpoint is None
            and self._config.recognition.active_model == "mobilenet_v3"
            and DEFAULT_MOBILENET_CHECKPOINT.is_file()
        ):
            resolved_checkpoint = DEFAULT_MOBILENET_CHECKPOINT
        try:
            if warmup_csv_path is not None:
                warmup_writer = TelemetryCsvWriter(warmup_csv_path)
            if clock is None:
                session = RunnerSession(
                    self._config,
                    recognizer=recognizer,
                    mobilenet_checkpoint=resolved_checkpoint,
                    official_writer=official_writer,
                    warmup_writer=warmup_writer,
                    block_questionnaires_path=resolved_block_q,
                    session_summary_path=resolved_session_s,
                    mechanisms=mechanisms,
                )
            else:
                session = RunnerSession(
                    self._config,
                    recognizer=recognizer,
                    mobilenet_checkpoint=resolved_checkpoint,
                    official_writer=official_writer,
                    warmup_writer=warmup_writer,
                    block_questionnaires_path=resolved_block_q,
                    session_summary_path=resolved_session_s,
                    mechanisms=mechanisms,
                    clock=clock,
                )
        except Exception:
            official_writer.close()
            if warmup_writer is not None:
                warmup_writer.close()
            raise
        self.set_experiment_session(session)
        return session

    def create_experiment_session_from_ui(
        self,
        output_dir: Path | str | None = None,
    ) -> RunnerSession | None:
        """Create and attach a fresh Experiment Runner session from GUI participant/folder."""
        participant_id = normalize_participant_id_input(
            self.experiment_runner_widget.participant_input.text()
        )
        try:
            generate_participant_schedule(
                participant_id,
                self._config,
                mechanisms=DEFAULT_RUNNER_MECHANISMS,
            )
        except (ValueError, RuntimeError) as exc:
            self.experiment_runner_widget.set_status_message(
                f"Không tạo được phiên: {exc}",
                kind="error",
            )
            return None

        if output_dir is not None and str(output_dir).strip():
            base_dir = Path(output_dir)
        else:
            raw_dir = self.experiment_runner_widget.output_dir_input.text().strip()
            base_dir = Path(raw_dir) if raw_dir else DEFAULT_EXPERIMENT_OUTPUT_DIR

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_stem = f"{participant_id}_{stamp}"
        session_dir = base_dir / folder_stem
        suffix = 1
        while session_dir.exists():
            session_dir = base_dir / f"{folder_stem}_{suffix}"
            suffix += 1

        try:
            session = self.configure_experiment(
                session_dir / "telemetry.csv",
                warmup_csv_path=session_dir / "warmup_telemetry.csv",
                recognizer=self._recognizer if self._custom_recognizer_injected else None,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            self.experiment_runner_widget.set_status_message(
                f"Không tạo được phiên: {exc}",
                kind="error",
            )
            return None

        self.experiment_runner_widget.participant_input.setText(participant_id)
        self.experiment_runner_widget.set_status_message(
            f"Đã tạo phiên {participant_id} ({session_dir.name}) — bấm 'Bắt đầu phiên' để bắt đầu.",
            kind="ok",
        )
        return session

    def set_experiment_session(self, session: RunnerSession | None) -> None:
        """Attach a session; the runner never chooses or regenerates schedule data itself."""
        if self._experiment_session is not None and self._experiment_session is not session:
            self._experiment_session.close()
        self._experiment_session = session
        self._configured_runner_block_index = None
        self.experiment_runner_widget.set_session(session)
        self._sync_experiment_layout()
        self._update_mechanism_controls()
        self._sync_runner_timer()

    def _runner_block_active(self) -> bool:
        return self._experiment_session is not None and self._experiment_session.state not in (
            RunnerState.SETUP,
            RunnerState.FINISHED,
        )

    def _runner_trial_active(self) -> bool:
        return self._experiment_session is not None and self._experiment_session.state in (
            RunnerState.WARM_UP,
            RunnerState.FORMAL_CODES,
        )

    def _m3_accepts_keys(self) -> bool:
        if not isinstance(self._interaction_mechanism, M3SpacebarMechanism):
            return False
        if self._app_mode is AppMode.EXPERIMENT_RUNNER:
            return (
                self._experiment_session is not None
                and self._experiment_session.state
                in (RunnerState.WARM_UP, RunnerState.FORMAL_CODES)
                and not self._experiment_session.awaiting_rewrite
            )
        return True

    def _update_mechanism_controls(self) -> None:
        enabled = not self._runner_block_active()
        for button in self._mechanism_buttons.values():
            button.setEnabled(enabled)

    def _sync_experiment_layout(self, _expanded: bool | None = None) -> None:
        should_expand = (
            self._app_mode is AppMode.EXPERIMENT_RUNNER
            and self.experiment_runner_widget.is_expanded_phase
        )
        self._experiment_expanded = should_expand
        if should_expand:
            self._camera_view.setVisible(False)
            self._sidebar.setMinimumWidth(0)
            self._sidebar.setMaximumWidth(16777215)
            self._body_layout.setStretch(0, 0)
            self._body_layout.setStretch(1, 1)
        else:
            self._camera_view.setVisible(True)
            self._body_layout.setStretch(0, 1)
            self._body_layout.setStretch(1, 0)
            if self._app_mode is AppMode.DEMO:
                self._sidebar.setMinimumWidth(312)
                self._sidebar.setMaximumWidth(320)
            else:
                self._sidebar.setMinimumWidth(330)
                self._sidebar.setMaximumWidth(370)

    def _on_runner_state_changed(self, state: RunnerViewState) -> None:
        self.experiment_runner_widget.set_view_state(state)
        self._sync_experiment_layout()
        if self._app_mode is AppMode.EXPERIMENT_RUNNER:
            if state.state in (RunnerState.WARM_UP, RunnerState.FORMAL_CODES):
                self.set_facilitator_drawer_visible(False)
            self._camera_view.set_experiment_hud(
                self.experiment_runner_widget.build_participant_hud(state)
            )
        else:
            self._camera_view.set_experiment_hud(None)
        session = self._experiment_session
        if session is None:
            return
        if state.state is RunnerState.SETUP:
            self._configured_runner_block_index = None
        elif (
            state.state is RunnerState.PRE_BLOCK
            and session.schedule is not None
            and state.block_index != self._configured_runner_block_index
        ):
            self._configured_runner_block_index = state.block_index
            block = session.schedule.blocks[state.block_index - 1]
            mechanism_id = DemoMechanismId(block.mechanism)
            if self._interaction_mechanism is not None:
                self._interaction_mechanism.reset()
            self._dwell_buttons.reset()
            self._reset_hand_pose()
            self.set_interaction_mechanism(self._create_mechanism(mechanism_id))
            self.mechanism_changed.emit(mechanism_id)
        self._update_mechanism_controls()
        self._sync_runner_timer()

    def _sync_runner_timer(self) -> None:
        session = self._experiment_session
        needs_timer = (
            self._app_mode is AppMode.EXPERIMENT_RUNNER
            and session is not None
            and (
                session.state is RunnerState.REST_NEXT_BLOCK
                or (session.state is RunnerState.POST_BLOCK and session.view.rest_remaining_s > 0.0)
            )
        )
        if needs_timer:
            if not self._runner_timer.isActive():
                self._runner_timer.start()
        elif self._runner_timer.isActive():
            self._runner_timer.stop()

    def _tick_runner(self) -> None:
        session = self._experiment_session
        if session is None or self._app_mode is not AppMode.EXPERIMENT_RUNNER:
            return
        previous_view = session.view
        previous = previous_view.state
        state = session.tick()
        if state != previous_view:
            self.experiment_runner_widget.set_view_state(state)
        if state.state is not previous:
            self._on_runner_state_changed(state)
        else:
            self._sync_runner_timer()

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
        self._camera_view.set_experiment_hud(
            self.experiment_runner_widget.build_participant_hud(state)
        )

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
                roi_aspect_ratio=self._live_roi_aspect_ratio(),
            )
            if (
                not state.awaiting_rewrite
                and self._interaction_mechanism is not None
                and (snapshot.completed_strokes or snapshot.active_stroke)
            ):
                self._interaction_mechanism.clear()
                self._publish_interaction_snapshot(None)
            self.experiment_runner_widget.set_view_state(state)
            self._camera_view.set_experiment_hud(
                self.experiment_runner_widget.build_participant_hud(state)
            )
            self._update_mechanism_controls()
            self._sync_runner_timer()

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
        self._invalidate_last_replacement()
        self.lab_lookup_panel.set_dwell_progress(None, 0.0)
        if mode is AppMode.DEMO:
            self._sync_lab_lookup(self.output_text, emit_found=False)
            self._camera_view.set_dwell_button_state(
                DwellButtonState(regions=self._dwell_buttons.regions)
            )
        else:
            self._fatigue_monitor.reset()
            self._camera_view.set_fatigue_banner("")
            self._lab_dwell.clear()
            self._camera_view.set_lab_dwell_state(None)
            self._active_dossier_record = None
            self._active_incompatibilities = ()
            self._camera_view.set_chemical_dossier(None)
            self._camera_view.set_dwell_button_state(None)
        self._mode_stack.setCurrentWidget(
            {
                AppMode.DEMO: self._demo_scroll,
                AppMode.DATA_COLLECTOR: self._collector_scroll,
                AppMode.EXPERIMENT_RUNNER: self._experiment_scroll,
            }[mode]
        )
        if mode is AppMode.DEMO:
            self._mechanism_selector_widget.setVisible(False)
            self.set_facilitator_drawer_visible(False)
            self._station_title_label.setText("Trạm tra cứu Lab")
            if (
                self._configured_runner_block_index is not None
                and not self._runner_block_active()
                and self._active_mechanism_id is not DemoMechanismId.M2
            ):
                self.select_mechanism(DemoMechanismId.M2)
        else:
            self._mechanism_selector_widget.setVisible(mode is AppMode.DATA_COLLECTOR)
            self.set_facilitator_drawer_visible(True)
            self._station_title_label.setText(
                "Thu thập mẫu" if mode is AppMode.DATA_COLLECTOR else "Thực nghiệm HCI"
            )
            if (
                mode is AppMode.EXPERIMENT_RUNNER
                and not self._runner_block_active()
                and self._active_mechanism_id is not DemoMechanismId.M2
            ):
                self._reset_hand_pose()
                self.set_interaction_mechanism(self._create_mechanism(DemoMechanismId.M2))
                self.mechanism_changed.emit(DemoMechanismId.M2)
        self._refresh_header_guide()
        self._sync_experiment_layout()
        non_runner = mode is not AppMode.EXPERIMENT_RUNNER
        self._undo_shortcut.setEnabled(non_runner)
        self._clear_shortcut.setEnabled(non_runner)
        self._backspace_shortcut.setEnabled(non_runner)
        self.setWindowTitle(
            {
                AppMode.DEMO: "AirWriting — Trạm tra cứu không chạm",
                AppMode.DATA_COLLECTOR: "AirWriting — Thu thập mẫu chữ JSON",
                AppMode.EXPERIMENT_RUNNER: "AirWriting — Thực nghiệm HCI",
            }[mode]
        )
        if mode is AppMode.EXPERIMENT_RUNNER:
            hud = (
                self.experiment_runner_widget.build_participant_hud(self._experiment_session.view)
                if self._experiment_session is not None
                else None
            )
            self._camera_view.set_experiment_hud(hud)
        else:
            self._camera_view.set_experiment_hud(None)
        self._sync_runner_timer()
        self._clear_commit_confirmation()
        self._clear_feedback()
        if mode is not AppMode.DEMO:
            self._expire_undo_clear_buffer()
        self._sync_code_hud()
        self._update_mechanism_controls()
        self.app_mode_changed.emit(mode)

    def _create_mechanism(self, mechanism_id: DemoMechanismId) -> InteractionMechanism:
        if mechanism_id is DemoMechanismId.M1:
            return M1DwellMechanism(self._config, aspect_ratio=self._live_roi_aspect_ratio())
        if mechanism_id is DemoMechanismId.M2:
            return M2GestureMechanism(self._config, aspect_ratio=self._frame_aspect_ratio)
        return M3SpacebarMechanism(self._config)

    def select_recognition_model(self, model_id: Literal["dollar_p", "mobilenet_v3"]) -> None:
        """Hot-swap the active recognition model inside the Facilitator Drawer."""
        if model_id not in self._model_buttons:
            raise ValueError(f"Unsupported recognition model id: {model_id!r}")
        if model_id == self._config.recognition.active_model:
            return
        updated_recognition = replace(self._config.recognition, active_model=model_id)
        updated_config = replace(self._config, recognition=updated_recognition)
        self.apply_config(updated_config)
        model_label = "MobileNetV3" if model_id == "mobilenet_v3" else "$P"
        self._show_feedback(f"Đã chuyển mô hình nhận diện: {model_label}")

    def select_mechanism(self, mechanism_id: DemoMechanismId) -> InteractionMechanism:
        """Hot-swap between M1, M2, and M3 cleanly, resetting strokes & updating the guide."""
        if self._runner_block_active():
            if self._interaction_mechanism is not None:
                return self._interaction_mechanism
            return self._create_mechanism(mechanism_id)
        if self._interaction_mechanism is not None:
            self._interaction_mechanism.reset()
        self._dwell_buttons.reset()
        self._invalidate_last_replacement()
        self._sync_lab_lookup(self.output_text, emit_found=False)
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
        previous_model = self._config.recognition.active_model
        self._config = config
        self._pose_debouncer.set_debounce_s(config.m2_gesture.debounce_s)
        if self._tracker is not None:
            self._tracker.set_one_euro_config(config.one_euro)
        if isinstance(
            self._interaction_mechanism,
            (M1DwellMechanism, M2GestureMechanism, M3SpacebarMechanism),
        ):
            self._interaction_mechanism.update_config(config)
        self._refresh_low_confidence_banner()
        if self._top3_dwell.is_active:
            self._camera_view.set_top3_dwell_state(
                self._top3_dwell.set_low_confidence(self._is_low_confidence)
            )
        if (
            config.recognition.active_model != previous_model
            and not self._custom_recognizer_injected
        ):
            self._recognizer = None
        for model_id, button in self._model_buttons.items():
            blocker = QSignalBlocker(button)
            button.setChecked(model_id == config.recognition.active_model)
            del blocker
        self.threshold_panel.set_config(config)
        self.xai_panel.set_config(config)
        self.data_collector_widget.set_config(config)
        self._refresh_header_guide()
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
            self._refresh_header_guide()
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
        self._refresh_header_guide()
        if self._tracker is not None:
            self._tracker.set_dominant_hand(handedness)
        dock_side: Literal["right", "left"] = "left" if handedness is Handedness.LEFT else "right"
        lab_idle = self._lab_dwell.set_dock_side(dock_side)
        if self._app_mode is AppMode.DEMO and self._lab_dwell.is_active:
            self._camera_view.set_lab_dwell_state(lab_idle)
        else:
            self._camera_view.set_lab_dwell_state(None)
        self._reset_hand_pose()
        self.handedness_changed.emit(handedness)

    def append_character(self, text: str) -> None:
        """Append committed character(s) to the Demo Mode output text buffer."""
        if not text:
            return
        self._expire_undo_clear_buffer()
        self._invalidate_last_replacement()
        self._text_buffer.append(text)
        self._sync_output_text()

    def backspace_character(self) -> bool:
        """Delete the last character in the output text buffer."""
        previous_text = self.output_text
        removed = self._text_buffer.backspace()
        if removed:
            self._invalidate_last_replacement()
            self._sync_output_text()
            self._arm_text_undo(previous_text)
        return removed

    def clear_output_text(self) -> None:
        """Clear all characters from the output text buffer."""
        self._expire_undo_clear_buffer()
        self._invalidate_last_replacement()
        if self._text_buffer.is_empty:
            return
        self._text_buffer.clear()
        self._sync_output_text()

    def undo_last_stroke(self) -> bool:
        """Undo the active/last stroke on canvas, or restore recently deleted text when empty."""
        if self._interaction_mechanism is not None:
            removed = self._interaction_mechanism.undo_last_stroke()
            if removed:
                self._refresh_snapshot_after_undo()
                self._show_feedback("Đã hoàn tác 1 nét")
                return True
        if self.can_restore_cleared_text:
            return self.restore_cleared_text()
        return False

    def clear_canvas(self) -> None:
        """Clear all active and completed strokes currently drawn on the canvas."""
        if self._interaction_mechanism is None:
            return
        self._clear_canvas_strokes()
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

    def delete_character_or_clear_canvas(self) -> bool:
        """Clear in-progress canvas strokes if present, else delete last committed character."""
        snap = self._interaction_snapshot
        if snap is not None and (snap.active_stroke or snap.completed_strokes):
            self.clear_canvas()
            return True
        deleted_char = self.output_text[-1] if self.output_text else ""
        removed = self.backspace_character()
        if removed:
            if self._app_mode is AppMode.DEMO and deleted_char:
                self._show_feedback(
                    f"Đã xóa '{deleted_char}' — giữ 'Khôi phục' để lấy lại",
                    duration_ms=UNDO_CLEAR_WINDOW_MS,
                )
            else:
                self._show_feedback("Đã xóa 1 ký tự")
        return removed

    def clear_all_input(self) -> None:
        """Clear all strokes, output text, and lab lookup state."""
        cleared_text = self.output_text
        if self._app_mode is AppMode.DEMO:
            self.start_new_lab_lookup(preserve_dwell_guard=True)
            if cleared_text:
                self._arm_text_undo(cleared_text)
                self._show_feedback(
                    "Đã xóa mã — giữ 'Khôi phục' để lấy lại",
                    duration_ms=UNDO_CLEAR_WINDOW_MS,
                )
            return
        self._clear_canvas_strokes()
        self.clear_output_text()
        self._show_feedback("Đã xóa toàn bộ")

    def _sync_output_text(self) -> None:
        text = self._text_buffer.text
        self._sync_lab_lookup(text)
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
            DwellButtonId.BACKSPACE: self.delete_character_or_clear_canvas,
            DwellButtonId.CLEAR_ALL: self.clear_all_input,
            DwellButtonId.CLEAR: self.clear_canvas,
            DwellButtonId.COPY: self.copy_text_to_clipboard,
        }
        action = handlers.get(button_id)
        if action is not None:
            action()
        self.dwell_action_triggered.emit(button_id)

    def _resolve_dwell_point(self, result: TrackingResult) -> tuple[float, float] | None:
        if result.frame_point is not None:
            return result.frame_point
        raw_pt = result.raw_frame_point
        if raw_pt is not None and 0.0 <= raw_pt[0] <= 1.0 and 0.0 <= raw_pt[1] <= 1.0:
            return raw_pt
        roi_pt = result.roi_point
        if roi_pt is not None:
            roi = self._config.roi
            return (
                roi.x_min + roi_pt[0] * (roi.x_max - roi.x_min),
                roi.y_min + roi_pt[1] * (roi.y_max - roi.y_min),
            )
        return None

    def process_tracking_result(self, result: TrackingResult) -> InteractionSnapshot | None:
        """Advance tracking display, virtual dwell buttons, and the interaction mechanism."""
        self._set_tracking_result(result)
        if isinstance(self._interaction_mechanism, M1DwellMechanism):
            self._interaction_mechanism.set_aspect_ratio(self._live_roi_aspect_ratio())
        elif isinstance(self._interaction_mechanism, M2GestureMechanism):
            self._interaction_mechanism.set_aspect_ratio(self._frame_aspect_ratio)
        raw_pose = classify_hand_pose(
            result.landmarks,
            aspect_ratio=self._frame_aspect_ratio,
            was_pinching=(self._hand_pose is HandPose.PINCH),
        )
        stable_pose = self._pose_debouncer.update(raw_pose, result.timestamp)
        self._set_hand_pose(stable_pose)
        distance_status = classify_hand_distance(
            result.landmarks,
            aspect_ratio=self._frame_aspect_ratio,
        )
        self._set_hand_distance(distance_status)
        if self._app_mode is AppMode.DEMO:
            fatigue = self._fatigue_monitor.update(
                result.state is not TrackingState.OUT_OF_RANGE,
                result.timestamp,
            )
            self._camera_view.set_fatigue_banner(
                fatigue.message if fatigue.should_suggest_rest else ""
            )
        else:
            self._camera_view.set_fatigue_banner("")

        is_inking = (
            self._interaction_snapshot is not None
            and self._interaction_snapshot.state is InteractionState.INKING
        )
        dwell_cursor = None if is_inking else self._resolve_dwell_point(result)
        dwell_suppress = False
        if self._app_mode is AppMode.DEMO:
            dwell_state = self._dwell_buttons.update(dwell_cursor, timestamp_s=result.timestamp)
            dwell_suppress = dwell_state.suppress_ink
            self._camera_view.set_dwell_button_state(dwell_state)

            if dwell_state.triggered_id is not None:
                self._handle_dwell_action(dwell_state.triggered_id)

        top3_suppress = False
        if self._app_mode is AppMode.DEMO and self._top3_dwell.is_active:
            top3_state = self._top3_dwell.update(dwell_cursor, timestamp_s=result.timestamp)
            top3_suppress = top3_state.suppress_ink
            self._camera_view.set_top3_dwell_state(top3_state)
            if top3_state.triggered_index is not None:
                self.select_prediction_rank(top3_state.triggered_index)

        lab_suppress = False
        if self._app_mode is AppMode.DEMO and self._lab_dwell.needs_update:
            lab_state = self._lab_dwell.update(dwell_cursor, timestamp_s=result.timestamp)
            lab_suppress = lab_state.suppress_ink
            if lab_state.button_state is not None:
                self._camera_view.set_lab_dwell_state(lab_state)
            lab_hovered_id = (
                lab_state.button_state.hovered_id if lab_state.button_state is not None else None
            )
            lab_progress = (
                lab_state.button_state.progress if lab_state.button_state is not None else 0.0
            )
            self.lab_lookup_panel.set_dwell_progress(lab_hovered_id, lab_progress)
            if lab_state.triggered_code is not None:
                self.select_lab_suggestion(lab_state.triggered_code)
            elif lab_state.triggered_tab is not None:
                self.select_lab_dossier_tab(lab_state.triggered_tab)
            elif lab_state.triggered_copy:
                self.copy_text_to_clipboard()
            elif lab_state.triggered_new_lookup:
                self.start_new_lab_lookup(preserve_dwell_guard=True)

        if self._interaction_mechanism is None:
            return None

        in_outer_belt = dwell_suppress or top3_suppress or lab_suppress
        if result.state is TrackingState.OUT_OF_RANGE and in_outer_belt:
            return self._interaction_snapshot

        runner_ink_enabled = self._app_mode is not AppMode.EXPERIMENT_RUNNER or (
            self._experiment_session is not None
            and self._experiment_session.state in (RunnerState.WARM_UP, RunnerState.FORMAL_CODES)
            and not self._experiment_session.awaiting_rewrite
        )
        dossier_open = self._app_mode is AppMode.DEMO and self._active_dossier_record is not None
        snapshot = self._interaction_mechanism.update(
            result,
            timestamp_s=result.timestamp,
            suppress_ink=(
                dwell_suppress
                or top3_suppress
                or lab_suppress
                or dossier_open
                or not runner_ink_enabled
            ),
        )
        if snapshot.state is InteractionState.INKING:
            if self._can_replace_last_char:
                self._invalidate_last_replacement()
            self._clear_commit_confirmation()
            self._expire_undo_clear_buffer()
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
            elif self._app_mode is AppMode.DEMO:
                self._recognize_committed_sample(snapshot.committed_sample)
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
        self._invalidate_last_replacement()
        self._lab_dwell.clear()
        self._camera_view.set_lab_dwell_state(None)
        self._active_dossier_record = None
        self._active_incompatibilities = ()
        self._camera_view.set_chemical_dossier(None)
        self.lab_lookup_panel.set_dwell_progress(None, 0.0)
        self._camera_view.set_status_message("Đang kết nối webcam...")
        if self._app_mode is AppMode.DEMO:
            self._camera_view.set_dwell_button_state(
                DwellButtonState(regions=self._dwell_buttons.regions)
            )
            self._sync_lab_lookup(self.output_text, emit_found=False)
        else:
            self._camera_view.set_dwell_button_state(None)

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
        self._invalidate_last_replacement()
        self._lab_dwell.clear()
        self._camera_view.set_lab_dwell_state(None)
        self._active_dossier_record = None
        self._active_incompatibilities = ()
        self._camera_view.set_chemical_dossier(None)
        self.lab_lookup_panel.set_dwell_progress(None, 0.0)

    def _set_tracking_result(self, result: TrackingResult | None) -> None:
        self._tracking_result = result
        state = result.state if result is not None else TrackingState.OUT_OF_RANGE
        self._tracking_state_label.setText(state.display_label)
        self._camera_view.set_tracking_result(result)

    def _set_hand_pose(self, pose: HandPose) -> None:
        self._hand_pose = pose
        self._pose_label.setText(f"Dáng tay: {pose.display_label}")
        self._camera_view.set_hand_pose(pose)

    def _set_hand_distance(self, status: HandDistanceStatus) -> None:
        self._hand_distance = status
        self._camera_view.set_hand_distance(status)

    def _reset_hand_pose(self) -> None:
        self._pose_debouncer.reset()
        self._set_hand_pose(HandPose.UNKNOWN)
        self._set_hand_distance(HandDistanceStatus.UNKNOWN)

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
        self._invalidate_last_replacement()
        self._lab_dwell.clear()
        self._camera_view.set_lab_dwell_state(None)
        self._active_dossier_record = None
        self._active_incompatibilities = ()
        self._camera_view.set_chemical_dossier(None)
        self.lab_lookup_panel.set_dwell_progress(None, 0.0)
        self._camera_view.set_status_message(message, show_retry=True)

    def _handle_mode_key(self, key: int) -> bool:
        if self._app_mode is AppMode.DATA_COLLECTOR:
            return self.data_collector_widget.handle_review_key(key)
        if self._app_mode is AppMode.DEMO and self._can_replace_last_char:
            rank = {
                int(Qt.Key.Key_1): 0,
                int(Qt.Key.Key_2): 1,
                int(Qt.Key.Key_3): 2,
            }.get(key)
            if rank is not None:
                return self.select_prediction_rank(rank)
        return False

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is None:
            super().keyPressEvent(event)
            return
        if event.isAutoRepeat():
            event.accept()
            return
        if self._handle_mode_key(event.key()):
            event.accept()
            return
        if self._app_mode is AppMode.EXPERIMENT_RUNNER:
            if event.key() == Qt.Key.Key_F1:
                self.experiment_runner_widget.trigger_facilitator_flag("false_start")
                event.accept()
                return
            if event.key() == Qt.Key.Key_F2:
                self.experiment_runner_widget.trigger_facilitator_flag("false_end")
                event.accept()
                return
            if event.key() == Qt.Key.Key_F3:
                self.experiment_runner_widget.trigger_facilitator_note()
                event.accept()
                return
            if self._runner_trial_active():
                if event.key() == Qt.Key.Key_Backspace:
                    self._runner_backspace()
                    event.accept()
                    return
                if event.key() == Qt.Key.Key_R:
                    self._runner_rewrite()
                    event.accept()
                    return
        if self._m3_accepts_keys() and isinstance(self._interaction_mechanism, M3SpacebarMechanism):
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
        if self._m3_accepts_keys() and isinstance(self._interaction_mechanism, M3SpacebarMechanism):
            if event.key() == Qt.Key.Key_Space:
                self._interaction_mechanism.on_space_released()
                event.accept()
                return
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                event.accept()
                return
        super().keyReleaseEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent | None) -> bool:
        if event is None:
            return False
        if (
            self._app_mode is AppMode.EXPERIMENT_RUNNER
            and isinstance(event, QKeyEvent)
            and event.type() is QEvent.Type.KeyPress
            and not event.isAutoRepeat()
            and event.key() in (Qt.Key.Key_F1, Qt.Key.Key_F2, Qt.Key.Key_F3)
        ):
            self.keyPressEvent(event)
            return True
        if isinstance(watched, QAbstractSpinBox):
            return False
        if isinstance(watched, (QLineEdit, QPlainTextEdit)) and not watched.isReadOnly():
            return False
        if (
            self._app_mode is AppMode.DEMO
            and self._active_dossier_record is not None
            and isinstance(event, QKeyEvent)
            and event.type() is QEvent.Type.KeyPress
            and not event.isAutoRepeat()
            and event.key() == Qt.Key.Key_Tab
        ):
            self.cycle_lab_dossier_tab()
            event.accept()
            return True
        if isinstance(event, QKeyEvent):
            if (
                event.type() is QEvent.Type.KeyPress
                and not event.isAutoRepeat()
                and self._handle_mode_key(event.key())
            ):
                event.accept()
                return True
            if (
                self._app_mode is AppMode.EXPERIMENT_RUNNER
                and self._runner_trial_active()
                and event.type() is QEvent.Type.KeyPress
                and not event.isAutoRepeat()
                and event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_R)
            ):
                self.keyPressEvent(event)
                return True
            if self._m3_accepts_keys() and event.key() in (
                Qt.Key.Key_Space,
                Qt.Key.Key_Return,
                Qt.Key.Key_Enter,
            ):
                if event.isAutoRepeat():
                    event.accept()
                    return True
                if event.type() is QEvent.Type.KeyPress:
                    self.keyPressEvent(event)
                    return True
                if event.type() is QEvent.Type.KeyRelease:
                    self.keyReleaseEvent(event)
                    return True
        return False

    def closeEvent(self, event: QCloseEvent | None) -> None:
        self._feedback_timer.stop()
        self._undo_clear_timer.stop()
        self._commit_hud_timer.stop()
        self._runner_timer.stop()
        self.experiment_runner_widget.stop_timers()
        self.stop_camera()
        self._earcon_player.close()
        if self._experiment_session is not None:
            self._experiment_session.close()
        super().closeEvent(event)
