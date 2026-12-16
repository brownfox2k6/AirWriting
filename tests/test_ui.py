"""Headless PyQt6 UI tests for CameraViewWidget and MainWindow."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PyQt6.QtCore import QCoreApplication, QPoint, Qt
from PyQt6.QtGui import QImage, QKeyEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLabel

from airwriting.config import AppConfig, ROIConfig, load_config
from airwriting.core.camera import Handedness
from airwriting.core.roi import ROIRect
from airwriting.core.tracking import (
    INDEX_FINGER_TIP,
    DetectedHand,
    TrackingResult,
    TrackingState,
)
from airwriting.interaction.hand_pose import HandPose
from airwriting.interaction.m2_gesture import M2GestureMechanism
from airwriting.interaction.m3_spacebar import M3SpacebarMechanism
from airwriting.interaction.state_machine import InteractionState
from airwriting.ui.camera_view import CameraViewWidget
from airwriting.ui.earcons import EarconEvent, EarconPlayer
from airwriting.ui.main_window import MainWindow
from conftest import pump_until


def _fake_hand(
    handedness: Handedness,
    index_tip: tuple[float, float],
    score: float = 0.95,
) -> DetectedHand:
    points = [(0.5, 0.5, 0.0) for _ in range(21)]
    points[INDEX_FINGER_TIP] = (index_tip[0], index_tip[1], 0.0)
    return DetectedHand(handedness=handedness, score=score, landmarks=tuple(points))


def _pose_hand(
    handedness: Handedness,
    *,
    thumb: bool = False,
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    pinch: bool = False,
) -> DetectedHand:
    pts: list[tuple[float, float, float]] = [(0.50, 0.70, 0.0)]
    pts.extend([(0.46, 0.66, 0.0), (0.43, 0.61, 0.0)])
    if pinch:
        index = True
        pts.extend([(0.44, 0.50, 0.0), (0.45, 0.44, 0.0)])
    elif thumb:
        pts.extend([(0.40, 0.57, 0.0), (0.37, 0.54, 0.0)])
    else:
        pts.extend([(0.47, 0.59, 0.0), (0.52, 0.60, 0.0)])
    for (mx, my), extended in (
        ((0.46, 0.56), index),
        ((0.50, 0.55), middle),
        ((0.54, 0.56), ring),
        ((0.57, 0.58), pinky),
    ):
        pts.append((mx, my, 0.0))
        if extended:
            pts.extend([(mx, my - 0.06, 0.0), (mx, my - 0.10, 0.0), (mx, my - 0.13, 0.0)])
        else:
            pts.extend([(mx, my - 0.04, 0.0), (mx, my + 0.01, 0.0), (mx, my + 0.04, 0.0)])
    return DetectedHand(handedness=handedness, score=0.96, landmarks=tuple(pts))


class ControllableHandDetector:
    """Thread-safe fake HandDetector for testing live MainWindow tracking states."""

    def __init__(self, initial_hands: list[DetectedHand] | None = None) -> None:
        self.hands: list[DetectedHand] = list(initial_hands or [])
        self.flicker_once: list[DetectedHand] | None = None
        self.detect_calls = 0
        self.closed = False

    def detect(self, rgb_frame: NDArray[np.uint8], timestamp_ms: int) -> list[DetectedHand]:
        self.detect_calls += 1
        if self.flicker_once is not None:
            hands = list(self.flicker_once)
            self.flicker_once = None
            return hands
        return list(self.hands)

    def close(self) -> None:
        self.closed = True


class RepeatingFrameSource:
    """Fake FrameSource that produces frames until released or fails to open."""

    def __init__(self, *, open_ok: bool = True, width: int = 320, height: int = 240) -> None:
        self._open_ok = open_ok
        self._frame = np.full((height, width, 3), 128, dtype=np.uint8)
        self._opened = False
        self.released = False
        self.read_count = 0

    def open(self) -> bool:
        self._opened = self._open_ok
        return self._open_ok

    def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
        if not self._opened:
            return (False, None)
        self.read_count += 1
        time.sleep(0.01)
        return (True, self._frame)

    def release(self) -> None:
        self.released = True
        self._opened = False


def test_camera_view_computes_aspect_fitted_video_and_active_roi_rects(
    qt_app: QCoreApplication,
) -> None:
    roi = ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85)
    widget = CameraViewWidget(roi)
    widget.resize(1000, 600)

    # 4:3 image inside 1000x600 -> fitted video rect is 800x600 centered at x=100
    image = QImage(640, 480, QImage.Format.Format_RGB888)
    image.fill(0)
    widget.set_frame(image)
    widget.grab()  # Exercises paintEvent offscreen

    assert widget.video_rect() == ROIRect(x=100, y=0, width=800, height=600)
    assert widget.active_roi_rect() == ROIRect(x=220, y=90, width=560, height=420)
    qt_app.processEvents()


def test_main_window_toggles_handedness_immediately_and_emits_signal(
    qt_app: QCoreApplication,
) -> None:
    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        auto_start=False,
    )
    changes: list[Handedness] = []
    window.handedness_changed.connect(changes.append)

    assert window.handedness is Handedness.RIGHT

    window.left_hand_button.click()
    assert window.handedness is Handedness.LEFT
    assert changes == [Handedness.LEFT]

    window.right_hand_button.click()
    assert window.handedness is Handedness.RIGHT
    assert changes == [Handedness.LEFT, Handedness.RIGHT]

    window.close()
    qt_app.processEvents()


def test_experiment_runner_widget_starts_p00_and_displays_scheduled_target(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from airwriting.experiment.runner_session import RunnerSession, RunnerState
    from airwriting.experiment.telemetry import TelemetryCsvWriter
    from airwriting.recognition.base import Prediction
    from airwriting.ui.experiment_runner import ExperimentRunnerWidget

    class StubRecognizer:
        def predict_top_k(self, sample: object, k: int = 3) -> list[Prediction]:
            del sample, k
            return [Prediction("0", 90.0)]

    session = RunnerSession(
        load_config(),
        recognizer=StubRecognizer(),
        official_writer=TelemetryCsvWriter(tmp_path / "official.csv"),
    )
    widget = ExperimentRunnerWidget()
    widget.set_session(session)
    widget.participant_input.setText("P00")
    widget.start_button.click()

    assert session.view.state is RunnerState.PRE_BLOCK
    assert session.view.participant_id == "P00"
    assert widget.mechanism_label.text().startswith(session.schedule.mechanism_order[0])
    widget.begin_block_button.click()
    assert session.view.state is RunnerState.WARM_UP
    assert widget.target_label.text() == session.view.target_char
    assert widget.attempt_label.text() == "Lần thử 1/3"
    visible_text = " ".join(label.text() for label in widget.findChildren(QLabel))
    assert "autocomplete" not in visible_text.lower()
    assert "top-3" not in visible_text.lower()

    session.close()
    widget.close()
    qt_app.processEvents()


def test_main_window_experiment_runner_uses_p00_schedule_and_locks_mechanisms(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from airwriting.experiment.runner_session import RunnerSession, RunnerState
    from airwriting.experiment.telemetry import TelemetryCsvWriter
    from airwriting.recognition.base import Prediction
    from airwriting.ui.main_window import AppMode

    class StubRecognizer:
        def predict_top_k(self, sample: object, k: int = 3) -> list[Prediction]:
            del sample, k
            return [Prediction("0", 90.0)]

    session = RunnerSession(
        load_config(),
        recognizer=StubRecognizer(),
        official_writer=TelemetryCsvWriter(tmp_path / "official.csv"),
    )
    window = MainWindow(load_config(), experiment_session=session, auto_start=False)
    window.experiment_mode_button.click()
    assert window.app_mode is AppMode.EXPERIMENT_RUNNER
    window.experiment_runner_widget.start_button.click()

    assert session.view.state is RunnerState.PRE_BLOCK
    assert session.view.participant_id == "P01"
    assert window.active_mechanism_id.value == session.view.mechanism
    window.experiment_runner_widget.begin_block_button.click()
    assert session.view.state is RunnerState.WARM_UP
    assert window.is_facilitator_drawer_open is False
    assert window.camera_view.experiment_hud is not None
    assert window.camera_view.experiment_hud.target_char == session.view.target_char
    assert all(not button.isEnabled() for button in window._mechanism_buttons.values())
    initial_target = session.view.target_char

    # Leaving Runner mode must not reopen mechanism switching during a scheduled block.
    window.demo_mode_button.click()
    assert all(not button.isEnabled() for button in window._mechanism_buttons.values())
    mechanism_before_switch = window.active_mechanism_id
    assert mechanism_before_switch.value == "M2"
    window.select_mechanism(type(mechanism_before_switch).M1)
    assert window.active_mechanism_id is mechanism_before_switch
    window.experiment_mode_button.click()
    assert window.active_mechanism_id.value == session.view.mechanism

    QTest.keyPress(window, Qt.Key.Key_Backspace)
    assert session.view.attempt_no == 1
    assert session.view.target_char == initial_target
    QTest.keyPress(window, Qt.Key.Key_R)
    assert session.view.attempt_no == 2

    window.close()
    qt_app.processEvents()


def test_experiment_backspace_and_rewrite_route_for_all_mechanisms(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from airwriting.experiment.runner_session import RunnerSession
    from airwriting.experiment.telemetry import TelemetryCsvWriter
    from airwriting.recognition.base import Prediction
    from airwriting.ui.main_window import DemoMechanismId

    class StubRecognizer:
        def predict_top_k(self, sample: object, k: int = 3) -> list[Prediction]:
            del sample, k
            return [Prediction("0", 90.0)]

    # Default RunnerSession schedules M2-only regardless of participant ID.
    for participant_id in ("P00", "P01", "P03", "P05"):
        session = RunnerSession(
            load_config(),
            recognizer=StubRecognizer(),
            official_writer=TelemetryCsvWriter(tmp_path / f"{participant_id}_m2.csv"),
        )
        window = MainWindow(load_config(), experiment_session=session, auto_start=False)
        window.experiment_mode_button.click()
        window.experiment_runner_widget.participant_input.setText(participant_id)
        window.experiment_runner_widget.start_button.click()
        assert window.active_mechanism_id is DemoMechanismId.M2
        window.experiment_runner_widget.begin_block_button.click()

        initial_target = session.view.target_char
        QTest.keyPress(window, Qt.Key.Key_Backspace)
        assert session.view.attempt_no == 1
        assert session.view.target_char == initial_target
        QTest.keyPress(window, Qt.Key.Key_R)
        assert session.view.attempt_no == 2
        assert session.view.rewrite_count == 1
        assert session.view.target_char == initial_target

        window.close()
        qt_app.processEvents()

    # Multi-mechanism sessions (mechanisms=None) still route M1/M2/M3 cleanly.
    for participant_id, expected_mechanism in (
        ("P00", DemoMechanismId.M1),
        ("P03", DemoMechanismId.M2),
        ("P05", DemoMechanismId.M3),
    ):
        session = RunnerSession(
            load_config(),
            recognizer=StubRecognizer(),
            official_writer=TelemetryCsvWriter(tmp_path / f"{participant_id}.csv"),
            mechanisms=None,
        )
        window = MainWindow(load_config(), experiment_session=session, auto_start=False)
        window.experiment_mode_button.click()
        window.experiment_runner_widget.participant_input.setText(participant_id)
        window.experiment_runner_widget.start_button.click()
        assert window.active_mechanism_id is expected_mechanism
        window.experiment_runner_widget.begin_block_button.click()

        initial_target = session.view.target_char
        QTest.keyPress(window, Qt.Key.Key_Backspace)
        assert session.view.attempt_no == 1
        assert session.view.target_char == initial_target
        QTest.keyPress(window, Qt.Key.Key_R)
        assert session.view.attempt_no == 2
        assert session.view.rewrite_count == 1
        assert session.view.target_char == initial_target

        window.close()
        qt_app.processEvents()


def test_main_window_streams_frames_updates_fps_and_releases_on_close(
    qt_app: QCoreApplication,
) -> None:
    config = load_config()
    source = RepeatingFrameSource(open_ok=True)
    window = MainWindow(config, frame_source_factory=lambda: source, auto_start=True)

    assert pump_until(qt_app, lambda: window.fps > 0.0)
    assert window.camera_view.active_roi_rect() is not None

    window.close()
    qt_app.processEvents()
    assert source.released is True


def test_main_window_handles_camera_failure_gracefully_and_supports_retry(
    qt_app: QCoreApplication,
) -> None:
    config = load_config()
    failing = RepeatingFrameSource(open_ok=False)
    working = RepeatingFrameSource(open_ok=True)
    sources = iter([failing, working])

    window = MainWindow(config, frame_source_factory=lambda: next(sources), auto_start=True)

    assert pump_until(qt_app, lambda: "không mở được" in window.status_message.lower())
    assert failing.released is True

    window.retry_button.click()
    assert pump_until(qt_app, lambda: window.fps > 0.0)
    window.close()
    qt_app.processEvents()
    assert working.released is True


def test_main_window_displays_state_1_hover_cursor_and_transitions_to_state_0(
    qt_app: QCoreApplication,
) -> None:
    config = load_config()
    source = RepeatingFrameSource(open_ok=True, width=640, height=480)
    detector = ControllableHandDetector([_fake_hand(Handedness.RIGHT, (0.5, 0.5))])

    window = MainWindow(
        config,
        frame_source_factory=lambda: source,
        hand_detector_factory=lambda: detector,
        auto_start=True,
    )
    window.resize(1000, 600)

    assert pump_until(qt_app, lambda: window.tracking_state is TrackingState.HOVER)
    roi_rect = window.camera_view.active_roi_rect()
    cursor_pos = window.camera_view.cursor_widget_pos()
    assert roi_rect is not None
    assert cursor_pos is not None
    assert roi_rect.x <= cursor_pos[0] <= roi_rect.right
    assert roi_rect.y <= cursor_pos[1] <= roi_rect.bottom
    window.camera_view.grab()

    detector.hands = [_fake_hand(Handedness.RIGHT, (0.05, 0.05))]
    assert pump_until(qt_app, lambda: window.tracking_state is TrackingState.OUT_OF_RANGE)
    assert window.camera_view.cursor_widget_pos() is None

    window.close()
    qt_app.processEvents()
    assert detector.closed is True


def test_main_window_handedness_toggle_updates_live_tracking_immediately(
    qt_app: QCoreApplication,
) -> None:
    config = load_config()
    source = RepeatingFrameSource(open_ok=True, width=640, height=480)
    detector = ControllableHandDetector([_fake_hand(Handedness.RIGHT, (0.5, 0.5))])

    window = MainWindow(
        config,
        frame_source_factory=lambda: source,
        hand_detector_factory=lambda: detector,
        auto_start=True,
    )

    assert pump_until(qt_app, lambda: window.tracking_state is TrackingState.HOVER)

    window.left_hand_button.click()
    assert pump_until(qt_app, lambda: window.tracking_state is TrackingState.OUT_OF_RANGE)

    detector.hands = [_fake_hand(Handedness.LEFT, (0.5, 0.5))]
    assert pump_until(qt_app, lambda: window.tracking_state is TrackingState.HOVER)
    assert window.tracking_result is not None
    assert window.tracking_result.handedness is Handedness.LEFT

    window.close()
    qt_app.processEvents()
    assert detector.closed is True


def test_main_window_displays_live_debounced_hand_pose_and_resets_on_loss(
    qt_app: QCoreApplication,
) -> None:
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.04}})
    source = RepeatingFrameSource(open_ok=True, width=640, height=480)
    detector = ControllableHandDetector([_pose_hand(Handedness.RIGHT, pinch=True)])

    window = MainWindow(
        config,
        frame_source_factory=lambda: source,
        hand_detector_factory=lambda: detector,
        auto_start=True,
    )
    window.resize(1000, 600)

    assert pump_until(qt_app, lambda: window.hand_pose is HandPose.PINCH)
    assert window.camera_view.hand_pose is HandPose.PINCH
    window.camera_view.grab()

    detector.hands = [_pose_hand(Handedness.RIGHT, index=True)]
    assert pump_until(qt_app, lambda: window.hand_pose is HandPose.RELEASED)
    assert window.camera_view.hand_pose is HandPose.RELEASED

    detector.hands = [
        _pose_hand(Handedness.RIGHT, thumb=True, index=True, middle=True, ring=True, pinky=True)
    ]
    assert pump_until(qt_app, lambda: window.hand_pose is HandPose.OPEN_PALM)
    assert window.camera_view.hand_pose is HandPose.OPEN_PALM

    # Switching dominant hand when only Right hand is present resets pose immediately to UNKNOWN
    window.left_hand_button.click()
    assert window.hand_pose is HandPose.UNKNOWN
    assert window.camera_view.hand_pose is HandPose.UNKNOWN

    window.close()
    qt_app.processEvents()
    assert detector.closed is True


def _tracking_result(timestamp_s: float, point: tuple[float, float]) -> TrackingResult:
    return TrackingResult(
        state=TrackingState.HOVER,
        handedness=Handedness.RIGHT,
        raw_frame_point=point,
        frame_point=point,
        roi_point=point,
        landmarks=None,
        timestamp=timestamp_s,
    )


def _out_of_range_result(timestamp_s: float) -> TrackingResult:
    return TrackingResult(
        state=TrackingState.OUT_OF_RANGE,
        handedness=None,
        raw_frame_point=None,
        frame_point=None,
        roi_point=None,
        landmarks=None,
        timestamp=timestamp_s,
    )


def _new_headless_m3_window(
    qt_app: QCoreApplication,
    *,
    config: AppConfig | None = None,
) -> MainWindow:
    resolved_config = load_config() if config is None else config
    window = MainWindow(
        resolved_config,
        interaction_mechanism=M3SpacebarMechanism(resolved_config),
        auto_start=False,
    )
    window.show()
    window.setFocus()
    qt_app.processEvents()
    _send_tracking(window, 0.0, (0.5, 0.5))
    return window


def _send_tracking(
    window: MainWindow,
    timestamp_s: float,
    point: tuple[float, float],
) -> None:
    window._on_tracking_ready(_tracking_result(timestamp_s, point))


def _close_headless_window(qt_app: QCoreApplication, window: MainWindow) -> None:
    window.close()
    qt_app.processEvents()


def test_main_window_routes_space_and_enter_to_m3_and_renders_committed_sample(
    qt_app: QCoreApplication,
) -> None:
    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        auto_start=False,
    )
    window.show()
    window.setFocus()
    qt_app.processEvents()

    window._on_tracking_ready(_tracking_result(12.5, (0.2, 0.3)))
    assert window.camera_view.interaction_snapshot is not None
    assert window.camera_view.interaction_snapshot.state is InteractionState.HOVER

    QTest.keyPress(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(12.6, (0.2, 0.3)))
    assert window.camera_view.interaction_snapshot is not None
    assert window.camera_view.interaction_snapshot.state is InteractionState.INKING

    window._on_tracking_ready(_tracking_result(12.8, (0.4, 0.5)))
    QTest.keyRelease(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(12.9, (0.5, 0.6)))
    waiting = window.camera_view.interaction_snapshot
    assert waiting is not None
    assert waiting.state is InteractionState.WAITING_NEXT_STROKE
    assert len(waiting.completed_strokes) == 1

    QTest.keyPress(window, Qt.Key.Key_Return)
    window._on_tracking_ready(_tracking_result(13.0, (0.5, 0.6)))
    committed = window.camera_view.interaction_snapshot
    assert committed is not None
    assert committed.state is InteractionState.COMMITTED
    assert committed.committed_sample is not None
    assert len(committed.committed_sample.strokes) == 1
    # TrackingResult.timestamp is seconds, and the buffer rebases sample times to stroke start.
    assert abs(committed.committed_sample.strokes[0].points[-1].t - 0.2) < 1e-9

    QTest.keyRelease(window, Qt.Key.Key_Return)
    window._on_tracking_ready(_tracking_result(13.1, (0.5, 0.6)))
    QTest.keyPress(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(13.2, (0.2, 0.3)))
    window._on_tracking_ready(_tracking_result(13.3, (0.3, 0.4)))
    QTest.keyRelease(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(13.4, (0.3, 0.4)))
    QTest.keyPress(window, Qt.Key.Key_Enter)
    window._on_tracking_ready(_tracking_result(13.5, (0.3, 0.4)))
    enter_committed = window.camera_view.interaction_snapshot
    assert enter_committed is not None
    assert enter_committed.state is InteractionState.COMMITTED
    assert enter_committed.committed_sample is not None

    QTest.keyRelease(window, Qt.Key.Key_Enter)
    window.close()
    qt_app.processEvents()


def test_main_window_audio_toggle_suppresses_and_resumes_earcons_immediately(
    qt_app: QCoreApplication,
) -> None:
    class RecordingAudioBackend:
        def __init__(self) -> None:
            self.events: list[EarconEvent] = []

        def play(self, event: EarconEvent, pcm_data: bytes, sample_rate: int) -> None:
            self.events.append(event)

    backend = RecordingAudioBackend()
    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        auto_start=False,
        earcon_player=EarconPlayer(backend=backend),
    )
    window.show()
    window.setFocus()
    qt_app.processEvents()
    window._on_tracking_ready(_tracking_result(10.0, (0.2, 0.3)))

    assert window.audio_toggle_button.isChecked()
    window.audio_toggle_button.click()
    QTest.keyPress(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(10.1, (0.2, 0.3)))
    window._on_tracking_ready(_tracking_result(10.2, (0.4, 0.5)))
    QTest.keyRelease(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(10.3, (0.5, 0.6)))
    assert backend.events == []

    window.audio_toggle_button.click()
    QTest.keyPress(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(10.4, (0.5, 0.6)))
    window._on_tracking_ready(_tracking_result(10.5, (0.6, 0.7)))
    QTest.keyRelease(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(10.6, (0.7, 0.8)))
    QTest.keyPress(window, Qt.Key.Key_Return)
    window._on_tracking_ready(_tracking_result(10.7, (0.7, 0.8)))

    assert backend.events == [
        EarconEvent.PEN_DOWN,
        EarconEvent.PEN_UP,
        EarconEvent.COMMIT,
    ]
    window.close()
    qt_app.processEvents()


def test_main_window_ignores_auto_repeat_space_release_and_resets_m3_on_stop(
    qt_app: QCoreApplication,
) -> None:
    source = RepeatingFrameSource(open_ok=True)
    config = load_config()
    window = MainWindow(
        config,
        frame_source_factory=lambda: source,
        interaction_mechanism=M3SpacebarMechanism(config),
        auto_start=False,
    )
    window.show()
    window.setFocus()
    qt_app.processEvents()
    window._on_tracking_ready(_tracking_result(20.0, (0.3, 0.4)))

    QTest.keyPress(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(20.1, (0.3, 0.4)))
    repeat_release = QKeyEvent(
        QKeyEvent.Type.KeyRelease,
        Qt.Key.Key_Space,
        Qt.KeyboardModifier.NoModifier,
        " ",
        True,
        1,
    )
    qt_app.sendEvent(window, repeat_release)
    window._on_tracking_ready(_tracking_result(20.2, (0.4, 0.5)))
    still_inking = window.camera_view.interaction_snapshot
    assert still_inking is not None
    assert still_inking.state is InteractionState.INKING
    repeat_press = QKeyEvent(
        QKeyEvent.Type.KeyPress,
        Qt.Key.Key_Space,
        Qt.KeyboardModifier.NoModifier,
        " ",
        True,
        1,
    )
    qt_app.sendEvent(window, repeat_press)
    window._on_tracking_ready(_tracking_result(20.25, (0.45, 0.55)))
    assert window.camera_view.interaction_snapshot is not None
    assert window.camera_view.interaction_snapshot.state is InteractionState.INKING

    window.stop_camera()
    assert window.camera_view.interaction_snapshot is None
    window.start_camera()
    assert window.camera_view.interaction_snapshot is None
    assert pump_until(qt_app, lambda: source.read_count > 0)
    window.stop_camera()
    QTest.keyRelease(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(20.3, (0.5, 0.6)))
    reset_snapshot = window.camera_view.interaction_snapshot
    assert reset_snapshot is not None
    assert reset_snapshot.state is InteractionState.HOVER
    assert reset_snapshot.active_stroke == ()

    window.close()
    qt_app.processEvents()
    assert window.camera_view.interaction_snapshot is None


def test_main_window_handles_space_when_a_child_control_has_focus(
    qt_app: QCoreApplication,
) -> None:
    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        auto_start=False,
    )
    window.show()
    window.right_hand_button.setFocus()
    qt_app.processEvents()
    window._on_tracking_ready(_tracking_result(30.0, (0.3, 0.4)))

    QTest.keyPress(window.right_hand_button, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(30.1, (0.3, 0.4)))
    snapshot = window.camera_view.interaction_snapshot
    assert snapshot is not None
    assert snapshot.state is InteractionState.INKING

    window._on_tracking_ready(_tracking_result(30.15, (0.35, 0.45)))
    QTest.keyRelease(window.right_hand_button, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(30.2, (0.4, 0.5)))
    snapshot = window.camera_view.interaction_snapshot
    assert snapshot is not None
    assert snapshot.state is InteractionState.WAITING_NEXT_STROKE

    window.close()
    qt_app.processEvents()


def test_m3_headless_qt_writes_and_commits_three_strokes(qt_app: QCoreApplication) -> None:
    window = _new_headless_m3_window(qt_app)

    for stroke_index, (start, end) in enumerate(
        (
            ((0.1, 0.2), (0.2, 0.2)),
            ((0.3, 0.4), (0.4, 0.4)),
            ((0.5, 0.6), (0.6, 0.6)),
        )
    ):
        start_t = 1.0 + stroke_index
        QTest.keyPress(window, Qt.Key.Key_Space)
        _send_tracking(window, start_t, start)
        assert window.camera_view.interaction_snapshot is not None
        assert window.camera_view.interaction_snapshot.state is InteractionState.INKING
        _send_tracking(window, start_t + 0.2, end)
        QTest.keyRelease(window, Qt.Key.Key_Space)
        _send_tracking(window, start_t + 0.3, end)

        waiting = window.camera_view.interaction_snapshot
        assert waiting is not None
        assert waiting.state is InteractionState.WAITING_NEXT_STROKE
        assert len(waiting.completed_strokes) == stroke_index + 1
        assert waiting.active_stroke == ()

    QTest.keyPress(window, Qt.Key.Key_Return)
    _send_tracking(window, 3.4, (0.6, 0.6))
    committed = window.camera_view.interaction_snapshot
    assert committed is not None
    assert committed.state is InteractionState.COMMITTED
    sample = committed.committed_sample
    assert sample is not None
    assert sample.label == "0"
    assert sample.writer_id == "DEMO"
    assert sample.mechanism == "M3_spacebar"
    assert sample.num_strokes == 3
    assert [len(stroke.points) for stroke in sample.strokes] == [2, 2, 2]
    assert [(stroke.points[0].x, stroke.points[-1].x) for stroke in sample.strokes] == [
        (0.1, 0.2),
        (0.3, 0.4),
        (0.5, 0.6),
    ]
    assert [stroke.points[0].t for stroke in sample.strokes] == [0.0, 1.0, 2.0]

    QTest.keyRelease(window, Qt.Key.Key_Return)
    _close_headless_window(qt_app, window)


def test_m3_headless_qt_enter_without_strokes_does_not_commit(
    qt_app: QCoreApplication,
) -> None:
    window = _new_headless_m3_window(qt_app)

    QTest.keyPress(window, Qt.Key.Key_Enter)
    _send_tracking(window, 0.1, (0.5, 0.5))
    snapshot = window.camera_view.interaction_snapshot
    assert snapshot is not None
    assert snapshot.state is InteractionState.HOVER
    assert snapshot.completed_strokes == ()
    assert snapshot.active_stroke == ()
    assert snapshot.committed_sample is None

    QTest.keyRelease(window, Qt.Key.Key_Enter)
    _close_headless_window(qt_app, window)


def test_m3_headless_qt_auto_repeat_does_not_interrupt_and_release_finishes_stroke(
    qt_app: QCoreApplication,
) -> None:
    window = _new_headless_m3_window(qt_app)

    QTest.keyPress(window, Qt.Key.Key_Space)
    _send_tracking(window, 1.0, (0.2, 0.2))
    _send_tracking(window, 1.1, (0.4, 0.4))
    repeat_release = QKeyEvent(
        QKeyEvent.Type.KeyRelease,
        Qt.Key.Key_Space,
        Qt.KeyboardModifier.NoModifier,
        " ",
        True,
        1,
    )
    qt_app.sendEvent(window, repeat_release)
    _send_tracking(window, 1.2, (0.6, 0.6))
    still_inking = window.camera_view.interaction_snapshot
    assert still_inking is not None
    assert still_inking.state is InteractionState.INKING
    assert len(still_inking.active_stroke) == 3

    QTest.keyRelease(window, Qt.Key.Key_Space)
    _send_tracking(window, 1.3, (0.6, 0.6))
    completed = window.camera_view.interaction_snapshot
    assert completed is not None
    assert completed.state is InteractionState.WAITING_NEXT_STROKE
    assert completed.active_stroke == ()
    assert len(completed.completed_strokes) == 1
    assert len(completed.completed_strokes[0].points) == 3

    QTest.keyPress(window, Qt.Key.Key_Return)
    _send_tracking(window, 1.4, (0.6, 0.6))
    committed = window.camera_view.interaction_snapshot
    assert committed is not None
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 1
    assert len(committed.committed_sample.strokes[0].points) == 3

    QTest.keyRelease(window, Qt.Key.Key_Return)
    _close_headless_window(qt_app, window)


def test_m3_headless_qt_tracking_loss_finishes_stroke_and_reentry_stays_pen_up(
    qt_app: QCoreApplication,
) -> None:
    window = _new_headless_m3_window(qt_app)

    QTest.keyPress(window, Qt.Key.Key_Space)
    _send_tracking(window, 1.0, (0.1, 0.2))
    _send_tracking(window, 1.1, (0.2, 0.3))
    window._on_tracking_ready(_out_of_range_result(1.2))

    lost = window.camera_view.interaction_snapshot
    assert lost is not None
    assert lost.state is InteractionState.OUT_OF_RANGE
    assert lost.active_stroke == ()
    assert len(lost.completed_strokes) == 1
    assert len(lost.completed_strokes[0].points) == 2

    _send_tracking(window, 1.3, (0.8, 0.8))
    returned = window.camera_view.interaction_snapshot
    assert returned is not None
    assert returned.state is InteractionState.WAITING_NEXT_STROKE
    assert returned.active_stroke == ()
    assert len(returned.completed_strokes) == 1

    QTest.keyRelease(window, Qt.Key.Key_Space)
    _send_tracking(window, 1.4, (0.8, 0.8))
    QTest.keyPress(window, Qt.Key.Key_Space)
    _send_tracking(window, 1.5, (0.8, 0.8))
    _send_tracking(window, 1.6, (0.9, 0.9))
    QTest.keyRelease(window, Qt.Key.Key_Space)
    _send_tracking(window, 1.7, (0.9, 0.9))

    two_strokes = window.camera_view.interaction_snapshot
    assert two_strokes is not None
    assert two_strokes.state is InteractionState.WAITING_NEXT_STROKE
    assert len(two_strokes.completed_strokes) == 2
    assert [len(stroke.points) for stroke in two_strokes.completed_strokes] == [2, 2]

    QTest.keyPress(window, Qt.Key.Key_Return)
    _send_tracking(window, 1.8, (0.9, 0.9))
    committed = window.camera_view.interaction_snapshot
    assert committed is not None
    sample = committed.committed_sample
    assert sample is not None
    assert sample.num_strokes == 2
    assert sample.strokes[0].points[-1].x == 0.2
    assert sample.strokes[1].points[0].x == 0.8
    assert abs(sample.path_length() - (2**0.5 * 0.1 + 2**0.5 * 0.1)) < 1e-9

    QTest.keyRelease(window, Qt.Key.Key_Return)
    _close_headless_window(qt_app, window)


def test_m3_headless_qt_timeout_progress_and_commit_use_tracking_time(
    qt_app: QCoreApplication,
) -> None:
    config = load_config(
        overrides={"m3_spacebar": {"commit_timeout_s": 0.5, "use_timeout_commit": True}}
    )
    window = _new_headless_m3_window(qt_app, config=config)

    QTest.keyPress(window, Qt.Key.Key_Space)
    _send_tracking(window, 5.0, (0.2, 0.2))
    _send_tracking(window, 5.2, (0.4, 0.4))
    QTest.keyRelease(window, Qt.Key.Key_Space)
    _send_tracking(window, 5.3, (0.4, 0.4))

    _send_tracking(window, 5.55, (0.4, 0.4))
    progress = window.camera_view.interaction_snapshot
    assert progress is not None
    assert progress.state is InteractionState.WAITING_NEXT_STROKE
    assert abs(progress.progress - 0.5) < 1e-9
    assert len(progress.completed_strokes) == 1

    _send_tracking(window, 5.8, (0.4, 0.4))
    committed = window.camera_view.interaction_snapshot
    assert committed is not None
    assert committed.state is InteractionState.COMMITTED
    assert committed.progress == 1.0
    assert committed.committed_sample is not None
    assert committed.committed_sample.num_strokes == 1
    assert abs(committed.committed_sample.duration_s - 0.2) < 1e-9

    _close_headless_window(qt_app, window)


def test_main_window_filters_one_frame_pose_flicker_via_debounce(
    qt_app: QCoreApplication,
) -> None:
    config = load_config(overrides={"m2_gesture": {"debounce_s": 0.12}})
    source = RepeatingFrameSource(open_ok=True, width=640, height=480)
    detector = ControllableHandDetector([_pose_hand(Handedness.RIGHT, pinch=True)])

    window = MainWindow(
        config,
        frame_source_factory=lambda: source,
        hand_detector_factory=lambda: detector,
        auto_start=True,
    )
    assert pump_until(qt_app, lambda: window.hand_pose is HandPose.PINCH)

    # Inject a single-frame RELEASED flicker (~0.01s << 0.12s debounce)
    observed_during_flicker: list[HandPose] = []
    detector.flicker_once = [_pose_hand(Handedness.RIGHT, index=True)]
    start_calls = detector.detect_calls
    assert pump_until(
        qt_app,
        lambda: (
            observed_during_flicker.append(window.hand_pose) is None
            and detector.detect_calls >= start_calls + 5
        ),
    )
    assert set(observed_during_flicker) == {HandPose.PINCH}

    window.close()
    qt_app.processEvents()
    assert detector.closed is True


def test_main_window_forwards_current_frame_aspect_ratio_to_m2(
    qt_app: QCoreApplication,
) -> None:
    config = load_config()
    mechanism = M2GestureMechanism(config)
    window = MainWindow(config, interaction_mechanism=mechanism, auto_start=False)
    window._on_frame_ready(QImage(1920, 1080, QImage.Format.Format_RGB32), 30.0)

    window.process_tracking_result(_tracking_result(1.0, (0.5, 0.5)))

    assert mechanism.aspect_ratio == 16.0 / 9.0
    window.close()
    qt_app.processEvents()


def test_camera_view_renders_separate_strokes_without_connecting_diagonal(
    qt_app: QCoreApplication,
) -> None:
    from PyQt6.QtGui import QColor

    from airwriting.core.trajectory import Stroke, TrajectoryPoint
    from airwriting.interaction.state_machine import InteractionSnapshot, InteractionState

    roi = ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85)
    widget = CameraViewWidget(roi)
    widget.resize(1000, 600)

    bg = QColor(18, 20, 24)
    frame = QImage(640, 480, QImage.Format.Format_RGB888)
    frame.fill(bg)
    widget.set_frame(frame)

    stroke_1 = Stroke(
        points=(
            TrajectoryPoint(x=0.1, y=0.2, t=0.0),
            TrajectoryPoint(x=0.9, y=0.2, t=0.2),
        )
    )
    active_stroke = (
        TrajectoryPoint(x=0.1, y=0.8, t=0.5),
        TrajectoryPoint(x=0.9, y=0.8, t=0.7),
    )
    snapshot = InteractionSnapshot(
        state=InteractionState.INKING,
        mechanism_name="M3_spacebar",
        completed_strokes=(stroke_1,),
        active_stroke=active_stroke,
        cursor_roi=(0.9, 0.8),
        progress=0.0,
        committed_sample=None,
    )
    widget.set_interaction_snapshot(snapshot)
    assert widget.interaction_snapshot == snapshot

    rendered = widget.grab().toImage()

    p_s1 = widget.roi_point_to_widget_pos(0.5, 0.2)
    p_s2 = widget.roi_point_to_widget_pos(0.5, 0.8)
    # Midpoint of forbidden diagonal connecting (0.9, 0.2) -> (0.1, 0.8) is (0.5, 0.5)
    p_diag = widget.roi_point_to_widget_pos(0.5, 0.5)
    assert p_s1 is not None and p_s2 is not None and p_diag is not None

    assert rendered.pixelColor(p_s1[0], p_s1[1]) != bg
    assert rendered.pixelColor(p_s2[0], p_s2[1]) != bg
    assert rendered.pixelColor(p_diag[0], p_diag[1]) == bg

    # Clearing / COMMITTED snapshot removes all strokes from the canvas
    cleared_snapshot = InteractionSnapshot(
        state=InteractionState.COMMITTED,
        mechanism_name="M3_spacebar",
        completed_strokes=(),
        active_stroke=(),
        cursor_roi=(0.9, 0.8),
        progress=1.0,
        committed_sample=None,
    )
    widget.set_interaction_snapshot(cleared_snapshot)
    cleared_img = widget.grab().toImage()
    assert cleared_img.pixelColor(p_s1[0], p_s1[1]) == bg
    assert cleared_img.pixelColor(p_s2[0], p_s2[1]) == bg
    qt_app.processEvents()


def test_camera_view_renders_progress_states_and_resets_snapshot_on_status_message(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.interaction.state_machine import InteractionSnapshot, InteractionState

    roi = ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85)
    widget = CameraViewWidget(roi)
    widget.resize(800, 600)

    frame = QImage(640, 480, QImage.Format.Format_RGB888)
    frame.fill(0)
    widget.set_frame(frame)

    for state, progress, cursor in (
        (InteractionState.DWELL_START, 0.5, (0.5, 0.5)),
        (InteractionState.DWELL_END, 0.6, (0.5, 0.5)),
        (InteractionState.WAITING_NEXT_STROKE, 0.3, (0.4, 0.4)),
        (InteractionState.COMMIT_HOLD, 0.85, (0.5, 0.5)),
        (InteractionState.OUT_OF_RANGE, 0.0, None),
    ):
        widget.set_interaction_snapshot(
            InteractionSnapshot(
                state=state,
                mechanism_name="M1_dwell",
                completed_strokes=(),
                active_stroke=(),
                cursor_roi=cursor,
                progress=progress,
                committed_sample=None,
            )
        )
        widget.grab()

    widget.set_status_message("Đang kết nối lại...")
    assert widget.interaction_snapshot is None
    widget.grab()
    qt_app.processEvents()


def test_camera_view_renders_four_distinct_stroke_colors_and_all_dual_coded_states(
    qt_app: QCoreApplication,
) -> None:
    from PyQt6.QtGui import QColor

    from airwriting.core.trajectory import Stroke, TrajectoryPoint
    from airwriting.interaction.state_machine import InteractionSnapshot, InteractionState
    from airwriting.ui.visual_feedback import stroke_color_rgb

    roi = ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85)
    widget = CameraViewWidget(roi)
    widget.resize(1000, 600)

    bg = QColor(18, 20, 24)
    frame = QImage(640, 480, QImage.Format.Format_RGB888)
    frame.fill(bg)
    widget.set_frame(frame)

    # 4-stroke character layout (like 'E'): 3 completed strokes + 1 active stroke
    strokes = (
        Stroke(
            points=(
                TrajectoryPoint(x=0.15, y=0.15, t=0.0),
                TrajectoryPoint(x=0.15, y=0.85, t=0.2),
            )
        ),
        Stroke(
            points=(
                TrajectoryPoint(x=0.30, y=0.20, t=0.4),
                TrajectoryPoint(x=0.85, y=0.20, t=0.6),
            )
        ),
        Stroke(
            points=(
                TrajectoryPoint(x=0.30, y=0.50, t=0.8),
                TrajectoryPoint(x=0.80, y=0.50, t=1.0),
            )
        ),
    )
    active = (
        TrajectoryPoint(x=0.30, y=0.80, t=1.2),
        TrajectoryPoint(x=0.85, y=0.80, t=1.4),
    )

    for state in InteractionState:
        widget.set_interaction_snapshot(
            InteractionSnapshot(
                state=state,
                mechanism_name="M1_dwell",
                completed_strokes=strokes,
                active_stroke=active,
                cursor_roi=None if state is InteractionState.OUT_OF_RANGE else (0.90, 0.85),
                progress=0.65,
                committed_sample=None,
            )
        )
        img = widget.grab().toImage()

        if state is InteractionState.INKING:
            # Verify each of the 4 strokes renders with its exact stroke-order palette color
            sample_points = [
                (0.15, 0.50),
                (0.55, 0.20),
                (0.55, 0.50),
                (0.55, 0.80),
            ]
            rendered_rgbs: list[tuple[int, int, int]] = []
            for idx, (nx, ny) in enumerate(sample_points):
                pos = widget.roi_point_to_widget_pos(nx, ny)
                assert pos is not None
                color = img.pixelColor(pos[0], pos[1])
                rgb = (color.red(), color.green(), color.blue())
                assert rgb == stroke_color_rgb(idx)
                rendered_rgbs.append(rgb)
            assert len(set(rendered_rgbs)) == 4

    qt_app.processEvents()


def test_camera_view_renders_dwell_buttons_progress_and_feedback_banner(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.ui.dwell_buttons import DwellButtonId, DwellButtonState, default_dwell_buttons

    roi = ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85)
    widget = CameraViewWidget(roi)
    widget.resize(1000, 600)

    frame = QImage(640, 480, QImage.Format.Format_RGB888)
    frame.fill(0)
    widget.set_frame(frame)

    regions = default_dwell_buttons()
    widget.set_dwell_button_state(
        DwellButtonState(
            regions=regions,
            hovered_id=DwellButtonId.UNDO,
            progress=0.6,
            suppress_ink=True,
        )
    )
    widget.set_feedback_banner("Đã sao chép!")
    widget.grab()

    video_rect = widget.video_rect()
    roi_rect = widget.active_roi_rect()
    undo_rect = widget.dwell_button_widget_rect(DwellButtonId.UNDO)
    assert video_rect is not None
    assert roi_rect is not None
    assert undo_rect is not None
    assert roi_rect.x <= undo_rect.x < undo_rect.right <= roi_rect.right
    assert video_rect.y <= undo_rect.y < undo_rect.bottom <= roi_rect.y
    assert widget.feedback_banner == "Đã sao chép!"
    qt_app.processEvents()


def test_main_window_output_text_buffer_append_backspace_clear_and_clipboard_copy(
    qt_app: QCoreApplication,
) -> None:
    from PyQt6.QtWidgets import QApplication

    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        auto_start=False,
    )
    observed_texts: list[str] = []
    window.text_changed.connect(observed_texts.append)

    window.append_character("A")
    window.append_character("9")
    window.append_character("X")
    assert window.output_text == "A9X"
    assert window.lab_lookup_panel.query_display_label.text() == "A9X"

    assert window.backspace_character() is True
    assert window.output_text == "A9"
    assert window.lab_lookup_panel.query_display_label.text() == "A9"

    copied = window.copy_text_to_clipboard()
    clipboard = QApplication.clipboard()
    assert clipboard is not None
    assert copied == "A9"
    assert clipboard.text() == "A9"
    assert "Đã sao chép!" in window.feedback_message
    assert "Đã sao chép!" in window.camera_view.feedback_banner

    window.clear_output_text()
    assert window.output_text == ""
    assert window.lab_lookup_panel.query_display_label.text() == "Viết trong khung..."
    assert observed_texts == ["A", "A9", "A9X", "A9", ""]

    # Copying an empty buffer reports empty feedback without overwriting clipboard
    assert window.copy_text_to_clipboard() == ""
    assert clipboard.text() == "A9"
    assert "trống" in window.feedback_message.lower()

    window.close()
    qt_app.processEvents()


def test_main_window_touchless_dwell_buttons_undo_backspace_clear_all_and_suppress_ink(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.core.tracking import TrackingResult
    from airwriting.interaction.m1_dwell import M1DwellMechanism
    from airwriting.interaction.state_machine import InteractionSnapshot
    from airwriting.ui.dwell_buttons import DwellButtonController, DwellButtonId

    class SpyMechanism:
        def __init__(self, inner: M1DwellMechanism) -> None:
            self._inner = inner
            self.suppress_ink_calls: list[bool] = []

        @property
        def name(self) -> str:
            return self._inner.name

        def update(
            self,
            tracking: TrackingResult,
            *,
            timestamp_s: float,
            suppress_ink: bool = False,
        ) -> InteractionSnapshot:
            self.suppress_ink_calls.append(suppress_ink)
            return self._inner.update(
                tracking,
                timestamp_s=timestamp_s,
                suppress_ink=suppress_ink,
            )

        def undo_last_stroke(self) -> bool:
            return self._inner.undo_last_stroke()

        def clear(self) -> None:
            self._inner.clear()

        def reset(self) -> None:
            self._inner.reset()

    def _track(x: float, y: float, ts: float) -> TrackingResult:
        return TrackingResult(
            state=TrackingState.HOVER,
            handedness=Handedness.RIGHT,
            raw_frame_point=(x, y),
            frame_point=(x, y),
            roi_point=(x, y),
            landmarks=None,
            timestamp=ts,
        )

    config = load_config(
        overrides={"m1_dwell": {"dwell_start_s": 0.2, "dwell_end_s": 0.2, "commit_timeout_s": 5.0}}
    )
    spy = SpyMechanism(M1DwellMechanism(config))
    controller = DwellButtonController(dwell_duration_s=0.5)
    window = MainWindow(
        config,
        interaction_mechanism=spy,
        dwell_button_controller=controller,
        auto_start=False,
    )
    actions: list[str] = []
    window.dwell_action_triggered.connect(actions.append)
    window.append_character("ETH9")

    # Draw 2 strokes in the lower writing region (y >= 0.40)
    window.process_tracking_result(_track(0.20, 0.40, 0.00))
    window.process_tracking_result(_track(0.20, 0.40, 0.20))
    window.process_tracking_result(_track(0.50, 0.40, 0.30))
    snap = window.process_tracking_result(_track(0.50, 0.40, 0.50))
    assert snap is not None and len(snap.completed_strokes) == 1

    window.process_tracking_result(_track(0.20, 0.70, 0.60))
    window.process_tracking_result(_track(0.20, 0.70, 0.80))
    window.process_tracking_result(_track(0.50, 0.70, 0.90))
    snap = window.process_tracking_result(_track(0.50, 0.70, 1.10))
    assert snap is not None and len(snap.completed_strokes) == 2

    def _btn_center(index: int) -> tuple[float, float]:
        btn = controller.regions[index]
        return ((btn.x_min + btn.x_max) / 2.0, (btn.y_min + btn.y_max) / 2.0)

    # Dwell on Undo button (0.5s) -> suppress_ink=True forwarded, deletes only stroke #2
    ux, uy = _btn_center(0)
    spy.suppress_ink_calls.clear()
    window.process_tracking_result(_track(ux, uy, 1.20))
    snap = window.process_tracking_result(_track(ux, uy, 1.70))
    assert spy.suppress_ink_calls == [True, True]
    assert snap is not None
    assert len(snap.completed_strokes) == 1
    assert snap.active_stroke == ()

    # Dwell on context-smart Backspace while stroke #1 is on canvas -> clears stroke, keeps "ETH9"
    bx, by = _btn_center(1)
    window.process_tracking_result(_track(bx, by, 2.00))
    snap = window.process_tracking_result(_track(bx, by, 2.50))
    assert snap is not None
    assert snap.completed_strokes == ()
    assert snap.active_stroke == ()
    assert window.output_text == "ETH9"

    # Exit top strip, then dwell on Backspace again when canvas is empty -> deletes '9' ("ETH")
    window.process_tracking_result(_track(0.50, 0.50, 2.70))
    window.process_tracking_result(_track(bx, by, 2.80))
    window.process_tracking_result(_track(bx, by, 3.30))
    assert window.output_text == "ETH"
    assert window.lab_lookup_panel.query_display_label.text() == "ETH"

    # Draw a new stroke, then dwell on Clear All ('Xóa mã') -> wipes both strokes AND text
    window.process_tracking_result(_track(0.20, 0.50, 3.50))
    window.process_tracking_result(_track(0.20, 0.50, 3.70))
    window.process_tracking_result(_track(0.50, 0.50, 3.80))
    snap = window.process_tracking_result(_track(0.50, 0.50, 4.00))
    assert snap is not None and len(snap.completed_strokes) == 1

    kx, ky = _btn_center(2)
    window.process_tracking_result(_track(kx, ky, 4.20))
    snap = window.process_tracking_result(_track(kx, ky, 4.70))
    assert snap is not None
    assert snap.completed_strokes == ()
    assert snap.active_stroke == ()
    assert window.output_text == ""
    assert window.lab_lookup_panel.current_query == ""
    assert actions == [
        DwellButtonId.UNDO,
        DwellButtonId.BACKSPACE,
        DwellButtonId.BACKSPACE,
        DwellButtonId.CLEAR_ALL,
    ]

    # Hidden keyboard / method fallback also undoes and clears strokes cleanly
    window.process_tracking_result(_track(0.20, 0.50, 5.00))
    window.process_tracking_result(_track(0.20, 0.50, 5.20))
    window.process_tracking_result(_track(0.50, 0.50, 5.30))
    snap = window.process_tracking_result(_track(0.50, 0.50, 5.50))
    assert snap is not None and len(snap.completed_strokes) == 1

    assert window.undo_last_stroke() is True
    assert window.interaction_snapshot is not None
    assert window.interaction_snapshot.completed_strokes == ()

    window.process_tracking_result(_track(0.20, 0.60, 5.70))
    window.process_tracking_result(_track(0.20, 0.60, 5.90))
    window.process_tracking_result(_track(0.50, 0.60, 6.00))
    window.clear_canvas()
    assert window.interaction_snapshot is not None
    assert window.interaction_snapshot.completed_strokes == ()
    assert window.interaction_snapshot.active_stroke == ()

    window.close()
    qt_app.processEvents()


def test_main_window_hot_switches_m1_m2_m3_updates_guide_and_resets_canvas(
    qt_app: QCoreApplication,
) -> None:
    from PyQt6.QtTest import QTest

    from airwriting.interaction.m1_dwell import M1DwellMechanism
    from airwriting.interaction.m2_gesture import M2GestureMechanism
    from airwriting.interaction.m3_spacebar import M3SpacebarMechanism
    from airwriting.ui.threshold_panel import DemoMechanismId

    window = MainWindow(load_config(), auto_start=False)
    window.show()
    qt_app.processEvents()

    # Default mechanism starts on touchless M2 Pinch-to-Ink for gloved lab users
    assert window.active_mechanism_id is DemoMechanismId.M2
    assert isinstance(window.interaction_mechanism, M2GestureMechanism)
    assert "ngưng" in window.instruction_body_label.text().lower()
    assert "5 ngón" in window.instruction_body_label.text()
    assert window.camera_view._show_hand_pose_badge is True

    # Open Data Collector so M1/M2/M3 selector is visible for evaluation/collection switching
    window.collector_mode_button.click()
    qt_app.processEvents()
    assert window._mechanism_selector_widget.isVisible() is True

    # Switch to M3 via button click -> hides M2 pose badge & accepts Spacebar/Enter
    seen_mechanisms: list[DemoMechanismId] = []
    window.mechanism_changed.connect(seen_mechanisms.append)

    window.m3_button.click()
    assert window.active_mechanism_id is DemoMechanismId.M3
    assert isinstance(window.interaction_mechanism, M3SpacebarMechanism)
    assert window.camera_view._show_hand_pose_badge is False
    assert "Space" in window.instruction_body_label.text()

    # Seed an active ROI hover frame first so Space press is eligible, then record a stroke
    window._on_tracking_ready(_tracking_result(0.9, (0.3, 0.4)))
    QTest.keyPress(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(1.0, (0.3, 0.4)))
    window._on_tracking_ready(_tracking_result(1.1, (0.5, 0.5)))
    QTest.keyRelease(window, Qt.Key.Key_Space)
    window._on_tracking_ready(_tracking_result(1.2, (0.5, 0.5)))
    assert window.interaction_snapshot is not None
    assert len(window.interaction_snapshot.completed_strokes) == 1

    # Switch to M1 via button click -> clears strokes, swaps mechanism & updates guide
    window.m1_button.click()
    assert window.active_mechanism_id is DemoMechanismId.M1
    assert isinstance(window.interaction_mechanism, M1DwellMechanism)
    assert window.m1_button.text() == "M1 Giữ"
    assert window.m1_button.text() in window.mechanism_badge_label.text()
    assert window.camera_view._show_hand_pose_badge is False
    assert window.interaction_snapshot is None
    assert window.camera_view.interaction_snapshot is None
    assert "0.45s" in window.instruction_body_label.text()

    # Simulate widescreen frame ready so aspect_ratio propagates into M2 when switched
    wide_frame = QImage(1280, 720, QImage.Format.Format_RGB888)
    wide_frame.fill(0)
    window._on_frame_ready(wide_frame, 30.0)

    # Start an M1 dwell stroke, then hot-switch to M2 -> old dwell/strokes wiped cleanly
    window._on_tracking_ready(_tracking_result(2.0, (0.3, 0.4)))
    window._on_tracking_ready(_tracking_result(2.5, (0.3, 0.4)))
    window._on_tracking_ready(_tracking_result(2.6, (0.6, 0.4)))
    assert window.interaction_snapshot is not None
    assert len(window.interaction_snapshot.active_stroke) >= 2

    window.m2_button.click()
    assert window.active_mechanism_id is DemoMechanismId.M2
    assert isinstance(window.interaction_mechanism, M2GestureMechanism)
    assert window.camera_view._show_hand_pose_badge is True
    assert abs(window.interaction_mechanism.aspect_ratio - (16.0 / 9.0)) < 1e-9
    assert window.interaction_snapshot is None
    assert "ngưng" in window.instruction_body_label.text().lower()
    assert "5 ngón" in window.instruction_body_label.text()
    assert seen_mechanisms == [DemoMechanismId.M3, DemoMechanismId.M1, DemoMechanismId.M2]

    window.close()
    qt_app.processEvents()


def test_main_window_threshold_panel_updates_live_saves_and_resets(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from airwriting.interaction.m1_dwell import M1DwellMechanism
    from airwriting.ui.threshold_panel import DemoMechanismId

    save_target = tmp_path / "demo_tuned.json"
    source = RepeatingFrameSource(open_ok=True)
    detector = ControllableHandDetector()

    window = MainWindow(
        load_config(),
        frame_source_factory=lambda: source,
        hand_detector_factory=lambda: detector,
        config_save_path=save_target,
        auto_start=True,
    )
    window.show()
    qt_app.processEvents()

    try:
        assert window._tracker is not None

        # Facilitator drawer & threshold panel start hidden, then expand and collapse cleanly
        assert window.is_facilitator_drawer_open is False
        window.facilitator_drawer_button.click()
        qt_app.processEvents()
        assert window.is_facilitator_drawer_open is True

        assert window.settings_toggle_button.isChecked() is False
        assert window.threshold_panel.isVisible() is False
        window.settings_toggle_button.click()
        qt_app.processEvents()
        assert window.threshold_panel.isVisible() is True

        # Tune thresholds live while M1 is active -> updates config, mechanism, and One Euro
        window.select_mechanism(DemoMechanismId.M1)
        tuned_events = []
        window.config_changed.connect(tuned_events.append)

        panel = window.threshold_panel
        panel.dwell_start_spin.setValue(0.30)
        panel.m1_timeout_spin.setValue(0.80)
        panel.m2_debounce_spin.setValue(0.24)
        panel.one_euro_enabled_check.setChecked(False)
        panel.one_euro_min_cutoff_spin.setValue(2.00)
        panel.one_euro_beta_spin.setValue(0.25)

        assert len(tuned_events) == 6
        assert abs(window.config.m1_dwell.dwell_start_s - 0.30) < 1e-9
        assert abs(window.config.m1_dwell.commit_timeout_s - 0.80) < 1e-9
        assert abs(window.config.m2_gesture.debounce_s - 0.24) < 1e-9
        assert window.config.one_euro.enabled is False
        assert abs(window.config.one_euro.min_cutoff - 2.00) < 1e-9
        assert abs(window.config.one_euro.beta - 0.25) < 1e-9

        assert isinstance(window.interaction_mechanism, M1DwellMechanism)
        assert abs(window.interaction_mechanism.dwell_config.dwell_start_s - 0.30) < 1e-9
        assert abs(window.interaction_mechanism.dwell_config.commit_timeout_s - 0.80) < 1e-9

        # Switch button -> M2 inherits the live tuned debounce config (0.24s)
        window.select_mechanism(DemoMechanismId.M2)
        assert abs(window._pose_debouncer.debounce_s - 0.24) < 1e-9
        assert window._tracker._filter.config.enabled is False

        # Save button persists tuned config to isolated save_target cleanly
        panel.save_button.click()
        assert save_target.is_file()
        reloaded = load_config(path=save_target)
        assert reloaded == window.config

        # Reset button restores defaults across config, active mechanism, tracker, & spinboxes
        defaults = load_config()
        panel.reset_button.click()
        assert window.config == defaults
        assert abs(panel.dwell_start_spin.value() - defaults.m1_dwell.dwell_start_s) < 1e-9
        assert abs(panel.m2_debounce_spin.value() - defaults.m2_gesture.debounce_s) < 1e-9
        assert panel.one_euro_enabled_check.isChecked() is defaults.one_euro.enabled
        assert window._tracker._filter.config == defaults.one_euro

        # Verify M1 guide updates live with tuned numbers and spinbox Enter does not hijack M3
        window.select_mechanism(DemoMechanismId.M1)
        panel.dwell_start_spin.setValue(0.32)
        assert "0.32s" in window.instruction_body_label.text()
        assert "0.32s" in window.compact_hint_label.text()

        window.select_mechanism(DemoMechanismId.M3)
        window._on_tracking_ready(_tracking_result(5.0, (0.3, 0.4)))
        spin_edit = panel.dwell_start_spin.lineEdit()
        assert spin_edit is not None
        spin_edit.setFocus()
        qt_app.processEvents()
        QTest.keyPress(spin_edit, Qt.Key.Key_Return)
        assert window._interaction_mechanism is not None
        assert window.interaction_snapshot is not None
    finally:
        window.close()
        qt_app.processEvents()


def test_data_collector_widget_preview_save_retry_and_stage_break(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from airwriting.config import CharacterSetConfig
    from airwriting.core.trajectory import (
        CharacterSample,
        Stroke,
        TrajectoryPoint,
        load_sample,
        validate_sample,
    )
    from airwriting.ui.data_collector import DataCollectorWidget

    base = load_config()
    small_cfg = replace(
        base,
        characters=CharacterSetConfig(expected_strokes_map={"2": 1, "C": 1, "4": 2, "A": 3}),
        experiment=replace(base.experiment, evaluation_characters=("2", "C", "4", "A")),
    )
    widget = DataCollectorWidget(small_cfg, output_dir=tmp_path, samples_per_char=2)
    widget.resize(340, 560)
    widget.show()

    widget.writer_id_input.setText("W01")
    widget.start_session_button.click()
    assert widget.session is not None
    assert widget.target_char_label.text() == "2"
    assert "1/2" in widget.char_progress_label.text()
    assert "0/8" in widget.total_progress_label.text()

    sample = CharacterSample(
        label="0",
        writer_id="live",
        mechanism="M3_spacebar",
        roi_size=(640, 480),
        strokes=(
            Stroke(
                points=(
                    TrajectoryPoint(x=0.2, y=0.3, t=0.0),
                    TrajectoryPoint(x=0.8, y=0.7, t=0.3),
                )
            ),
        ),
    )

    # Preview renders offscreen and Retry discards without advancing progress
    discarded: list[bool] = []
    widget.sample_discarded.connect(lambda: discarded.append(True))
    widget.set_pending_sample(sample)
    widget.preview_widget.grab()
    assert widget.has_pending_sample is True
    assert widget.save_button.isEnabled() is True
    assert widget.retry_button.isEnabled() is True

    widget.retry_button.click()
    assert widget.has_pending_sample is False
    assert widget.session.completed_count == 0
    assert discarded == [True]

    # Save 4 samples (Stage 1 of 8) -> validates JSON and shows mid-session rest banner
    saved_paths: list[str] = []
    breaks: list[tuple[int, int]] = []
    widget.sample_saved.connect(saved_paths.append)
    widget.break_prompted.connect(lambda done, total: breaks.append((done, total)))

    for _ in range(4):
        widget.set_pending_sample(sample)
        widget.save_button.click()

    assert len(saved_paths) == 4
    first_loaded = load_sample(saved_paths[0], config=small_cfg)
    validate_sample(first_loaded, config=small_cfg)
    assert first_loaded.writer_id == "W01"
    assert first_loaded.label == "2"

    assert widget.is_break_visible is True
    assert breaks == [(4, 8)]

    widget.resume_after_break_button.click()
    assert widget.is_break_visible is False
    assert widget.target_char_label.text() == "4"

    widget.close()
    qt_app.processEvents()


def test_main_window_data_collector_mode_switch_commit_routing_and_shortcuts(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from airwriting.core.trajectory import load_sample, validate_sample
    from airwriting.ui.main_window import AppMode

    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        collection_output_dir=tmp_path,
        auto_start=False,
    )
    modes: list[AppMode] = []
    window.app_mode_changed.connect(modes.append)

    assert window.app_mode is AppMode.DEMO
    window.collector_mode_button.click()
    assert window.app_mode is AppMode.DATA_COLLECTOR
    assert modes == [AppMode.DATA_COLLECTOR]

    collector = window.data_collector_widget
    collector.start_session("W09")
    assert collector.session is not None
    expected_label = collector.session.current_task.label if collector.session.current_task else ""

    # Seed hover tracking first so M3 Spacebar marks tracking valid before pressing Space
    window.process_tracking_result(_tracking_result(0.05, (0.25, 0.30)))
    QTest.keyPress(window, Qt.Key.Key_Space)
    window.process_tracking_result(_tracking_result(0.10, (0.25, 0.30)))
    window.process_tracking_result(_tracking_result(0.30, (0.75, 0.70)))
    QTest.keyRelease(window, Qt.Key.Key_Space)
    window.process_tracking_result(_tracking_result(0.40, (0.75, 0.70)))
    QTest.keyPress(window, Qt.Key.Key_Return)
    window.process_tracking_result(_tracking_result(0.50, (0.75, 0.70)))

    assert collector.has_pending_sample is True

    # Press 'R' to discard and rewrite
    QTest.keyPress(window, Qt.Key.Key_R)
    assert collector.has_pending_sample is False
    assert collector.session.completed_count == 0

    # Commit again and press Enter to persist validated JSON
    window.process_tracking_result(_tracking_result(1.05, (0.25, 0.30)))
    QTest.keyPress(window, Qt.Key.Key_Space)
    window.process_tracking_result(_tracking_result(1.10, (0.25, 0.30)))
    window.process_tracking_result(_tracking_result(1.30, (0.75, 0.70)))
    QTest.keyRelease(window, Qt.Key.Key_Space)
    window.process_tracking_result(_tracking_result(1.40, (0.75, 0.70)))
    QTest.keyPress(window, Qt.Key.Key_Return)
    window.process_tracking_result(_tracking_result(1.50, (0.75, 0.70)))

    assert collector.has_pending_sample is True
    saved_files: list[str] = []
    collector.sample_saved.connect(saved_files.append)
    QTest.keyPress(window, Qt.Key.Key_Return)

    assert len(saved_files) == 1
    assert collector.has_pending_sample is False
    assert collector.session.completed_count == 1
    loaded = load_sample(saved_files[0], config=config)
    validate_sample(loaded, config=config)
    assert loaded.writer_id == "W09"
    assert loaded.label == expected_label

    window.demo_mode_button.click()
    assert window.app_mode is AppMode.DEMO

    window.close()
    qt_app.processEvents()


def test_prediction_panel_warning_threshold_and_selection_signals(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.recognition.base import Prediction
    from airwriting.ui.prediction_panel import PredictionPanel

    panel = PredictionPanel(confidence_threshold=0.7)
    chosen: list[str] = []
    panel.candidate_selected.connect(chosen.append)

    # High confidence (92% >= 70%) -> no warning banner
    panel.set_predictions(
        [Prediction("A", 92.0), Prediction("4", 5.0), Prediction("H", 3.0)],
        selected_index=0,
    )
    assert panel.is_low_confidence is False
    assert panel.is_warning_visible is False
    assert "A" in panel.candidate_buttons[0].text()
    assert "92%" in panel.candidate_buttons[0].text()

    # Low confidence (58% < 70%) -> warning visible & Top-2/Top-3 highlighted
    panel.set_predictions(
        [Prediction("0", 58.0), Prediction("O", 29.0), Prediction("Q", 13.0)],
        selected_index=0,
    )
    assert panel.is_low_confidence is True
    assert panel.is_warning_visible is True

    panel.candidate_buttons[1].click()
    assert panel.selected_index == 1
    assert chosen == ["O"]

    assert panel.handle_shortcut_key(Qt.Key.Key_3) is True
    assert panel.selected_index == 2
    assert chosen == ["O", "Q"]

    panel.close()
    qt_app.processEvents()


def test_main_window_live_recognition_top3_replacement_dwell_and_model_swap(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.core.trajectory import CharacterSample
    from airwriting.recognition.base import Prediction, Recognizer
    from airwriting.ui.dwell_buttons import TOP3_DWELL_Y_MAX, TOP3_DWELL_Y_MIN

    class FakeRecognizer:
        def __init__(self, responses: list[list[Prediction]]) -> None:
            self._responses = list(responses)
            self.calls = 0

        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            self.calls += 1
            return self._responses[min(self.calls - 1, len(self._responses) - 1)][:k]

    fake = FakeRecognizer(
        [
            [Prediction("A", 92.0), Prediction("4", 5.0), Prediction("H", 3.0)],
            [Prediction("0", 58.0), Prediction("O", 29.0), Prediction("Q", 13.0)],
        ]
    )
    assert isinstance(fake, Recognizer)

    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        recognizer=fake,
        auto_start=False,
    )
    emitted_preds: list[list[Prediction]] = []
    window.predictions_ready.connect(emitted_preds.append)

    def _commit_one_stroke(t0: float) -> None:
        window.process_tracking_result(_tracking_result(t0, (0.25, 0.30)))
        QTest.keyPress(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(t0 + 0.05, (0.25, 0.30)))
        window.process_tracking_result(_tracking_result(t0 + 0.25, (0.75, 0.65)))
        QTest.keyRelease(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(t0 + 0.35, (0.75, 0.65)))
        QTest.keyPress(window, Qt.Key.Key_Return)
        window.process_tracking_result(_tracking_result(t0 + 0.45, (0.75, 0.65)))

    # Commit #1: confidence = 92% -> auto-appends "A", no low-confidence warning
    _commit_one_stroke(0.0)
    assert window.output_text == "A"
    assert window.is_low_confidence is False
    assert window.low_confidence_banner.isHidden() is True
    assert len(emitted_preds) == 1

    # Commit #2: confidence = 58% -> appends "0", shows banner, Top-2 replaces "0" -> "O"
    _commit_one_stroke(1.0)
    assert window.output_text == "A0"
    assert window.is_low_confidence is True
    assert window.low_confidence_banner.isHidden() is False

    assert window.select_prediction_rank(1) is True
    assert window.output_text == "AO"
    assert window.selected_prediction_index == 1

    # Key '3' replaces ONLY the last character -> "AQ"
    QTest.keyPress(window, Qt.Key.Key_3)
    assert window.output_text == "AQ"
    assert window.selected_prediction_index == 2

    # Touchless Dwell (~0.5s) on Top-2 card in bottom ROI strip replaces "AQ" -> "AO"
    # while suppress_ink=True blocks stray ink even when Space is held down
    mid_y = (TOP3_DWELL_Y_MIN + TOP3_DWELL_Y_MAX) / 2.0
    QTest.keyPress(window, Qt.Key.Key_Space)
    window.process_tracking_result(_tracking_result(2.00, (0.50, mid_y)))
    snap = window.process_tracking_result(_tracking_result(2.50, (0.50, mid_y)))
    QTest.keyRelease(window, Qt.Key.Key_Space)
    assert window.output_text == "AO"
    assert snap is not None and snap.active_stroke == ()

    # Starting to ink a new character clears Top-3 dwell so bottom ROI does not clip strokes
    window.process_tracking_result(_tracking_result(2.60, (0.30, 0.40)))
    QTest.keyPress(window, Qt.Key.Key_Space)
    inking = window.process_tracking_result(_tracking_result(2.65, (0.30, 0.40)))
    assert inking is not None and inking.state is InteractionState.INKING
    assert window.top3_dwell_controller.is_active is False
    QTest.keyRelease(window, Qt.Key.Key_Space)
    window.clear_canvas()

    # After Backspace, Top-3 replacement is invalidated (cannot alter earlier "A")
    assert window.backspace_character() is True
    assert window.output_text == "A"
    assert window.low_confidence_banner.isHidden() is True
    assert window.select_prediction_rank(1) is False
    assert window.output_text == "A"

    # Model hot-swap via config.recognition.active_model without changing UI code
    created_models: list[str] = []

    def _factory(cfg: AppConfig) -> Recognizer:
        created_models.append(cfg.recognition.active_model)
        return FakeRecognizer([[Prediction("X", 95.0), Prediction("K", 3.0), Prediction("Y", 2.0)]])

    swap_window = MainWindow(config, recognizer_factory=_factory, auto_start=False)
    assert swap_window.recognizer is not None
    assert created_models == ["mobilenet_v3"]

    swap_window.apply_config(load_config(overrides={"recognition": {"active_model": "dollar_p"}}))
    assert swap_window.recognizer is not None
    assert created_models == ["mobilenet_v3", "dollar_p"]

    window.close()
    swap_window.close()
    qt_app.processEvents()


def test_main_window_xai_panel_updates_on_commit_and_top3_selection(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.core.trajectory import CharacterSample
    from airwriting.recognition.base import Prediction
    from airwriting.ui.dwell_buttons import TOP3_DWELL_Y_MAX, TOP3_DWELL_Y_MIN

    class FakeRecognizer:
        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample
            return [Prediction("0", 58.0), Prediction("O", 29.0), Prediction("Q", 13.0)][:k]

    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        recognizer=FakeRecognizer(),
        auto_start=False,
    )
    # Show at default window size (1200x760) to verify progressive disclosure & zero overlap
    window.show()
    qt_app.processEvents()

    try:
        central = window.centralWidget()
        assert central is not None
        # XAI panel starts expanded in Demo Mode sidebar and never obscures CameraViewWidget
        assert not window.xai_panel.isHidden()
        assert window.xai_panel.is_expanded is True
        cam_rect = window.camera_view.geometry()
        xai_origin = window.xai_panel.mapTo(central, window.xai_panel.rect().topLeft())
        assert xai_origin.x() >= cam_rect.right()
        # Compact square canvas (160x160) never compresses over its own legend chips
        assert window.xai_panel.canvas.height() == 160
        assert window.xai_panel.height() >= window.xai_panel.minimumSizeHint().height()

        assert window.xai_panel.user_sample is None
        assert window.xai_panel.reference_label is None

        # User can manually collapse; a subsequent low-confidence commit (58%) auto-expands it
        window.xai_panel.toggle_button.click()
        assert window.xai_panel.is_expanded is False
        window.process_tracking_result(_tracking_result(0.0, (0.25, 0.30)))
        QTest.keyPress(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(0.05, (0.25, 0.30)))
        window.process_tracking_result(_tracking_result(0.25, (0.75, 0.65)))
        QTest.keyRelease(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(0.35, (0.75, 0.65)))
        QTest.keyPress(window, Qt.Key.Key_Return)
        window.process_tracking_result(_tracking_result(0.45, (0.75, 0.65)))

        assert window.xai_panel.is_expanded is True
        committed_user_sample = window.xai_panel.user_sample
        assert committed_user_sample is not None
        assert window.xai_panel.reference_label == "0"
        assert window.xai_panel.reference_template is not None
        assert window.xai_panel.reference_template.label == "0"

        # Selecting Top-2 ("O") updates background reference while keeping committed_user_sample
        assert window.select_prediction_rank(1) is True
        assert window.xai_panel.user_sample == committed_user_sample
        assert window.xai_panel.reference_label == "O"
        assert window.xai_panel.reference_template is not None
        assert window.xai_panel.reference_template.label == "O"

        # Shortcut key '3' switches reference to Top-3 ("Q")
        QTest.keyPress(window, Qt.Key.Key_3)
        assert window.xai_panel.user_sample == committed_user_sample
        assert window.xai_panel.reference_label == "Q"

        # Touchless Dwell on Top-2 switches reference back to "O"
        mid_y = (TOP3_DWELL_Y_MIN + TOP3_DWELL_Y_MAX) / 2.0
        window.process_tracking_result(_tracking_result(1.00, (0.50, mid_y)))
        window.process_tracking_result(_tracking_result(1.50, (0.50, mid_y)))
        assert window.xai_panel.user_sample == committed_user_sample
        assert window.xai_panel.reference_label == "O"

        # Switching to DATA_COLLECTOR hides the Demo Mode XAI panel
        window.collector_mode_button.click()
        qt_app.processEvents()
        assert window.xai_panel.isVisible() is False
    finally:
        window.close()
        qt_app.processEvents()


def test_lab_lookup_panel_prefix_autocomplete_match_and_not_found(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.ui.lab_lookup import LabCatalog, LabLookupPanel

    catalog = LabCatalog.from_json()
    panel = LabLookupPanel(catalog)
    panel.show()
    qt_app.processEvents()

    try:
        selected_codes: list[str] = []
        new_lookup_clicks: list[bool] = []
        panel.suggestion_selected.connect(selected_codes.append)
        panel.new_lookup_requested.connect(lambda: new_lookup_clicks.append(True))

        # Idle state
        assert panel.current_query == ""
        assert panel.suggestions == ()
        assert panel.matched_record is None
        assert panel.is_not_found is False
        assert panel.result_card.isVisible() is False
        assert panel.not_found_label.isVisible() is False

        # 1-char prefix 'A' -> up to 3 suggestions shown, clicking emits selected catalog code
        panel.set_query("A")
        assert 1 <= len(panel.suggestions) <= 3
        assert panel.suggestion_buttons[0].isVisible() is True
        assert "ACE99" in panel.suggestion_buttons[0].text()
        panel.set_dwell_progress("lab_sug_0", 0.5)
        assert "50%" in panel.suggestion_buttons[0].text()
        panel.set_dwell_progress(None, 0.0)
        assert "50%" not in panel.suggestion_buttons[0].text()
        panel.suggestion_buttons[0].click()
        assert selected_codes == ["ACE99"]

        # 2-char prefix 'AC' -> narrows suggestions
        panel.set_query("AC")
        assert all(rec.code.startswith("AC") for rec in panel.suggestions)
        assert [rec.code for rec in panel.suggestions] == ["ACE99", "ACN99"]
        assert panel.suggestion_buttons[2].isVisible() is False

        # Valid code -> opens Result Card with name, category, location, safety_note
        matched = panel.set_query("ACE99")
        assert matched is not None
        assert panel.matched_record == matched
        assert panel.is_not_found is False
        assert panel.result_card.isVisible() is True
        assert panel.not_found_label.isVisible() is False
        assert "ACE99" in panel.result_code_label.text()
        assert matched.name in panel.result_name_label.text()
        assert matched.category in panel.result_category_label.text()
        assert matched.location in panel.result_location_label.text()
        assert matched.safety_note in panel.result_safety_label.text()
        assert "NGUY HIỂM" in panel.result_hazard_badge.text()
        assert matched.ppe_required in panel.result_ppe_label.text()
        assert matched.quick_sop in panel.result_sop_label.text()
        assert panel.new_lookup_button.isVisible() is True

        # Unknown code -> calm Vietnamese notice + 'Tra mã mới' button
        missing = panel.set_query("ZZZZ")
        assert missing is None
        assert panel.matched_record is None
        assert panel.is_not_found is True
        assert panel.result_card.isVisible() is False
        assert panel.not_found_label.isVisible() is True
        assert "Không có trong danh mục" in panel.not_found_label.text()
        assert panel.new_lookup_button.isVisible() is True

        panel.new_lookup_button.click()
        assert new_lookup_clicks == [True]
    finally:
        panel.close()
        qt_app.processEvents()


def test_main_window_lab_lookup_autocomplete_dwell_result_and_mode_isolation(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.core.trajectory import CharacterSample
    from airwriting.recognition.base import Prediction
    from airwriting.ui.lab_lookup import LAB_NEW_LOOKUP_BUTTON_ID, LabCatalog

    class SequenceRecognizer:
        def __init__(self, responses: list[list[Prediction]]) -> None:
            self._responses = list(responses)
            self._idx = 0

        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample
            resp = self._responses[min(self._idx, len(self._responses) - 1)]
            self._idx += 1
            return resp[:k]

    recognizer = SequenceRecognizer(
        [
            [Prediction("A", 95.0), Prediction("4", 3.0), Prediction("H", 2.0)],
            [Prediction("C", 94.0), Prediction("G", 4.0), Prediction("O", 2.0)],
            [Prediction("H", 95.0), Prediction("M", 3.0), Prediction("N", 2.0)],
            [Prediction("2", 94.0), Prediction("Z", 4.0), Prediction("7", 2.0)],
            [Prediction("O", 92.0), Prediction("0", 5.0), Prediction("Q", 3.0)],
            [Prediction("9", 55.0), Prediction("2", 35.0), Prediction("Z", 10.0)],
        ]
    )

    config = load_config()
    catalog = LabCatalog.from_json()
    window = MainWindow(
        config,
        frame_source_factory=lambda: RepeatingFrameSource(open_ok=True),
        interaction_mechanism=M3SpacebarMechanism(config),
        recognizer=recognizer,
        lab_catalog=catalog,
        auto_start=False,
    )
    window.show()
    qt_app.processEvents()

    def _commit_one_stroke(t0: float) -> None:
        window.process_tracking_result(_tracking_result(t0, (0.25, 0.30)))
        QTest.keyPress(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(t0 + 0.05, (0.25, 0.30)))
        window.process_tracking_result(_tracking_result(t0 + 0.25, (0.65, 0.65)))
        QTest.keyRelease(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(t0 + 0.35, (0.65, 0.65)))
        QTest.keyPress(window, Qt.Key.Key_Return)
        window.process_tracking_result(_tracking_result(t0 + 0.45, (0.65, 0.65)))

    try:
        central = window.centralWidget()
        assert central is not None
        assert not window.lab_lookup_panel.isHidden()
        cam_rect = window.camera_view.geometry()
        panel_origin = window.lab_lookup_panel.mapTo(
            central, window.lab_lookup_panel.rect().topLeft()
        )
        assert panel_origin.x() >= cam_rect.right()

        # 1. Commit 'A' then 'C' -> Autocomplete filters to prefix 'AC'
        _commit_one_stroke(0.0)
        assert window.output_text == "A"
        assert len(window.lab_lookup_panel.suggestions) == 3
        assert window.lab_dwell_controller.is_active is True

        _commit_one_stroke(1.0)
        assert window.output_text == "AC"
        assert [rec.code for rec in window.lab_lookup_panel.suggestions] == ["ACE99", "ACN99"]

        # 2. Touchless Dwell (~0.5s) on suggestion #0 ('ACE99') while Space held and even if a
        #    partial stroke exists: clears stroke, suppresses ink on trigger & follow-up frame.
        found_records: list[object] = []
        window.lab_sample_found.connect(found_records.append)

        # Leave an unfinished stroke on canvas before selecting Autocomplete
        window.process_tracking_result(_tracking_result(1.60, (0.25, 0.30)))
        QTest.keyPress(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(1.65, (0.25, 0.30)))
        window.process_tracking_result(_tracking_result(1.75, (0.45, 0.50)))
        QTest.keyRelease(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(1.80, (0.45, 0.50)))
        assert window.interaction_snapshot is not None
        assert len(window.interaction_snapshot.completed_strokes) == 1

        dwell_state = window.camera_view.lab_dwell_state
        assert dwell_state is not None and dwell_state.button_state is not None
        r0 = dwell_state.button_state.regions[0]
        sx, sy = (r0.x_min + r0.x_max) / 2.0, (r0.y_min + r0.y_max) / 2.0
        QTest.keyPress(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(2.00, (sx, sy)))
        snap = window.process_tracking_result(_tracking_result(2.50, (sx, sy)))
        # Follow-up frame while finger still rests inside vanished slot 0 must NOT draw ink!
        follow_up = window.process_tracking_result(_tracking_result(2.55, (sx, sy)))
        QTest.keyRelease(window, Qt.Key.Key_Space)

        assert snap is not None and snap.active_stroke == () and snap.completed_strokes == ()
        assert follow_up is not None and follow_up.active_stroke == ()
        assert window.output_text == "ACE99"
        assert window.lab_lookup_panel.matched_record is not None
        assert window.lab_lookup_panel.matched_record.code == "ACE99"
        assert "Tủ chống cháy F1" in window.lab_lookup_panel.result_location_label.text()
        assert window.lab_dwell_controller.has_new_lookup_button is True
        assert len(found_records) == 1

        # Mechanism hot-switch must NOT spuriously re-emit lab_sample_found
        from airwriting.ui.threshold_panel import DemoMechanismId

        window.select_mechanism(DemoMechanismId.M1)
        window.select_mechanism(DemoMechanismId.M3)
        assert len(found_records) == 1

        # 3. Touchless Dwell (~0.5s) on 'Tra mã mới' resets code & suppresses follow-up stray ink
        nl_state = window.camera_view.lab_dwell_state
        assert nl_state is not None and nl_state.button_state is not None
        nl_region = next(
            r for r in nl_state.button_state.regions if r.button_id == LAB_NEW_LOOKUP_BUTTON_ID
        )
        nx, ny = (
            (nl_region.x_min + nl_region.x_max) / 2.0,
            (nl_region.y_min + nl_region.y_max) / 2.0,
        )
        QTest.keyPress(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(3.00, (nx, ny)))
        window.process_tracking_result(_tracking_result(3.50, (nx, ny)))
        nl_follow_up = window.process_tracking_result(_tracking_result(3.55, (nx, ny)))
        QTest.keyRelease(window, Qt.Key.Key_Space)
        assert nl_follow_up is not None and nl_follow_up.active_stroke == ()
        assert window.output_text == ""
        assert window.lab_lookup_panel.matched_record is None
        assert window.lab_dwell_controller.is_active is False

        # Move pointer back into writing canvas to release post-trigger guard
        window.process_tracking_result(_tracking_result(3.60, (0.30, 0.40)))
        assert window.lab_dwell_controller.needs_update is False

        # 4. Type 4 chars 'H2O9' (not found) -> fix 4th char via Top-2 ('2') -> matches 'H2O2'
        _commit_one_stroke(4.0)
        _commit_one_stroke(5.0)
        _commit_one_stroke(6.0)
        _commit_one_stroke(7.0)
        assert window.output_text == "H2O9"
        assert window.lab_lookup_panel.is_not_found is True
        assert "Không có trong danh mục" in window.lab_lookup_panel.not_found_label.text()

        assert window.select_prediction_rank(1) is True
        assert window.output_text == "H2O2"
        assert window.lab_lookup_panel.is_not_found is False
        assert window.lab_lookup_panel.matched_record is not None
        assert window.lab_lookup_panel.matched_record.code == "H2O2"
        assert len(found_records) == 2

        # 5. Direct overlay rendering & mouse clicks on CameraViewWidget work cleanly
        frame = QImage(640, 480, QImage.Format.Format_RGB888)
        frame.fill(0)
        window.camera_view.set_frame(frame)
        window.camera_view.grab()

        nl_overlay = window.camera_view.lab_dwell_state
        assert nl_overlay is not None and nl_overlay.button_state is not None
        nl_pos = window.camera_view.frame_point_to_widget_pos(nx, ny)
        assert nl_pos is not None
        QTest.mouseClick(window.camera_view, Qt.MouseButton.LeftButton, pos=QPoint(*nl_pos))
        assert window.output_text == ""

        window.append_character("AC")
        window.camera_view.grab()
        s_pos = window.camera_view.frame_point_to_widget_pos(sx, sy)
        assert s_pos is not None
        QTest.mouseClick(window.camera_view, Qt.MouseButton.LeftButton, pos=QPoint(*s_pos))
        assert window.output_text == "ACE99"

        # 6. Camera restart (start_camera) preserves Lab Dwell sync when output_text is non-empty
        window.start_camera()
        assert pump_until(qt_app, lambda: window.fps > 0.0)
        assert window.lab_dwell_controller.is_active is True
        assert window.lab_dwell_controller.has_new_lookup_button is True
        assert window.camera_view.lab_dwell_state is not None
        window.stop_camera()
        qt_app.processEvents()

        # 7. Switching to Data Collector Mode hides Lab panel, clears Dwell, and guards API calls
        window.collector_mode_button.click()
        qt_app.processEvents()
        assert window.lab_lookup_panel.isVisible() is False
        assert window.lab_dwell_controller.is_active is False
        assert window.camera_view.lab_dwell_state is None
        assert window.select_lab_suggestion("ETH96") is None
        assert window.output_text == "ACE99"
        window.start_new_lab_lookup()
        assert window.output_text == "ACE99"

        # Returning to Demo Mode restores Lab Dwell without re-emitting lab_sample_found
        found_before_return = len(found_records)
        window.demo_mode_button.click()
        qt_app.processEvents()
        assert window.lab_dwell_controller.is_active is True
        assert len(found_records) == found_before_return
    finally:
        window.close()
        qt_app.processEvents()


def test_touchless_demo_mode_minimal_chrome_viewport_ratio_and_facilitator_drawer(
    qt_app: QCoreApplication,
) -> None:
    from PyQt6.QtWidgets import QPushButton

    from airwriting.ui.main_window import AppMode
    from airwriting.ui.threshold_panel import DemoMechanismId

    window = MainWindow(load_config(), auto_start=False)
    window.show()
    qt_app.processEvents()

    try:
        assert window.is_facilitator_drawer_open is False

        # Only Facilitator Drawer toggle + XAI collapse toggle are visible in Touchless Demo Mode
        visible_buttons = {btn for btn in window.findChildren(QPushButton) if btn.isVisible()}
        assert visible_buttons == {window.facilitator_drawer_button, window.xai_panel.toggle_button}

        # Camera viewport occupies >= 70% of window width at default 1200x760
        assert window.camera_view.width() / max(1, window.width()) >= 0.70

        # Read-only LabLookupPanel & XAIExplainPanel sit cleanly in sidebar; zero buttons in Lab
        assert window.lab_lookup_panel.touchless_only is True
        assert window.lab_lookup_panel.isVisible() is True
        assert window.xai_panel.isVisible() is True
        assert [
            btn for btn in window.lab_lookup_panel.findChildren(QPushButton) if btn.isVisible()
        ] == []

        # Minimal header in Demo Mode hides M1/M2/M3 jargon and displays handedness badge only
        assert window.mechanism_badge_label.text() == "Tay Phải"
        assert "M1" not in window.mechanism_badge_label.text()
        assert "M2" not in window.mechanism_badge_label.text()
        assert "M3" not in window.mechanism_badge_label.text()
        assert window._facilitator_drawer.isAncestorOf(window._fps_label)
        assert window._fps_label.isVisible() is False

        # Facilitator Drawer opens in Demo Mode without showing M1/M2/M3 mechanism buttons
        window.facilitator_drawer_button.click()
        qt_app.processEvents()
        assert window.is_facilitator_drawer_open is True
        assert window._fps_label.isVisible() is True
        assert window._mechanism_selector_widget.isVisible() is False
        assert window.mobilenet_model_button.isVisible() is True
        assert window.dollar_p_model_button.isVisible() is True
        assert window.collector_mode_button.isVisible() is True

        window.dollar_p_model_button.click()
        qt_app.processEvents()
        assert window.config.recognition.active_model == "dollar_p"

        window.mobilenet_model_button.click()
        qt_app.processEvents()
        assert window.config.recognition.active_model == "mobilenet_v3"

        # Switching to DATA_COLLECTOR exposes M1/M2/M3 selector and mechanism badge cleanly
        window.collector_mode_button.click()
        qt_app.processEvents()
        assert window._mechanism_selector_widget.isVisible() is True
        assert window.m1_button.isVisible() is True
        assert "M2 Chụm ngón" in window.mechanism_badge_label.text()

        window.m3_button.click()
        qt_app.processEvents()
        assert "M3 Space" in window.mechanism_badge_label.text()
        assert "Space" in window.compact_hint_label.text()

        window.m2_button.click()
        qt_app.processEvents()
        assert "M2 Chụm ngón" in window.mechanism_badge_label.text()
        assert "Chụm" in window.compact_hint_label.text()

        # Returning to Demo Mode hides M1/M2/M3 selector and badge jargon again
        window.demo_mode_button.click()
        qt_app.processEvents()
        assert window.is_facilitator_drawer_open is False
        assert window._mechanism_selector_widget.isVisible() is False
        assert window.mechanism_badge_label.text() == "Tay Phải"
        assert {btn for btn in window.findChildren(QPushButton) if btn.isVisible()} == {
            window.facilitator_drawer_button,
            window.xai_panel.toggle_button,
        }

        # Switching to DATA_COLLECTOR expands drawer & hides Demo top dwell buttons;
        # returning to DEMO collapses drawer and restores top dwell buttons cleanly
        window.set_app_mode(AppMode.DATA_COLLECTOR)
        qt_app.processEvents()
        assert window.is_facilitator_drawer_open is True
        assert window._mechanism_selector_widget.isVisible() is True
        assert window.camera_view.dwell_button_state is None
        window.set_app_mode(AppMode.DEMO)
        qt_app.processEvents()
        assert window.is_facilitator_drawer_open is False
        assert window._mechanism_selector_widget.isVisible() is False
        assert window.camera_view.dwell_button_state is not None
        assert window.active_mechanism_id is DemoMechanismId.M2

        # Facilitator drawer uses unified Dark Lab Kiosk theme tokens
        drawer_css = window._facilitator_drawer.styleSheet().lower()
        assert "#1e293b" in drawer_css
        assert "#334155" in drawer_css
    finally:
        window.close()
        qt_app.processEvents()


def test_main_window_corrects_widescreen_roi_aspect_and_stray_speck_for_live_dollar_p(
    qt_app: QCoreApplication,
) -> None:
    """16:9 webcam squash + stray micro-speck in Demo Mode recognizes 'H' accurately via $P."""
    from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint

    window = MainWindow(
        load_config(overrides={"recognition": {"active_model": "dollar_p"}}),
        auto_start=False,
    )
    try:
        wide_frame = QImage(1280, 720, QImage.Format.Format_RGB888)
        wide_frame.fill(0)
        window._on_frame_ready(wide_frame, 30.0)

        # Narrow 16:9 ROI H (dx=0.10, dy=0.32 -> physical ~0.18 x 0.32) + stray corner micro-dot
        raw_h = CharacterSample(
            label="0",
            writer_id="live",
            mechanism="M2_gesture",
            roi_size=(1, 1),
            strokes=(
                Stroke(
                    points=(TrajectoryPoint(0.76, 0.22, 0.0), TrajectoryPoint(0.764, 0.223, 0.02))
                ),
                Stroke(
                    points=(TrajectoryPoint(0.44, 0.40, 0.20), TrajectoryPoint(0.44, 0.72, 0.40))
                ),
                Stroke(
                    points=(TrajectoryPoint(0.44, 0.56, 0.60), TrajectoryPoint(0.54, 0.56, 0.80))
                ),
                Stroke(
                    points=(TrajectoryPoint(0.54, 0.40, 1.00), TrajectoryPoint(0.54, 0.72, 1.20))
                ),
            ),
        )
        preds = window._recognize_committed_sample(raw_h)
        assert preds
        assert preds[0].label == "H"
        assert window.output_text == "H"
        assert window.xai_panel.user_sample is not None
        assert window.xai_panel.user_sample.num_strokes == 3
    finally:
        window.close()
        qt_app.processEvents()


def test_main_window_default_mobilenet_recognizes_widescreen_air_writing(
    qt_app: QCoreApplication,
) -> None:
    """Default Demo Mode MobileNetV3 model recognizes widescreen 16:9 air-writing accurately."""
    from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
    from airwriting.recognition.mobilenet import MobileNetV3Recognizer

    window = MainWindow(load_config(), auto_start=False)
    try:
        wide_frame = QImage(1280, 720, QImage.Format.Format_RGB888)
        wide_frame.fill(0)
        window._on_frame_ready(wide_frame, 60.0)

        def _sample(label: str, strokes: tuple[Stroke, ...]) -> CharacterSample:
            return CharacterSample(
                label=label,
                writer_id="live",
                mechanism="M2_gesture",
                roi_size=(1, 1),
                strokes=strokes,
            )

        samples = [
            _sample(
                "H",
                (
                    Stroke((TrajectoryPoint(0.76, 0.22, 0.0), TrajectoryPoint(0.764, 0.223, 0.02))),
                    Stroke((TrajectoryPoint(0.44, 0.40, 0.20), TrajectoryPoint(0.44, 0.72, 0.40))),
                    Stroke((TrajectoryPoint(0.44, 0.56, 0.60), TrajectoryPoint(0.54, 0.56, 0.80))),
                    Stroke((TrajectoryPoint(0.54, 0.40, 1.00), TrajectoryPoint(0.54, 0.72, 1.20))),
                ),
            ),
            _sample(
                "4",
                (
                    Stroke(
                        (
                            TrajectoryPoint(0.53, 0.25, 0.0),
                            TrajectoryPoint(0.43, 0.55, 0.20),
                            TrajectoryPoint(0.57, 0.55, 0.40),
                        )
                    ),
                    Stroke((TrajectoryPoint(0.54, 0.25, 0.50), TrajectoryPoint(0.54, 0.75, 0.80))),
                ),
            ),
            _sample(
                "7",
                (
                    Stroke(
                        (
                            TrajectoryPoint(0.42, 0.28, 0.0),
                            TrajectoryPoint(0.56, 0.28, 0.20),
                            TrajectoryPoint(0.47, 0.74, 0.50),
                        )
                    ),
                ),
            ),
            _sample(
                "A",
                (
                    Stroke(
                        (
                            TrajectoryPoint(0.44, 0.74, 0.0),
                            TrajectoryPoint(0.50, 0.26, 0.25),
                            TrajectoryPoint(0.56, 0.74, 0.50),
                        )
                    ),
                    Stroke((TrajectoryPoint(0.46, 0.55, 0.60), TrajectoryPoint(0.54, 0.55, 0.80))),
                ),
            ),
            _sample(
                "0",
                (
                    Stroke(
                        (
                            TrajectoryPoint(0.50, 0.28, 0.0),
                            TrajectoryPoint(0.44, 0.50, 0.20),
                            TrajectoryPoint(0.50, 0.72, 0.40),
                            TrajectoryPoint(0.56, 0.50, 0.60),
                            TrajectoryPoint(0.50, 0.28, 0.80),
                        )
                    ),
                ),
            ),
        ]

        predicted: list[str] = []
        for s in samples:
            preds = window._recognize_committed_sample(s)
            assert preds
            predicted.append(preds[0].label)

        assert isinstance(window.recognizer, MobileNetV3Recognizer)
        assert predicted == ["H", "4", "7", "A", "0"]
        assert window.output_text == "H47A0"
    finally:
        window.close()
        qt_app.processEvents()


def test_experiment_runner_widget_facilitator_hotkeys_rest_skip_and_questionnaire_forms(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
    from airwriting.experiment.questionnaires import (
        read_block_questionnaires,
        read_session_summaries,
    )
    from airwriting.experiment.runner_session import RunnerSession, RunnerState
    from airwriting.experiment.telemetry import TelemetryCsvWriter
    from airwriting.recognition.base import Prediction
    from airwriting.ui.experiment_runner import ExperimentRunnerWidget

    class TargetRecognizer:
        def __init__(self) -> None:
            self.session: RunnerSession | None = None

        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample, k
            assert self.session is not None
            return [Prediction(self.session.view.target_char, 96.0)]

    def _dummy_sample() -> CharacterSample:
        return CharacterSample(
            label="0",
            writer_id="pilot",
            mechanism="M3_spacebar",
            roi_size=(640, 480),
            strokes=(
                Stroke(
                    points=(
                        TrajectoryPoint(0.25, 0.30, 0.0),
                        TrajectoryPoint(0.70, 0.70, 0.2),
                    )
                ),
            ),
        )

    config = load_config(overrides={"experiment": {"rest_duration_s": 120.0}})
    official_path = tmp_path / "official.csv"
    block_q_path = tmp_path / "block_questionnaires.csv"
    session_s_path = tmp_path / "session_summary.csv"
    recognizer = TargetRecognizer()
    now = 0.0

    session = RunnerSession(
        config,
        recognizer=recognizer,
        official_writer=TelemetryCsvWriter(official_path),
        block_questionnaires_path=block_q_path,
        session_summary_path=session_s_path,
        mechanisms=None,
        clock=lambda: now,
    )
    recognizer.session = session

    widget = ExperimentRunnerWidget()
    widget.set_session(session)
    widget.show()
    qt_app.processEvents()

    try:
        widget.participant_input.setText("P00")
        widget.start_button.click()
        assert session.view.state is RunnerState.PRE_BLOCK
        assert widget.pre_borg_form.isVisible() is True
        assert widget.begin_block_button.isEnabled() is False

        # Submit Pre-Block Borg CR10 -> unlocks Begin block button
        widget.pre_borg_form.set_value(1.0)
        widget.pre_borg_form.submit_button.click()
        assert session.view.borg_pre_done is True
        assert widget.begin_block_button.isEnabled() is True

        widget.begin_block_button.click()
        assert session.view.state is RunnerState.WARM_UP

        # Complete 4 warm-up chars
        for _ in range(4):
            now += 1.0
            widget.set_view_state(session.on_committed_sample(_dummy_sample(), timestamp_s=now))
        assert session.view.state is RunnerState.FORMAL_CODES

        # Press F1, F2, and F3 with custom inline note on active formal trial
        widget.facilitator_note_input.setText("camera jitter")
        QTest.keyPress(widget, Qt.Key.Key_F1)
        QTest.keyPress(widget, Qt.Key.Key_F2)
        QTest.keyPress(widget, Qt.Key.Key_F3)
        assert widget.facilitator_note_input.text() == ""
        assert "FS: 1" in widget.facilitator_indicator_label.text()
        assert "FE: 1" in widget.facilitator_indicator_label.text()
        assert "Note: 1" in widget.facilitator_indicator_label.text()

        # Finish all 16 formal chars of Block 1 -> enters POST_BLOCK with 02:00 countdown
        for _ in range(16):
            now += 1.0
            widget.set_view_state(session.on_committed_sample(_dummy_sample(), timestamp_s=now))
        assert session.view.state is RunnerState.POST_BLOCK
        assert "02:00" in widget.rest_countdown_label.text()
        assert widget.post_borg_form.isVisible() is True

        # Submit Post-Block Borg -> switches to NASA-TLX 6-subscale form
        widget.post_borg_form.set_value(3.0)
        widget.post_borg_form.submit_button.click()
        assert widget.nasa_tlx_form.isVisible() is True

        now += 5.0
        widget.nasa_tlx_form.set_values(
            {
                "mental": 30.0,
                "physical": 40.0,
                "temporal": 20.0,
                "performance": 25.0,
                "effort": 35.0,
                "frustration": 15.0,
            }
        )
        widget.nasa_tlx_form.submit_button.click()

        # Enters REST_NEXT_BLOCK with 01:55 remaining; two-step facilitator skip advances to Block 2
        assert session.view.state is RunnerState.REST_NEXT_BLOCK
        assert "01:55" in widget.rest_countdown_label.text()
        assert widget.skip_confirm_bar.isVisible() is False

        widget.skip_rest_button.click()
        assert widget.skip_confirm_bar.isVisible() is True
        widget.cancel_skip_rest_button.click()
        assert widget.skip_confirm_bar.isVisible() is False
        assert session.view.state is RunnerState.REST_NEXT_BLOCK

        widget.skip_rest_button.click()
        widget.confirm_skip_rest_button.click()
        assert session.view.state is RunnerState.PRE_BLOCK
        assert session.view.block_index == 2
        assert widget.pre_borg_form.value() is None

        # Finish Blocks 2 & 3 rapidly via forms + skip
        for b_idx in (2, 3):
            widget.pre_borg_form.set_value(float(b_idx))
            widget.pre_borg_form.submit_button.click()
            widget.begin_block_button.click()
            for _ in range(20):
                now += 1.0
                widget.set_view_state(session.on_committed_sample(_dummy_sample(), timestamp_s=now))
            assert session.view.state is RunnerState.POST_BLOCK
            widget.post_borg_form.set_value(float(b_idx + 1))
            widget.post_borg_form.submit_button.click()
            widget.nasa_tlx_form.set_values(
                {
                    "mental": 20.0,
                    "physical": 30.0,
                    "temporal": 25.0,
                    "performance": 20.0,
                    "effort": 30.0,
                    "frustration": 10.0,
                }
            )
            widget.nasa_tlx_form.submit_button.click()
            if b_idx == 2:
                widget.skip_rest_button.click()
                widget.confirm_skip_rest_button.click()

        # After Block 3 -> END_SESSION showing SusRankingFormWidget
        assert session.view.state is RunnerState.END_SESSION
        assert widget.sus_ranking_form.isVisible() is True
        for q_idx in range(1, 11):
            widget.sus_ranking_form.set_sus_answer(q_idx, 4 if q_idx % 2 == 1 else 2)
        widget.sus_ranking_form.set_ranking("M1", "M2", "M3")
        widget.sus_ranking_form.set_comment("Clean widget flow")
        widget.sus_ranking_form.submit_button.click()

        assert session.view.state is RunnerState.FINISHED
        assert len(read_block_questionnaires(block_q_path)) == 3
        summaries = read_session_summaries(session_s_path)
        assert len(summaries) == 1
        assert summaries[0].comment == "Clean widget flow"
    finally:
        session.close()
        widget.close()
        qt_app.processEvents()


def test_main_window_full_p00_pilot_session_with_non_interrupting_f1_f2_f3_and_three_csvs(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    import csv

    from airwriting.core.trajectory import CharacterSample
    from airwriting.experiment.questionnaires import (
        read_block_questionnaires,
        read_session_summaries,
    )
    from airwriting.experiment.runner_session import RunnerState
    from airwriting.experiment.telemetry import TELEMETRY_CSV_COLUMNS
    from airwriting.recognition.base import Prediction
    from airwriting.ui.main_window import AppMode

    class PilotTargetRecognizer:
        def __init__(self) -> None:
            self.window: MainWindow | None = None

        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample, k
            assert self.window is not None
            session = self.window.experiment_session()
            assert session is not None
            return [Prediction(session.view.target_char, 95.0)]

    played_earcons: list[object] = []

    class SilentSpyEarconPlayer(EarconPlayer):
        def notify_transition(
            self,
            previous: InteractionState,
            current: InteractionState,
        ) -> EarconEvent | None:
            event = super().notify_transition(previous, current)
            if event is not None:
                played_earcons.append(event)
            return event

    config = load_config(overrides={"experiment": {"rest_duration_s": 0.0}})
    recognizer = PilotTargetRecognizer()
    earcons = SilentSpyEarconPlayer(enabled=True)
    window = MainWindow(config, earcon_player=earcons, auto_start=False)
    recognizer.window = window

    t = 0.0
    official_path = tmp_path / "telemetry.csv"
    session = window.configure_experiment(
        official_path,
        recognizer=recognizer,
        clock=lambda: t,
    )
    assert session.questionnaires_enabled is True
    assert session.block_questionnaires_path == tmp_path / "block_questionnaires.csv"
    assert session.session_summary_path == tmp_path / "session_summary.csv"

    window.show()
    window.experiment_mode_button.click()
    assert window.app_mode is AppMode.EXPERIMENT_RUNNER
    qt_app.processEvents()

    def _tracking_result_with_pose(
        timestamp_s: float,
        point: tuple[float, float],
        pose_kind: str,
    ) -> TrackingResult:
        if pose_kind in ("pinch", "one_finger"):
            hand = _pose_hand(Handedness.RIGHT, pinch=True)
        elif pose_kind in ("released", "two_fingers"):
            hand = _pose_hand(Handedness.RIGHT, index=True)
        else:
            hand = _pose_hand(
                Handedness.RIGHT,
                thumb=True,
                index=True,
                middle=True,
                ring=True,
                pinky=True,
            )
        return TrackingResult(
            state=TrackingState.HOVER,
            handedness=Handedness.RIGHT,
            raw_frame_point=point,
            frame_point=point,
            roi_point=point,
            landmarks=hand.landmarks,
            timestamp=timestamp_s,
        )

    def _commit_char_for_active_mechanism(*, press_facilitator_mid_stroke: bool = False) -> None:
        nonlocal t
        mech = window.active_mechanism_id.value
        if mech == "M1":
            t += 0.10
            window.process_tracking_result(_tracking_result(t, (0.30, 0.35)))
            t += config.m1_dwell.dwell_start_s + 0.05
            window.process_tracking_result(_tracking_result(t, (0.30, 0.35)))
            t += 0.15
            window.process_tracking_result(_tracking_result(t, (0.60, 0.60)))
            if press_facilitator_mid_stroke:
                earcons_before = len(played_earcons)
                snap_before = window.interaction_snapshot
                assert snap_before is not None and snap_before.state is InteractionState.INKING
                QTest.keyPress(window, Qt.Key.Key_F1)
                QTest.keyPress(window, Qt.Key.Key_F2)
                QTest.keyPress(window, Qt.Key.Key_F3)
                assert len(played_earcons) == earcons_before
                assert window.interaction_snapshot is not None
                assert window.interaction_snapshot.state is InteractionState.INKING
            t += config.m1_dwell.dwell_end_s + 0.05
            window.process_tracking_result(_tracking_result(t, (0.60, 0.60)))
            t += config.m1_dwell.commit_timeout_s + 0.10
            window.process_tracking_result(_tracking_result(t, (0.60, 0.60)))
        elif mech == "M2":
            t += 0.10
            window.process_tracking_result(
                _tracking_result_with_pose(t, (0.30, 0.35), "one_finger")
            )
            t += config.m2_gesture.debounce_s + 0.05
            window.process_tracking_result(
                _tracking_result_with_pose(t, (0.30, 0.35), "one_finger")
            )
            t += 0.15
            window.process_tracking_result(
                _tracking_result_with_pose(t, (0.60, 0.60), "one_finger")
            )
            if press_facilitator_mid_stroke:
                earcons_before = len(played_earcons)
                snap_before = window.interaction_snapshot
                assert snap_before is not None and snap_before.state is InteractionState.INKING
                QTest.keyPress(window, Qt.Key.Key_F1)
                QTest.keyPress(window, Qt.Key.Key_F2)
                QTest.keyPress(window, Qt.Key.Key_F3)
                assert len(played_earcons) == earcons_before
                assert window.interaction_snapshot is not None
                assert window.interaction_snapshot.state is InteractionState.INKING
            t += 0.05
            window.process_tracking_result(
                _tracking_result_with_pose(t, (0.60, 0.60), "two_fingers")
            )
            t += config.m2_gesture.debounce_s + 0.05
            window.process_tracking_result(
                _tracking_result_with_pose(t, (0.60, 0.60), "two_fingers")
            )
            t += 0.05
            window.process_tracking_result(_tracking_result_with_pose(t, (0.60, 0.60), "open_palm"))
            t += config.m2_gesture.debounce_s + 0.05
            window.process_tracking_result(_tracking_result_with_pose(t, (0.60, 0.60), "open_palm"))
            t += config.m2_gesture.commit_hold_s + 0.05
            window.process_tracking_result(_tracking_result_with_pose(t, (0.60, 0.60), "open_palm"))
            t += 0.05
            window.process_tracking_result(
                _tracking_result_with_pose(t, (0.60, 0.60), "two_fingers")
            )
            t += config.m2_gesture.debounce_s + 0.05
            window.process_tracking_result(
                _tracking_result_with_pose(t, (0.60, 0.60), "two_fingers")
            )
        else:
            t += 0.10
            window.process_tracking_result(_tracking_result(t, (0.30, 0.35)))
            QTest.keyPress(window, Qt.Key.Key_Space)
            t += 0.05
            window.process_tracking_result(_tracking_result(t, (0.30, 0.35)))
            t += 0.20
            window.process_tracking_result(_tracking_result(t, (0.60, 0.60)))
            QTest.keyRelease(window, Qt.Key.Key_Space)
            t += 0.05
            window.process_tracking_result(_tracking_result(t, (0.60, 0.60)))
            QTest.keyPress(window, Qt.Key.Key_Return)
            t += 0.05
            window.process_tracking_result(_tracking_result(t, (0.60, 0.60)))

    try:
        runner = window.experiment_runner_widget
        runner.participant_input.setText("P00")
        runner.start_button.click()
        assert session.view.state is RunnerState.PRE_BLOCK

        expected_order = list(session.schedule.mechanism_order) if session.schedule else []
        assert expected_order == ["M2"]

        for block_idx, expected_mech in enumerate(expected_order, start=1):
            assert session.view.state is RunnerState.PRE_BLOCK
            assert window.active_mechanism_id.value == expected_mech

            runner.pre_borg_form.set_value(float(block_idx))
            runner.pre_borg_form.submit_button.click()
            runner.begin_block_button.click()
            assert session.view.state is RunnerState.WARM_UP

            for _ in range(4):
                _commit_char_for_active_mechanism()
            assert session.view.state is RunnerState.FORMAL_CODES

            for char_idx in range(16):
                _commit_char_for_active_mechanism(
                    press_facilitator_mid_stroke=(block_idx == 1 and char_idx == 0)
                )

            assert session.view.state is RunnerState.POST_BLOCK
            runner.post_borg_form.set_value(float(block_idx + 1))
            runner.post_borg_form.submit_button.click()
            runner.nasa_tlx_form.set_values(
                {
                    "mental": 25.0,
                    "physical": 35.0,
                    "temporal": 20.0,
                    "performance": 30.0,
                    "effort": 40.0,
                    "frustration": 15.0,
                }
            )
            runner.nasa_tlx_form.submit_button.click()

        assert session.view.state is RunnerState.END_SESSION
        assert runner.sus_ranking_form.ranking_enabled is False
        for q_idx in range(1, 11):
            runner.sus_ranking_form.set_sus_answer(q_idx, 5 if q_idx % 2 == 1 else 1)

        # Typing Space and 'R' inside QPlainTextEdit comment box must work without hijacking!
        comment_box = runner.sus_ranking_form.comment_edit
        comment_box.setFocus()
        qt_app.processEvents()
        QTest.keyClicks(comment_box, "R OK ")
        assert "R OK" in runner.sus_ranking_form.comment()
        runner.sus_ranking_form.submit_button.click()

        assert session.view.state is RunnerState.FINISHED

        # Verify all 3 clean CSV files on tmp_path!
        with official_path.open(encoding="utf-8", newline="") as csv_file:
            telemetry_rows = list(csv.DictReader(csv_file))
        assert len(telemetry_rows) == 16
        assert tuple(telemetry_rows[0]) == TELEMETRY_CSV_COLUMNS
        assert {row["mechanism"] for row in telemetry_rows} == {"M2"}
        assert telemetry_rows[0]["obs_false_start"] == "1"
        assert telemetry_rows[0]["obs_false_end"] == "1"
        assert "technical_incident" in telemetry_rows[0]["notes"]

        block_q_rows = read_block_questionnaires(tmp_path / "block_questionnaires.csv")
        assert len(block_q_rows) == 1
        assert [row.mechanism for row in block_q_rows] == ["M2"]

        summary_rows = read_session_summaries(tmp_path / "session_summary.csv")
        assert len(summary_rows) == 1
        assert summary_rows[0].participant_id == "P00"
        assert summary_rows[0].sus_score == 100.0
        assert (summary_rows[0].rank_1st, summary_rows[0].rank_2nd, summary_rows[0].rank_3rd) == (
            "M2",
            "",
            "",
        )
    finally:
        window.close()
        qt_app.processEvents()


def test_main_window_experiment_runner_hotkeys_focus_tick_and_m3_form_isolation(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    import pytest
    from PyQt6.QtCore import QEvent
    from PyQt6.QtGui import QKeyEvent

    from airwriting.core.trajectory import CharacterSample
    from airwriting.experiment.runner_session import RunnerState
    from airwriting.recognition.base import Prediction
    from airwriting.ui.main_window import AppMode, DemoMechanismId

    class TargetRecognizer:
        def __init__(self) -> None:
            self.window: MainWindow | None = None

        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample, k
            assert self.window is not None
            session = self.window.experiment_session()
            assert session is not None
            return [Prediction(session.view.target_char, 95.0)]

    config = load_config(overrides={"experiment": {"rest_duration_s": 120.0}})
    recognizer = TargetRecognizer()
    window = MainWindow(config, auto_start=False)
    recognizer.window = window

    t = 0.0
    official_path = tmp_path / "telemetry.csv"
    session = window.configure_experiment(
        official_path,
        recognizer=recognizer,
        mechanisms=None,
        clock=lambda: t,
    )

    # enable_questionnaires=False must reject explicit paths without closing the active session.
    with pytest.raises(ValueError, match="enable_questionnaires=False"):
        window.configure_experiment(
            tmp_path / "other.csv",
            block_questionnaires_path=tmp_path / "other_bq.csv",
            enable_questionnaires=False,
            recognizer=recognizer,
        )
    assert window.experiment_session() is session

    window.show()
    window.experiment_mode_button.click()
    assert window.app_mode is AppMode.EXPERIMENT_RUNNER
    assert not window._undo_shortcut.isEnabled()
    assert not window._clear_shortcut.isEnabled()
    assert not window._backspace_shortcut.isEnabled()
    qt_app.processEvents()

    runner = window.experiment_runner_widget
    try:
        # P05 schedules M3 as its very first mechanism block!
        runner.participant_input.setText("P05")
        runner.start_button.click()
        assert session.view.state is RunnerState.PRE_BLOCK
        assert window.active_mechanism_id is DemoMechanismId.M3

        # 1. In PRE_BLOCK with M3 loaded, Space on Borg radio/submit must NOT be hijacked by M3,
        #    and 200ms runner tick must NOT wipe partial user input.
        runner.pre_borg_form.set_value(2.0)
        window._tick_runner()
        assert runner.pre_borg_form.value() == 2.0

        submit_btn = runner.pre_borg_form.submit_button
        submit_btn.setFocus()
        qt_app.processEvents()
        QTest.keyClick(submit_btn, Qt.Key.Key_Space)
        assert session.view.borg_pre_done is True

        runner.begin_block_button.click()
        assert session.view.state is RunnerState.WARM_UP

        # 2. Sending F1/F2 to child runner widget counts ONCE each (no double-counting).
        QTest.keyPress(runner, Qt.Key.Key_F1)
        QTest.keyPress(runner, Qt.Key.Key_F2)
        assert session.view.obs_false_start == 1
        assert session.view.obs_false_end == 1

        # 3. Focusing facilitator_note_input allows typing 'r' and space without hijacking,
        #    and pressing F3 records once, clears input, and releases focus back to M3 writing!
        runner.facilitator_note_input.setFocus()
        qt_app.processEvents()
        QTest.keyClicks(runner.facilitator_note_input, "r ok ")
        assert session.view.attempt_no == 1
        assert runner.facilitator_note_input.text() == "r ok "
        assert runner.facilitator_note_input.hasFocus()

        QTest.keyPress(runner.facilitator_note_input, Qt.Key.Key_F3)
        assert session.view.obs_note_count == 1
        assert runner.facilitator_note_input.text() == ""
        assert not runner.facilitator_note_input.hasFocus()

        # Participant M3 Space hold works immediately after F3 without needing a mouse click!
        t += 0.1
        window.process_tracking_result(_tracking_result(t, (0.3, 0.3)))
        QTest.keyPress(runner, Qt.Key.Key_Space)
        t += 0.05
        window.process_tracking_result(_tracking_result(t, (0.3, 0.3)))
        t += 0.1
        window.process_tracking_result(_tracking_result(t, (0.5, 0.5)))
        assert window.interaction_snapshot is not None
        assert window.interaction_snapshot.state is InteractionState.INKING
        QTest.keyRelease(runner, Qt.Key.Key_Space)
        t += 0.1
        window.process_tracking_result(_tracking_result(t, (0.5, 0.5)))
        QTest.keyPress(runner, Qt.Key.Key_Return)
        t += 0.1
        window.process_tracking_result(_tracking_result(t, (0.5, 0.5)))

        # Complete remaining 19 trials of Block 1 (3 warm-up + 16 formal).
        for _ in range(19):
            t += 0.1
            window.process_tracking_result(_tracking_result(t, (0.3, 0.3)))
            QTest.keyPress(window, Qt.Key.Key_Space)
            t += 0.05
            window.process_tracking_result(_tracking_result(t, (0.3, 0.3)))
            t += 0.1
            window.process_tracking_result(_tracking_result(t, (0.6, 0.6)))
            QTest.keyRelease(window, Qt.Key.Key_Space)
            t += 0.1
            window.process_tracking_result(_tracking_result(t, (0.6, 0.6)))
            QTest.keyPress(window, Qt.Key.Key_Return)
            t += 0.1
            window.process_tracking_result(_tracking_result(t, (0.6, 0.6)))

        assert session.view.state is RunnerState.POST_BLOCK
        assert window.active_mechanism_id is DemoMechanismId.M3

        # 4. During POST_BLOCK countdown: ticking updates timer without wiping partial forms
        #    or collapsing an open inline skip confirmation bar, and held arrow keys on NASA-TLX
        #    sliders are NOT swallowed by M3 eventFilter!
        runner.skip_rest_button.click()
        assert runner.skip_confirm_bar.isVisible()
        runner.post_borg_form.set_value(4.0)
        t += 10.0
        window._tick_runner()
        assert runner.rest_countdown_label.text() == "Nghỉ giữa block: 01:50"
        assert runner.skip_confirm_bar.isVisible()
        assert runner.post_borg_form.value() == 4.0

        runner.post_borg_form.submit_button.click()
        mental_slider = runner.nasa_tlx_form.sliders["mental"]
        initial_val = mental_slider.value()
        auto_right = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_Right,
            Qt.KeyboardModifier.NoModifier,
            "",
            True,
            1,
        )
        assert not window.eventFilter(mental_slider, auto_right)
        mental_slider.event(auto_right)
        assert mental_slider.value() > initial_val

        # Trigger indicator timer and ensure MainWindow.closeEvent stops it cleanly.
        runner._flash_facilitator("check")
        assert runner._indicator_timer.isActive()
    finally:
        window.close()
        qt_app.processEvents()
    assert not runner._indicator_timer.isActive()


def test_main_window_experiment_runner_gui_session_initializer_and_expanded_layout(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from airwriting.core.trajectory import CharacterSample
    from airwriting.experiment.runner_session import RunnerState
    from airwriting.recognition.base import Prediction
    from airwriting.ui.main_window import AppMode, DemoMechanismId

    class TargetRecognizer:
        def __init__(self) -> None:
            self.window: MainWindow | None = None

        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample, k
            assert self.window is not None
            session = self.window.experiment_session()
            assert session is not None
            return [Prediction(session.view.target_char, 95.0)]

    config = load_config(overrides={"experiment": {"rest_duration_s": 120.0}})
    recognizer = TargetRecognizer()
    window = MainWindow(config, recognizer=recognizer, auto_start=False)
    recognizer.window = window
    window.show()
    window.experiment_mode_button.click()
    qt_app.processEvents()

    runner = window.experiment_runner_widget
    try:
        # Camera selector / probing UI is intentionally absent.
        assert not hasattr(window, "camera_selector")
        assert not hasattr(window, "refresh_cameras_button")

        # Non-layouted participant_label stays hidden so "P00" never overlaps "Participant".
        assert runner.participant_label.isHidden() is True

        assert window.experiment_session() is None
        assert runner.session_setup_bar.isVisible() is True
        setup_css = runner.session_setup_bar.styleSheet()
        rest_css = runner.rest_banner.styleSheet()
        assert runner.session_setup_bar.objectName() == "sessionSetupBar"
        assert runner.rest_banner.objectName() == "restBanner"
        assert "QFrame#sessionSetupBar" in setup_css
        assert "palette(" not in setup_css
        assert "QFrame#restBanner" in rest_css
        assert "QFrame {" not in setup_css and "QFrame {" not in rest_css
        assert runner.start_button.isEnabled() is False
        assert window.is_experiment_expanded is False
        assert window.camera_view.isVisible() is True
        assert runner.minimumSizeHint().width() <= window._experiment_scroll.viewport().width()
        assert window._experiment_scroll.horizontalScrollBar().maximum() == 0
        assert window._experiment_scroll.verticalScrollBar().maximum() == 0

        # Invalid participant ID shows error without creating output directory or session.
        runner.output_dir_input.setText(str(tmp_path))
        runner.participant_input.setText("BAD")
        runner.create_session_button.click()
        qt_app.processEvents()
        assert window.experiment_session() is None
        assert runner.start_button.isEnabled() is False
        assert list(tmp_path.iterdir()) == []
        assert "Invalid participant_id" in runner.message_label.text()

        # Lowercase / numeric shorthand participant IDs normalize cleanly to P01 and unlock Start.
        runner.participant_input.setText("1")
        runner.create_session_button.click()
        qt_app.processEvents()
        assert runner.participant_input.text() == "P01"
        assert runner.start_button.isEnabled() is True
        assert runner.start_button.property("role") == "primary"

        # Explicit P01 re-initializes cleanly on the normalized ID and unlocks Start.
        runner.participant_input.setText("p01")
        runner.create_session_button.click()
        qt_app.processEvents()

        session = window.experiment_session()
        assert session is not None
        assert session.state is RunnerState.SETUP
        assert runner.participant_input.text() == "P01"
        assert session.official_csv_path.parent.name.startswith("P01_")
        assert session.official_csv_path.exists()
        assert runner.start_button.isEnabled() is True
        assert window.is_experiment_expanded is False
        assert window.camera_view.isVisible() is True
        assert runner.minimumSizeHint().width() <= window._experiment_scroll.viewport().width()
        assert window._experiment_scroll.horizontalScrollBar().maximum() == 0
        assert window._experiment_scroll.verticalScrollBar().maximum() == 0

        # Start -> PRE_BLOCK (Borg Pre): expands questionnaire to center stage and hides camera.
        runner.start_button.click()
        qt_app.processEvents()
        assert session.state is RunnerState.PRE_BLOCK
        assert window.is_experiment_expanded is True
        assert window.camera_view.isVisible() is False
        assert window._experiment_scroll.horizontalScrollBar().maximum() == 0

        # Submit pre-block Borg -> returns to compact sidebar + visible camera for Begin Block.
        runner.pre_borg_form.set_value(1.0)
        runner.pre_borg_form.submit_button.click()
        qt_app.processEvents()
        assert window.is_experiment_expanded is False
        assert window.camera_view.isVisible() is True
        assert runner.minimumSizeHint().width() <= window._experiment_scroll.viewport().width()
        assert window._experiment_scroll.horizontalScrollBar().maximum() == 0
        assert window._experiment_scroll.verticalScrollBar().maximum() == 0

        # Begin block -> WARM_UP / FORMAL_CODES keep camera visible & compact sidebar.
        runner.begin_block_button.click()
        qt_app.processEvents()
        assert session.state is RunnerState.WARM_UP
        assert window.is_experiment_expanded is False
        assert window.camera_view.isVisible() is True
        assert runner.minimumSizeHint().width() <= window._experiment_scroll.viewport().width()
        assert window._experiment_scroll.horizontalScrollBar().maximum() == 0
        assert window._experiment_scroll.verticalScrollBar().maximum() == 0

        # Advance the single M2 block by committing samples and submitting expanded questionnaires.
        def _fresh_sample() -> CharacterSample:
            return CharacterSample(
                label="0",
                writer_id="live",
                mechanism="M2_gesture",
                roi_size=(640, 480),
                strokes=(),
            )

        tlx_vals = {
            "mental": 30.0,
            "physical": 35.0,
            "temporal": 25.0,
            "performance": 40.0,
            "effort": 45.0,
            "frustration": 20.0,
        }
        assert session.mechanisms == ("M2",)
        assert window._mechanism_selector_widget.isVisible() is False
        assert window.active_mechanism_id is DemoMechanismId.M2

        now = time.perf_counter() + 1.0
        for trial_idx in range(20):
            now += 0.1
            view = session.on_committed_sample(_fresh_sample(), timestamp_s=now)
            if trial_idx == 3:
                assert view.state is RunnerState.FORMAL_CODES
                window._on_runner_state_changed(view)
                qt_app.processEvents()
                assert window.is_experiment_expanded is False
                assert window.camera_view.isVisible() is True
                assert runner.minimumSizeHint().width() <= (
                    window._experiment_scroll.viewport().width()
                )
                assert window._experiment_scroll.horizontalScrollBar().maximum() == 0
                assert window._experiment_scroll.verticalScrollBar().maximum() == 0

        window._on_runner_state_changed(session.view)
        qt_app.processEvents()
        assert session.state is RunnerState.POST_BLOCK
        assert window.is_experiment_expanded is True
        assert window.camera_view.isVisible() is False
        assert window._experiment_scroll.horizontalScrollBar().maximum() == 0
        assert runner.rest_banner.isVisible() is False

        runner.post_borg_form.set_value(3.0)
        runner.post_borg_form.submit_button.click()
        qt_app.processEvents()
        assert window.is_experiment_expanded is True
        assert window._experiment_scroll.horizontalScrollBar().maximum() == 0

        runner.nasa_tlx_form.set_values(tlx_vals)
        runner.nasa_tlx_form.submit_button.click()
        qt_app.processEvents()

        # After M2 block -> END_SESSION (SUS only, no M1/M2/M3 ranking card) is expanded.
        assert session.state is RunnerState.END_SESSION
        assert window.is_experiment_expanded is True
        assert window.camera_view.isVisible() is False
        assert runner.sus_ranking_form.ranking_enabled is False
        assert runner.sus_ranking_form._rank_card.isVisible() is False
        assert window._experiment_scroll.horizontalScrollBar().maximum() == 0

        for q_idx in range(1, 11):
            runner.sus_ranking_form.set_sus_answer(q_idx, 5 if q_idx % 2 == 1 else 1)
        runner.sus_ranking_form.submit_button.click()
        qt_app.processEvents()

        # FINISHED stays expanded and brings back session_setup_bar to start another participant.
        assert session.state is RunnerState.FINISHED
        assert window.is_experiment_expanded is True
        assert window.camera_view.isVisible() is False
        assert runner.session_setup_bar.isVisible() is True
        assert window._experiment_scroll.horizontalScrollBar().maximum() == 0

        # Switching back to Demo Mode restores visible camera and compact 312..320 sidebar.
        window.demo_mode_button.click()
        qt_app.processEvents()
        assert window.app_mode is AppMode.DEMO
        assert window.is_experiment_expanded is False
        assert window.camera_view.isVisible() is True
        assert window._sidebar.minimumWidth() == 312
        assert window._sidebar.maximumWidth() == 320
    finally:
        window.close()
        qt_app.processEvents()


def test_camera_view_feedback_banner_expands_and_wraps_for_mobilenet_switch_message(
    qt_app: QCoreApplication,
) -> None:
    from PyQt6.QtGui import QFontMetrics

    from airwriting.core.trajectory import CharacterSample
    from airwriting.recognition.base import Prediction

    roi = ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85)
    widget = CameraViewWidget(roi)
    widget.resize(960, 540)
    frame = QImage(640, 480, QImage.Format.Format_RGB888)
    frame.fill(0)
    widget.set_frame(frame)

    msg = "Đã chuyển mô hình nhận diện: MobileNetV3"
    widget.set_feedback_banner(msg)
    widget.grab()

    v_rect = widget.video_rect()
    rect = widget.feedback_banner_rect()
    assert v_rect is not None
    assert rect is not None
    text_width = QFontMetrics(widget._feedback_banner_font()).horizontalAdvance(msg)
    assert rect.width > 220
    assert rect.width >= text_width
    assert v_rect.x <= rect.x < rect.right <= v_rect.right
    assert v_rect.y <= rect.y < rect.bottom <= v_rect.bottom

    # Narrow viewport wraps multi-line vertically instead of clipping horizontally.
    narrow_widget = CameraViewWidget(roi)
    narrow_widget.resize(480, 360)
    narrow_widget.set_frame(frame)
    long_msg = "Đã chuyển mô hình nhận diện: MobileNetV3 (EMNIST-tuned — phiên bản mở rộng dài)"
    narrow_widget.set_feedback_banner(long_msg)
    narrow_widget.grab()

    narrow_v_rect = narrow_widget.video_rect()
    narrow_rect = narrow_widget.feedback_banner_rect()
    assert narrow_v_rect is not None
    assert narrow_rect is not None
    assert narrow_rect.height > 28
    assert narrow_v_rect.x <= narrow_rect.x < narrow_rect.right <= narrow_v_rect.right
    assert narrow_v_rect.y <= narrow_rect.y < narrow_rect.bottom <= narrow_v_rect.bottom

    # End-to-end check on MainWindow switching $P -> MobileNetV3 with live frame present.
    class FakeRecognizer:
        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample, k
            return [Prediction("0", 90.0)]

    window = MainWindow(
        load_config(),
        frame_source_factory=lambda: RepeatingFrameSource(open_ok=True, width=640, height=480),
        recognizer_factory=lambda _cfg: FakeRecognizer(),
        auto_start=True,
    )
    window.show()
    qt_app.processEvents()
    try:
        assert pump_until(qt_app, lambda: window.camera_view.video_rect() is not None)
        window.select_recognition_model("dollar_p")
        window.select_recognition_model("mobilenet_v3")
        qt_app.processEvents()
        window.camera_view.grab()

        assert window.camera_view.feedback_banner == msg
        win_v_rect = window.camera_view.video_rect()
        win_banner = window.camera_view.feedback_banner_rect()
        assert win_v_rect is not None
        assert win_banner is not None
        assert win_banner.width > 220
        assert win_v_rect.x <= win_banner.x < win_banner.right <= win_v_rect.right
        assert win_v_rect.y <= win_banner.y < win_banner.bottom <= win_v_rect.bottom
    finally:
        window.close()
        qt_app.processEvents()


def test_p1_hud_risk_tiered_dwell_soft_undo_handedness_dock_and_onboarding_distance(
    qt_app: QCoreApplication,
) -> None:
    from PyQt6.QtWidgets import QPushButton

    from airwriting.core.tracking import TrackingResult
    from airwriting.core.trajectory import CharacterSample
    from airwriting.interaction.hand_pose import HandDistanceStatus
    from airwriting.recognition.base import Prediction
    from airwriting.ui.dwell_buttons import DEFAULT_CLEAR_ALL_DWELL_S, DwellButtonId

    class SequencedRecognizer:
        def __init__(self, responses: list[list[Prediction]]) -> None:
            self._responses = list(responses)

        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample, k
            return self._responses.pop(0)

    def _hand(
        *,
        handedness: Handedness = Handedness.RIGHT,
        tip_xy: tuple[float, float] = (0.50, 0.50),
        scale: float = 1.0,
    ) -> list[tuple[float, float, float]]:
        del handedness
        base = _pose_hand(Handedness.RIGHT, index=True)
        cx, cy = base.landmarks[0][0], base.landmarks[0][1]
        pts = [(cx + (x - cx) * scale, cy + (y - cy) * scale, z) for x, y, z in base.landmarks]
        pts[INDEX_FINGER_TIP] = (tip_xy[0], tip_xy[1], 0.0)
        return pts

    recognizer = SequencedRecognizer(
        [
            [Prediction("A", 94.0), Prediction("4", 4.0), Prediction("R", 2.0)],
            [Prediction("3", 58.0), Prediction("8", 25.0), Prediction("B", 17.0)],
        ]
    )
    config = load_config()
    window = MainWindow(
        config,
        frame_source_factory=lambda: RepeatingFrameSource(open_ok=True, width=640, height=480),
        interaction_mechanism=M3SpacebarMechanism(config),
        recognizer=recognizer,
        auto_start=True,
    )
    window.show()
    qt_app.processEvents()
    try:
        assert pump_until(qt_app, lambda: window.camera_view.video_rect() is not None)

        # 1. Default Demo Mode keeps minimal chrome (>=70% viewport & no extra buttons).
        assert {btn for btn in window.findChildren(QPushButton) if btn.isVisible()} == {
            window.facilitator_drawer_button,
            window.xai_panel.toggle_button,
        }
        assert window.camera_view.width() / max(1, window.width()) >= 0.70

        # 2. Onboarding guide is visible when OUT_OF_RANGE, showing active mechanism M3.
        assert window.camera_view.is_onboarding_visible is True
        assert "M3" in window.camera_view.onboarding_title
        window.camera_view.grab()

        # Enters ROI with optimal palm scale -> onboarding auto-hides, distance = OPTIMAL.
        optimal_pts = tuple(_hand(tip_xy=(0.50, 0.50), scale=1.0))
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.50, 0.50),
                frame_point=(0.50, 0.50),
                roi_point=(0.50, 0.50),
                landmarks=optimal_pts,
                timestamp=1.0,
            )
        )
        assert window.camera_view.is_onboarding_visible is False
        assert window.hand_distance is HandDistanceStatus.OPTIMAL
        assert window.camera_view.hand_distance is HandDistanceStatus.OPTIMAL

        # Far & close palm scale updates distance indicator properly.
        far_pts = tuple(_hand(tip_xy=(0.50, 0.50), scale=0.45))
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.50, 0.50),
                frame_point=(0.50, 0.50),
                roi_point=(0.50, 0.50),
                landmarks=far_pts,
                timestamp=1.1,
            )
        )
        assert window.hand_distance is HandDistanceStatus.TOO_FAR

        close_pts = tuple(_hand(tip_xy=(0.50, 0.50), scale=2.3))
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.50, 0.50),
                frame_point=(0.50, 0.50),
                roi_point=(0.50, 0.50),
                landmarks=close_pts,
                timestamp=1.2,
            )
        )
        assert window.hand_distance is HandDistanceStatus.TOO_CLOSE

        # 3. Cursor badge near right ROI boundary auto-flips left inside active_roi_rect.
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.82, 0.50),
                frame_point=(0.82, 0.50),
                roi_point=(0.98, 0.50),
                landmarks=optimal_pts,
                timestamp=1.3,
            )
        )
        window.camera_view.grab()
        roi_rect = window.camera_view.active_roi_rect()
        cursor_rect = window.camera_view.cursor_badge_rect
        assert roi_rect is not None and cursor_rect is not None
        assert roi_rect.x <= cursor_rect.x < cursor_rect.right <= roi_rect.right

        # 4. Commit 'A' (94%) -> emerald HUD confirmation + 4-slot HUD shows "A".
        QTest.keyPress(window, Qt.Key.Key_Space)
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.40, 0.40),
                frame_point=(0.40, 0.40),
                roi_point=(0.35, 0.40),
                landmarks=optimal_pts,
                timestamp=1.4,
            )
        )
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.60, 0.60),
                frame_point=(0.60, 0.60),
                roi_point=(0.65, 0.60),
                landmarks=optimal_pts,
                timestamp=1.5,
            )
        )
        QTest.keyRelease(window, Qt.Key.Key_Space)
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.60, 0.60),
                frame_point=(0.60, 0.60),
                roi_point=(0.65, 0.60),
                landmarks=optimal_pts,
                timestamp=1.55,
            )
        )
        QTest.keyPress(window, Qt.Key.Key_Return)
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.60, 0.60),
                frame_point=(0.60, 0.60),
                roi_point=(0.65, 0.60),
                landmarks=optimal_pts,
                timestamp=1.6,
            )
        )
        assert window.output_text == "A"
        assert window.camera_view.hud_code_text is None
        assert window.camera_view.code_hud_rect() is None
        assert window.lab_lookup_panel.query_display_label.text() == "A"
        assert window.camera_view.commit_confirmation is not None
        assert window.camera_view.commit_confirmation.label == "A"
        assert window.camera_view.commit_confirmation.low_confidence is False
        assert window.camera_view.commit_confirmation_rect() is not None

        # Starting next stroke (INKING) immediately dismisses commit confirmation HUD.
        QTest.keyPress(window, Qt.Key.Key_Space)
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.45, 0.45),
                frame_point=(0.45, 0.45),
                roi_point=(0.40, 0.45),
                landmarks=optimal_pts,
                timestamp=1.7,
            )
        )
        assert window.camera_view.commit_confirmation is None

        # Finish second stroke ('3', 58% low confidence) -> amber HUD with Top-3 hint.
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.60, 0.60),
                frame_point=(0.60, 0.60),
                roi_point=(0.65, 0.65),
                landmarks=optimal_pts,
                timestamp=1.8,
            )
        )
        QTest.keyRelease(window, Qt.Key.Key_Space)
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.60, 0.60),
                frame_point=(0.60, 0.60),
                roi_point=(0.65, 0.65),
                landmarks=optimal_pts,
                timestamp=1.85,
            )
        )
        QTest.keyPress(window, Qt.Key.Key_Return)
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.60, 0.60),
                frame_point=(0.60, 0.60),
                roi_point=(0.65, 0.65),
                landmarks=optimal_pts,
                timestamp=1.9,
            )
        )
        assert window.output_text == "A3"
        assert window.camera_view.commit_confirmation is not None
        assert window.camera_view.commit_confirmation.low_confidence is True
        assert "Top-3" in window.camera_view.commit_confirmation.hint

        # 5. Handedness switch LEFT mirrors Lab Autocomplete cards to left ROI edge and back.
        assert window.lab_dwell_controller.dock_side == "right"
        window.set_handedness(Handedness.LEFT)
        assert window.lab_dwell_controller.dock_side == "left"
        left_lab = window.camera_view.lab_dwell_state
        assert left_lab is not None and left_lab.button_state is not None
        assert all(reg.x_max <= 0.25 for reg in left_lab.button_state.regions)
        window.camera_view.grab()

        window.set_handedness(Handedness.RIGHT)
        assert window.lab_dwell_controller.dock_side == "right"
        right_lab = window.camera_view.lab_dwell_state
        assert right_lab is not None and right_lab.button_state is not None
        assert all(reg.x_min >= 0.75 for reg in right_lab.button_state.regions)

        # 6. Complete matched code 'ETH96' -> sidebar matches record, risk-tiered CLEAR_ALL=0.95s,
        #    and soft-undo swaps Undo button label to '↶ Khôi phục' until restored.
        window.start_new_lab_lookup()
        window.append_character("ETH96")
        assert window.camera_view.commit_confirmation is None
        assert window.camera_view.hud_code_text is None
        assert window.lab_lookup_panel.matched_record is not None
        assert window.lab_lookup_panel.matched_record.code == "ETH96"
        assert (
            window._dwell_buttons.duration_for(DwellButtonId.CLEAR_ALL) == DEFAULT_CLEAR_ALL_DWELL_S
        )
        assert window._dwell_buttons.duration_for(DwellButtonId.UNDO) == 0.5

        window.clear_all_input()
        assert window.output_text == ""
        assert window.camera_view.commit_confirmation is None
        assert window.can_restore_cleared_text is True
        assert window._dwell_buttons.regions[0].label == "↶ Khôi phục"
        assert "khôi phục" in window.feedback_message.lower()

        # Feedback banner + TOO_CLOSE active together must not bleed green brush onto corner badges.
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.50, 0.50),
                frame_point=(0.50, 0.50),
                roi_point=(0.50, 0.50),
                landmarks=close_pts,
                timestamp=2.0,
            )
        )
        badge_img = window.camera_view.grab().toImage()
        win_v_rect = window.camera_view.video_rect()
        assert win_v_rect is not None
        pose_corner = badge_img.pixelColor(win_v_rect.x + 10, win_v_rect.bottom - 28)
        dist_corner = badge_img.pixelColor(win_v_rect.right - 10, win_v_rect.bottom - 28)
        assert pose_corner.green() < 100
        assert dist_corner.green() < 100

        assert window.undo_last_stroke() is True
        assert window.output_text == "ETH96"
        assert window.can_restore_cleared_text is False
        assert window._dwell_buttons.regions[0].label == "↶ Lùi nét"

        # Switching modes leaves code HUD off and preserves Demo sidebar query when returning.
        window.experiment_mode_button.click()
        qt_app.processEvents()
        assert window.camera_view.hud_code_text is None
        window.demo_mode_button.click()
        qt_app.processEvents()
        assert window.camera_view.hud_code_text is None
        assert window.lab_lookup_panel.matched_record is not None
        assert window.lab_lookup_panel.matched_record.code == "ETH96"
    finally:
        window.close()
        qt_app.processEvents()
    assert not window._commit_hud_timer.isActive()
    assert not window._undo_clear_timer.isActive()


def test_demo_mode_backspace_soft_undo_recovery_and_isolation(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.core.tracking import TrackingResult

    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        auto_start=False,
    )
    window.show()
    qt_app.processEvents()
    try:
        window.append_character("ETH96")
        assert window.output_text == "ETH96"

        # 1. Deleting '6' in Demo Mode arms 4s soft-undo with descriptive feedback.
        assert window.delete_character_or_clear_canvas() is True
        assert window.output_text == "ETH9"
        assert window.can_restore_cleared_text is True
        assert "Đã xóa '6'" in window.feedback_message
        assert "khôi phục" in window.feedback_message.lower()

        # Calling undo_last_stroke on an empty canvas restores "ETH96" and matched sidebar card.
        assert window.undo_last_stroke() is True
        assert window.output_text == "ETH96"
        assert window.lab_lookup_panel.matched_record is not None
        assert window.lab_lookup_panel.matched_record.code == "ETH96"
        assert window.can_restore_cleared_text is False

        # 2. Expired soft-undo buffer does not resurrect deleted character.
        assert window.delete_character_or_clear_canvas() is True
        assert window.output_text == "ETH9"
        window._expire_undo_clear_buffer()
        assert window.can_restore_cleared_text is False
        assert window.undo_last_stroke() is False
        assert window.output_text == "ETH9"

        # 3. Starting INKING expires armed text-undo and keeps stroke-undo priority.
        window.append_character("6")
        assert window.delete_character_or_clear_canvas() is True
        assert window.output_text == "ETH9"
        assert window.can_restore_cleared_text is True

        # Bring fingertip inside ROI (HOVER) before pressing Space so M3 arms eligibility.
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.45, 0.45),
                frame_point=(0.45, 0.45),
                roi_point=(0.45, 0.45),
                landmarks=None,
                timestamp=0.9,
            )
        )
        QTest.keyPress(window, Qt.Key.Key_Space)
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.45, 0.45),
                frame_point=(0.45, 0.45),
                roi_point=(0.45, 0.45),
                landmarks=None,
                timestamp=1.0,
            )
        )
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.60, 0.60),
                frame_point=(0.60, 0.60),
                roi_point=(0.60, 0.60),
                landmarks=None,
                timestamp=1.1,
            )
        )
        QTest.keyRelease(window, Qt.Key.Key_Space)
        snap = window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.60, 0.60),
                frame_point=(0.60, 0.60),
                roi_point=(0.60, 0.60),
                landmarks=None,
                timestamp=1.15,
            )
        )
        assert snap is not None and len(snap.completed_strokes) == 1
        assert window.can_restore_cleared_text is False
        assert window.undo_last_stroke() is True
        assert window.output_text == "ETH9"
        assert window.undo_last_stroke() is False

        # 4. Deleting outside Demo Mode never arms Demo soft-undo recovery.
        window.collector_mode_button.click()
        qt_app.processEvents()
        assert window.delete_character_or_clear_canvas() is True
        assert window.output_text == "ETH"
        assert window.can_restore_cleared_text is False
        assert window.undo_last_stroke() is False
    finally:
        window.close()
        qt_app.processEvents()


def test_outer_belt_mid_stroke_lock_and_out_of_range_stroke_preservation(
    qt_app: QCoreApplication,
) -> None:
    """Mid-stroke INKING locks outer-belt dwell, and outer-belt OUT_OF_RANGE keeps strokes."""
    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        auto_start=False,
    )
    window.show()
    qt_app.processEvents()
    try:
        undo_btn = window._dwell_buttons.regions[0]
        ux = (undo_btn.x_min + undo_btn.x_max) / 2.0
        uy = (undo_btn.y_min + undo_btn.y_max) / 2.0

        # Begin INKING inside ROI, then glide up into top outer belt while still INKING:
        # mid-stroke lock must block Undo hover/trigger so strokes are never cut off mid-write.
        window.process_tracking_result(_tracking_result(1.0, (0.45, 0.45)))
        QTest.keyPress(window, Qt.Key.Key_Space)
        window.process_tracking_result(_tracking_result(1.1, (0.45, 0.45)))
        window.process_tracking_result(_tracking_result(1.3, (ux, uy)))
        dwell_state = window.camera_view.dwell_button_state
        assert dwell_state is not None
        assert dwell_state.hovered_id is None
        assert dwell_state.suppress_ink is False

        QTest.keyRelease(window, Qt.Key.Key_Space)
        done = window.process_tracking_result(_tracking_result(1.4, (0.50, 0.50)))
        assert done is not None and len(done.completed_strokes) == 1

        # Now pen is up: pointing into top outer belt (OUT_OF_RANGE raw_frame_point) activates
        # Undo dwell WITHOUT wiping completed strokes from the interaction buffer.
        belt_out = TrackingResult(
            state=TrackingState.OUT_OF_RANGE,
            handedness=Handedness.RIGHT,
            raw_frame_point=(ux, uy),
            frame_point=None,
            roi_point=None,
            landmarks=None,
            timestamp=2.0,
        )
        window.process_tracking_result(belt_out)
        assert window.camera_view.dwell_button_state is not None
        assert window.camera_view.dwell_button_state.hovered_id == undo_btn.button_id
        assert window.interaction_snapshot is not None
        assert len(window.interaction_snapshot.completed_strokes) == 1

        # Completing 0.5s dwell triggers Undo on that single completed stroke cleanly.
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.OUT_OF_RANGE,
                handedness=Handedness.RIGHT,
                raw_frame_point=(ux, uy),
                frame_point=None,
                roi_point=None,
                landmarks=None,
                timestamp=2.55,
            )
        )
        assert window.interaction_snapshot is not None
        assert window.interaction_snapshot.completed_strokes == ()
    finally:
        window.close()
        qt_app.processEvents()


def test_flexible_lab_query_touchless_copy_and_experiment_hud_lifecycle(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    """Long free-form text activates Copy+New dwell, and Experiment HUD syncs with phases."""
    from PyQt6.QtWidgets import QApplication

    from airwriting.experiment.runner_session import RunnerSession, RunnerState
    from airwriting.experiment.telemetry import TelemetryCsvWriter
    from airwriting.recognition.base import Prediction
    from airwriting.ui.lab_lookup import LAB_COPY_BUTTON_ID

    class StubRecognizer:
        def predict_top_k(self, sample: object, k: int = 3) -> list[Prediction]:
            del sample, k
            return [Prediction("0", 90.0)]

    config = load_config()
    session = RunnerSession(
        config,
        recognizer=StubRecognizer(),
        official_writer=TelemetryCsvWriter(tmp_path / "official.csv"),
    )
    window = MainWindow(config, experiment_session=session, auto_start=False)
    window.show()
    qt_app.processEvents()
    try:
        # 1. Arbitrary >4 char text shows in full, neutral unmatched notice, Copy + New Lookup dwell
        window.append_character("LAB2026")
        assert window.lab_lookup_panel.query_display_label.text() == "LAB2026"
        assert window.lab_lookup_panel.is_not_found is True
        lab_state = window.camera_view.lab_dwell_state
        assert lab_state is not None and lab_state.button_state is not None
        copy_reg = next(
            r for r in lab_state.button_state.regions if r.button_id == LAB_COPY_BUTTON_ID
        )
        cx = (copy_reg.x_min + copy_reg.x_max) / 2.0
        cy = (copy_reg.y_min + copy_reg.y_max) / 2.0
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.OUT_OF_RANGE,
                handedness=Handedness.RIGHT,
                raw_frame_point=(cx, cy),
                frame_point=None,
                roi_point=None,
                landmarks=None,
                timestamp=1.0,
            )
        )
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.OUT_OF_RANGE,
                handedness=Handedness.RIGHT,
                raw_frame_point=(cx, cy),
                frame_point=None,
                roi_point=None,
                landmarks=None,
                timestamp=1.6,
            )
        )
        clipboard = QApplication.clipboard()
        assert clipboard is not None
        assert clipboard.text() == "LAB2026"
        assert "Đã sao chép" in window.camera_view.feedback_banner

        # 2. Experiment Runner sets ExperimentTargetHud in WARM_UP and clears on mode exit
        window.experiment_mode_button.click()
        qt_app.processEvents()
        assert window.camera_view.experiment_hud is None
        window.experiment_runner_widget.start_button.click()
        assert session.state is RunnerState.PRE_BLOCK
        window.experiment_runner_widget.begin_block_button.click()
        assert session.state is RunnerState.WARM_UP
        assert window.is_facilitator_drawer_open is False
        hud = window.camera_view.experiment_hud
        assert hud is not None
        assert hud.target_char == session.view.target_char
        assert hud.phase_label == "Làm quen"

        window.demo_mode_button.click()
        qt_app.processEvents()
        assert window.camera_view.experiment_hud is None
    finally:
        window.close()
        qt_app.processEvents()


def test_main_window_gorilla_arm_warning_and_adaptive_confusion_xai(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
    from airwriting.recognition.base import Prediction

    class ZeroAmbiguousRecognizer:
        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample
            return [
                Prediction(label="0", confidence=54.0),
                Prediction(label="O", confidence=41.0),
                Prediction(label="Q", confidence=5.0),
            ][:k]

    window = MainWindow(
        load_config(),
        recognizer=ZeroAmbiguousRecognizer(),
        auto_start=False,
    )
    window.show()
    qt_app.processEvents()

    try:
        # 1. Gorilla Arm monitor triggers soft rest banner after 25s continuous hand presence
        ts = 0.0
        for _ in range(7):  # 6 steps * 4.5s = 27.0s (each dt <= max_dt_s=5.0)
            window.process_tracking_result(_tracking_result(ts, (0.50, 0.50)))
            ts += 4.5
        assert window.fatigue_status.should_suggest_rest is True
        assert "nghỉ" in window.camera_view.fatigue_banner.lower()

        # Resting outside ROI for >= 2.5s clears banner cleanly
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.OUT_OF_RANGE,
                handedness=None,
                raw_frame_point=None,
                frame_point=None,
                roi_point=None,
                landmarks=None,
                timestamp=ts + 3.0,
            )
        )
        assert window.fatigue_status.should_suggest_rest is False
        assert window.camera_view.fatigue_banner == ""

        # 2. Replacing '0' -> 'O' twice triggers personalized adaptive note in XAI panel
        sample = CharacterSample(
            label=None,
            writer_id="tester",
            mechanism="M2_gesture",
            roi_size=(640, 480),
            strokes=(
                Stroke(
                    points=(
                        TrajectoryPoint(0.50, 0.25, 0.0),
                        TrajectoryPoint(0.30, 0.50, 0.1),
                        TrajectoryPoint(0.50, 0.75, 0.2),
                        TrajectoryPoint(0.70, 0.50, 0.3),
                    )
                ),
            ),
        )
        window._recognize_committed_sample(sample)
        assert window.select_prediction_rank(1) is True
        assert window.confusion_tracker.pair_count("0", "O") == 1

        window._recognize_committed_sample(sample)
        assert window.select_prediction_rank(1) is True
        assert window.confusion_tracker.pair_count("0", "O") == 2

        window._recognize_committed_sample(sample)
        assert "'0' → 'O'" in window.xai_panel.guidance_text
    finally:
        window.close()
        qt_app.processEvents()


def test_kiosk_chemical_dossier_tabs_prefix_ambiguity_history_incompatibility_and_earcons(
    qt_app: QCoreApplication,
) -> None:
    """End-to-end test for alias lookup, Kiosk Dossier tabs, ambiguity, history, and earcons."""
    from PyQt6.QtWidgets import QPushButton

    from airwriting.core.tracking import TrackingResult
    from airwriting.ui.earcons import EarconEvent, EarconPlayer
    from airwriting.ui.lab_lookup import (
        LAB_TAB_FIRST_AID_ID,
        LAB_TAB_SAFETY_ID,
        LabDossierTab,
    )

    class RecordingBackend:
        def __init__(self) -> None:
            self.events: list[EarconEvent] = []

        def play(self, event: EarconEvent, pcm_data: bytes, sample_rate: int) -> None:
            del pcm_data, sample_rate
            self.events.append(event)

    audio_backend = RecordingBackend()
    earcons = EarconPlayer(backend=audio_backend, enabled=True)
    config = load_config()
    window = MainWindow(
        config,
        interaction_mechanism=M3SpacebarMechanism(config),
        earcon_player=earcons,
        auto_start=False,
    )
    window.show()
    qt_app.processEvents()

    try:
        frame = QImage(640, 480, QImage.Format.Format_RGB888)
        frame.fill(0)
        window.camera_view.set_frame(frame)

        # 1. Alias lookup ('ACETONE' -> ACE99) opens Kiosk Dossier Overlay & auto-collapses XAI
        window.append_character("ACETONE")
        assert window.active_dossier_record is not None
        assert window.active_dossier_record.code == "ACE99"
        assert window.active_dossier_tab is LabDossierTab.OVERVIEW
        assert window.camera_view.chemical_dossier is not None
        assert window.camera_view.chemical_dossier_rect() is not None
        assert window.xai_panel.is_expanded is False
        assert audio_backend.events[-1] is EarconEvent.LOOKUP_DANGER
        assert [rec.code for rec in window.session_lookup_history] == ["ACE99"]
        # Read-only history tray adds zero visible QPushButtons to Demo Mode
        assert [
            btn for btn in window.lab_lookup_panel.findChildren(QPushButton) if btn.isVisible()
        ] == []

        # Paint & grab at normal size and compact size without errors
        window.camera_view.grab()
        window.camera_view.resize(480, 360)
        window.camera_view.grab()

        # 2. ROI ink is suppressed while Kiosk Dossier Overlay is open
        QTest.keyPress(window, Qt.Key.Key_Space)
        snap_suppressed = window.process_tracking_result(
            TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=(0.45, 0.45),
                frame_point=(0.45, 0.45),
                roi_point=(0.45, 0.45),
                landmarks=None,
                timestamp=1.0,
            )
        )
        QTest.keyRelease(window, Qt.Key.Key_Space)
        assert snap_suppressed is not None
        assert snap_suppressed.active_stroke == ()
        assert snap_suppressed.completed_strokes == ()

        # 3. Touchless Dwell switches to '2. An toàn', mouse click switches to '3. Sơ cứu'
        dwell_state = window.camera_view.lab_dwell_state
        assert dwell_state is not None and dwell_state.button_state is not None
        tab2 = next(r for r in dwell_state.button_state.regions if r.button_id == LAB_TAB_SAFETY_ID)
        t2x, t2y = (tab2.x_min + tab2.x_max) / 2.0, (tab2.y_min + tab2.y_max) / 2.0
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.OUT_OF_RANGE,
                handedness=Handedness.RIGHT,
                raw_frame_point=(t2x, t2y),
                frame_point=None,
                roi_point=None,
                landmarks=None,
                timestamp=2.0,
            )
        )
        window.process_tracking_result(
            TrackingResult(
                state=TrackingState.OUT_OF_RANGE,
                handedness=Handedness.RIGHT,
                raw_frame_point=(t2x, t2y),
                frame_point=None,
                roi_point=None,
                landmarks=None,
                timestamp=2.6,
            )
        )
        assert window.active_dossier_tab is LabDossierTab.SAFETY
        assert window.camera_view.chemical_dossier is not None
        assert window.camera_view.chemical_dossier.active_tab is LabDossierTab.SAFETY
        window.camera_view.grab()

        tab3 = next(
            r for r in dwell_state.button_state.regions if r.button_id == LAB_TAB_FIRST_AID_ID
        )
        t3_pos = window.camera_view.frame_point_to_widget_pos(
            (tab3.x_min + tab3.x_max) / 2.0,
            (tab3.y_min + tab3.y_max) / 2.0,
        )
        assert t3_pos is not None
        QTest.mouseClick(window.camera_view, Qt.MouseButton.LeftButton, pos=QPoint(*t3_pos))
        assert window.active_dossier_tab is LabDossierTab.FIRST_AID
        window.camera_view.grab()

        # Tab key cycles back to OVERVIEW; Esc starts new lookup and restores XAI
        QTest.keyClick(window.camera_view, Qt.Key.Key_Tab)
        assert window.active_dossier_tab is LabDossierTab.OVERVIEW
        window._handle_escape_shortcut()
        assert window.active_dossier_record is None
        assert window.camera_view.chemical_dossier is None
        assert window.xai_panel.is_expanded is True

        # 4. Prefix-ambiguous 'H2O' keeps overlay closed & puts DIH2O first; '2' opens H2O2
        window.append_character("H2O")
        assert window.active_dossier_record is None
        assert window.camera_view.chemical_dossier is None
        assert window.lab_lookup_panel.suggestions[0].code == "DIH2O"
        window.append_character("2")
        assert window.active_dossier_record is not None
        assert window.active_dossier_record.code == "H2O2"
        # H2O2 (oxidizer) is incompatible with ACE99 (flammable_organic) in history!
        assert any(a.other_code == "ACE99" for a in window.active_incompatibilities)
        assert audio_backend.events[-1] is EarconEvent.INCOMPATIBILITY_ALERT
        window.camera_view.grab()

        # 5. Facilitator Drawer 'Xóa nhật ký phiên' clears history & active incompatibility banner
        window.facilitator_drawer_button.click()
        qt_app.processEvents()
        window.clear_history_button.click()
        qt_app.processEvents()
        assert window.session_lookup_history == ()
        assert window.active_incompatibilities == ()
        assert window.camera_view.chemical_dossier is not None
        assert window.camera_view.chemical_dossier.incompatibilities == ()
    finally:
        window.close()
        qt_app.processEvents()


def test_experiment_runner_timer_and_render_skip_redundant_work_while_writing(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from airwriting.core.trajectory import CharacterSample
    from airwriting.experiment.runner_session import RunnerState
    from airwriting.recognition.base import Prediction
    from airwriting.ui.main_window import AppMode

    class TargetRecognizer:
        def __init__(self) -> None:
            self.window: MainWindow | None = None

        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample, k
            assert self.window is not None
            session = self.window.experiment_session()
            assert session is not None
            return [Prediction(session.view.target_char, 95.0)]

    config = load_config(overrides={"experiment": {"rest_duration_s": 120.0}})
    recognizer = TargetRecognizer()
    window = MainWindow(config, auto_start=False)
    recognizer.window = window

    t = 0.0
    session = window.configure_experiment(
        tmp_path / "telemetry.csv",
        recognizer=recognizer,
        mechanisms=None,
        clock=lambda: t,
    )

    window.show()
    runner = window.experiment_runner_widget
    try:
        window.experiment_mode_button.click()
        qt_app.processEvents()
        assert window.app_mode is AppMode.EXPERIMENT_RUNNER
        assert window._mechanism_selector_widget.isVisible() is False
        assert session.view.state is RunnerState.SETUP
        assert not window._runner_timer.isActive()

        runner.participant_input.setText("P05")
        runner.start_button.click()
        assert session.view.state is RunnerState.PRE_BLOCK
        assert not window._runner_timer.isActive()

        runner.pre_borg_form.set_value(2.0)
        runner.pre_borg_form.submit_button.click()
        runner.begin_block_button.click()
        assert session.view.state is RunnerState.WARM_UP
        assert not window._runner_timer.isActive()

        # Repeatedly refreshing unchanged active-trial view skips layout & CSS repolish
        invalidate_calls = 0
        orig_invalidate = runner._phase_stack._invalidate_ancestors

        def counted_invalidate() -> None:
            nonlocal invalidate_calls
            invalidate_calls += 1
            orig_invalidate()

        stylesheet_calls = 0
        orig_set_stylesheet = runner.message_label.setStyleSheet

        def counted_set_stylesheet(css: str) -> None:
            nonlocal stylesheet_calls
            stylesheet_calls += 1
            orig_set_stylesheet(css)

        runner._phase_stack._invalidate_ancestors = counted_invalidate  # type: ignore[method-assign]
        runner.message_label.setStyleSheet = counted_set_stylesheet  # type: ignore[method-assign]
        for _ in range(5):
            runner.set_view_state(session.view)
            window._tick_runner()
        assert invalidate_calls == 0
        assert stylesheet_calls == 0

        # Complete all 20 trials in Block 1 (4 warm-up + 16 formal) -> POST_BLOCK with rest timer
        for idx in range(20):
            if idx == 4:
                assert session.view.state is RunnerState.FORMAL_CODES
                assert not window._runner_timer.isActive()
            t += 0.1
            window.process_tracking_result(_tracking_result(t, (0.3, 0.3)))
            QTest.keyPress(window, Qt.Key.Key_Space)
            t += 0.05
            window.process_tracking_result(_tracking_result(t, (0.3, 0.3)))
            t += 0.1
            window.process_tracking_result(_tracking_result(t, (0.6, 0.6)))
            QTest.keyRelease(window, Qt.Key.Key_Space)
            t += 0.1
            window.process_tracking_result(_tracking_result(t, (0.6, 0.6)))
            QTest.keyPress(window, Qt.Key.Key_Return)
            t += 0.1
            window.process_tracking_result(_tracking_result(t, (0.6, 0.6)))

        assert session.view.state is RunnerState.POST_BLOCK
        assert window._runner_timer.isActive()

        # Submit Borg + NASA-TLX partway through rest -> enters REST_NEXT_BLOCK with active timer
        t += 10.0
        window._tick_runner()
        assert window._runner_timer.isActive()
        runner.post_borg_form.set_value(3.0)
        runner.post_borg_form.submit_button.click()
        for key in runner.nasa_tlx_form.sliders:
            runner.nasa_tlx_form.set_value(key, 30.0)
        runner.nasa_tlx_form.submit_button.click()
        assert session.view.state is RunnerState.REST_NEXT_BLOCK
        assert window._runner_timer.isActive()

        # Switching away from Experiment Mode stops timer; returning restarts it during rest
        window.demo_mode_button.click()
        assert not window._runner_timer.isActive()
        window.experiment_mode_button.click()
        assert window._runner_timer.isActive()

        # Rest expires -> transitions to PRE_BLOCK and stops timer automatically
        t += 110.0
        window._tick_runner()
        assert session.view.state is RunnerState.PRE_BLOCK
        assert session.view.rest_remaining_s == 0.0
        assert not window._runner_timer.isActive()

        # Default M2-only session keeps _runner_timer inactive throughout (no inter-block rest)
        m2_session = window.configure_experiment(
            tmp_path / "m2_telemetry.csv",
            recognizer=recognizer,
            clock=lambda: t,
        )
        assert m2_session.mechanisms == ("M2",)
        assert not window._runner_timer.isActive()
        runner.participant_input.setText("P01")
        runner.start_button.click()
        assert not window._runner_timer.isActive()
    finally:
        window.close()
        qt_app.processEvents()


def test_experiment_m2_rewrite_hud_and_continuous_debouncer_flow(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from airwriting.core.trajectory import CharacterSample
    from airwriting.interaction.hand_pose import HandPose
    from airwriting.recognition.base import Prediction
    from airwriting.ui.main_window import AppMode

    class QueuedRecognizer:
        def __init__(self) -> None:
            self.window: MainWindow | None = None
            self.labels: list[str] = []

        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del sample, k
            assert self.window is not None
            session = self.window.experiment_session()
            assert session is not None
            label = self.labels.pop(0) if self.labels else session.view.target_char
            return [Prediction(label, 92.0)]

    config = load_config()
    recognizer = QueuedRecognizer()
    window = MainWindow(config, auto_start=False)
    recognizer.window = window

    t = 0.0
    session = window.configure_experiment(
        tmp_path / "telemetry.csv",
        recognizer=recognizer,
        clock=lambda: t,
    )
    window.show()
    runner = window.experiment_runner_widget
    try:
        window.experiment_mode_button.click()
        assert window.app_mode is AppMode.EXPERIMENT_RUNNER
        runner.participant_input.setText("P01")
        runner.start_button.click()
        runner.pre_borg_form.set_value(1.0)
        runner.pre_borg_form.submit_button.click()
        runner.begin_block_button.click()

        first_target = session.view.target_char
        wrong_label = next(c for c in config.characters.all_labels if c != first_target)
        recognizer.labels = [wrong_label]

        def _pose_res(ts: float, pt: tuple[float, float], kind: str) -> TrackingResult:
            if kind == "pinch":
                hand = _pose_hand(Handedness.RIGHT, pinch=True)
            elif kind == "open_palm":
                hand = _pose_hand(
                    Handedness.RIGHT,
                    thumb=True,
                    index=True,
                    middle=True,
                    ring=True,
                    pinky=True,
                )
            else:
                hand = _pose_hand(Handedness.RIGHT, index=True)
            return TrackingResult(
                state=TrackingState.HOVER,
                handedness=Handedness.RIGHT,
                raw_frame_point=pt,
                frame_point=pt,
                roi_point=pt,
                landmarks=hand.landmarks,
                timestamp=ts,
            )

        def _commit_m2() -> None:
            nonlocal t
            t += 0.10
            window.process_tracking_result(_pose_res(t, (0.30, 0.35), "pinch"))
            t += config.m2_gesture.debounce_s + 0.05
            window.process_tracking_result(_pose_res(t, (0.30, 0.35), "pinch"))
            t += 0.15
            window.process_tracking_result(_pose_res(t, (0.60, 0.60), "pinch"))
            t += 0.05
            window.process_tracking_result(_pose_res(t, (0.60, 0.60), "released"))
            t += config.m2_gesture.debounce_s + 0.05
            window.process_tracking_result(_pose_res(t, (0.60, 0.60), "released"))
            t += 0.05
            window.process_tracking_result(_pose_res(t, (0.60, 0.60), "open_palm"))
            t += config.m2_gesture.debounce_s + 0.05
            window.process_tracking_result(_pose_res(t, (0.60, 0.60), "open_palm"))
            t += config.m2_gesture.commit_hold_s + 0.05
            window.process_tracking_result(_pose_res(t, (0.60, 0.60), "open_palm"))

        # 1. Wrong prediction enters awaiting_rewrite and shows clear red HUD mentioning R
        _commit_m2()
        assert session.awaiting_rewrite is True
        err_hud = window.camera_view.experiment_hud
        assert err_hud is not None
        assert err_hud.status_kind == "error"
        assert "R" in err_hud.status_text

        # Pressing R unlocks ink and immediately refreshes camera HUD back to neutral
        QTest.keyPress(window, Qt.Key.Key_R)
        assert session.awaiting_rewrite is False
        rewritten_hud = window.camera_view.experiment_hud
        assert rewritten_hud is not None
        assert rewritten_hud.status_kind == "neutral"
        assert rewritten_hud.attempt_text == "Lần thử 2/3"

        # 2. Correct M2 commit preserves mechanism debouncer & snapshot (no unnecessary reset)
        _commit_m2()
        assert session.awaiting_rewrite is False
        assert session.view.target_char != first_target
        assert window.interaction_snapshot is not None
        assert window.interaction_snapshot.state is InteractionState.COMMITTED
        assert window.interaction_mechanism is not None
        assert window.interaction_mechanism._debouncer.stable_pose is HandPose.OPEN_PALM
    finally:
        window.close()
        qt_app.processEvents()
