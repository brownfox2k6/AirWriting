"""Unit tests for HandTracker and MediaPipeHandDetector boundaries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mediapipe.tasks.python.vision import RunningMode
from numpy.typing import NDArray

from airwriting.config import OneEuroConfig, ROIConfig
from airwriting.core.camera import Handedness
from airwriting.core.tracking import (
    INDEX_FINGER_TIP,
    DetectedHand,
    HandTracker,
    MediaPipeHandDetector,
    TrackingState,
    build_hand_landmarker_options,
    ensure_hand_model,
    interpret_handedness,
)


def _make_landmarks(
    index_tip: tuple[float, float], z: float = 0.0
) -> tuple[tuple[float, float, float], ...]:
    points = [(0.5, 0.5, z) for _ in range(21)]
    points[INDEX_FINGER_TIP] = (index_tip[0], index_tip[1], z)
    return tuple(points)


class FakeHandDetector:
    """In-memory HandDetector test double for deterministic tracking tests."""

    def __init__(self) -> None:
        self.hands: list[DetectedHand] = []
        self.closed = False
        self.timestamps_ms: list[int] = []

    def detect(self, rgb_frame: NDArray[np.uint8], timestamp_ms: int) -> list[DetectedHand]:
        self.timestamps_ms.append(timestamp_ms)
        return list(self.hands)

    def close(self) -> None:
        self.closed = True


def _blank_frame() -> NDArray[np.uint8]:
    return np.zeros((32, 32, 3), dtype=np.uint8)


def test_hand_tracker_normalizes_index_tip_inside_roi_to_state_1_hover() -> None:
    roi = ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85)
    one_euro = OneEuroConfig(enabled=True, min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    detector = FakeHandDetector()
    landmarks = _make_landmarks((0.5, 0.5))
    detector.hands = [DetectedHand(handedness=Handedness.RIGHT, score=0.95, landmarks=landmarks)]

    tracker = HandTracker(detector, roi, one_euro, dominant_hand=Handedness.RIGHT)
    result = tracker.process_frame(_blank_frame(), timestamp=1.0)

    assert result.state is TrackingState.HOVER
    assert TrackingState.HOVER.display_label == "State 1: Hover"
    assert result.handedness is Handedness.RIGHT
    assert result.raw_frame_point == (0.5, 0.5)
    assert result.frame_point == (0.5, 0.5)
    assert result.roi_point == (0.5, 0.5)
    assert result.landmarks == landmarks
    assert detector.timestamps_ms == [1000]


def test_hand_tracker_ignores_non_dominant_hand_and_low_score_detections() -> None:
    roi = ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85)
    one_euro = OneEuroConfig(enabled=False, min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    detector = FakeHandDetector()
    detector.hands = [
        DetectedHand(
            handedness=Handedness.LEFT,
            score=0.99,
            landmarks=_make_landmarks((0.5, 0.5)),
        ),
        DetectedHand(
            handedness=Handedness.RIGHT,
            score=0.25,
            landmarks=_make_landmarks((0.4, 0.4)),
        ),
    ]

    tracker = HandTracker(
        detector,
        roi,
        one_euro,
        dominant_hand=Handedness.RIGHT,
        min_hand_score=0.5,
    )
    result = tracker.process_frame(_blank_frame(), timestamp=1.0)

    assert result.state is TrackingState.OUT_OF_RANGE
    assert TrackingState.OUT_OF_RANGE.display_label == "State 0: Ngoài vùng"
    assert result.frame_point is None
    assert result.roi_point is None
    assert result.landmarks is None


def test_hand_tracker_transitions_to_state_0_outside_roi_and_resets_filter_on_reentry() -> None:
    roi = ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85)
    one_euro = OneEuroConfig(enabled=True, min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    detector = FakeHandDetector()
    tracker = HandTracker(detector, roi, one_euro, dominant_hand=Handedness.RIGHT)

    # Frame 1: enter at bottom-left inside ROI (0.29, 0.29 -> roi (0.2, 0.2))
    detector.hands = [
        DetectedHand(
            handedness=Handedness.RIGHT,
            score=0.9,
            landmarks=_make_landmarks((0.29, 0.29)),
        )
    ]
    r1 = tracker.process_frame(_blank_frame(), timestamp=1.0)
    assert r1.state is TrackingState.HOVER
    assert r1.frame_point == (0.29, 0.29)

    # Frame 2: exit ROI (0.05, 0.05) -> State 0, preserving raw_frame_point and landmarks
    outside_landmarks = _make_landmarks((0.05, 0.05))
    detector.hands = [
        DetectedHand(handedness=Handedness.RIGHT, score=0.9, landmarks=outside_landmarks)
    ]
    r2 = tracker.process_frame(_blank_frame(), timestamp=1.03)
    assert r2.state is TrackingState.OUT_OF_RANGE
    assert r2.raw_frame_point == (0.05, 0.05)
    assert r2.landmarks == outside_landmarks
    assert r2.frame_point is None
    assert r2.roi_point is None

    # Frame 3: re-enter far away at (0.71, 0.71 -> roi (0.8, 0.8)); reset avoids drag from 0.29
    detector.hands = [
        DetectedHand(
            handedness=Handedness.RIGHT,
            score=0.9,
            landmarks=_make_landmarks((0.71, 0.71)),
        )
    ]
    r3 = tracker.process_frame(_blank_frame(), timestamp=1.06)
    assert r3.state is TrackingState.HOVER
    assert r3.frame_point is not None
    assert r3.roi_point is not None
    assert r3.roi_point[0] == pytest.approx(0.8)
    assert r3.roi_point[1] == pytest.approx(0.8)


def test_hand_tracker_switches_dominant_hand_immediately_and_resets_filter() -> None:
    roi = ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85)
    one_euro = OneEuroConfig(enabled=True, min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    detector = FakeHandDetector()
    tracker = HandTracker(detector, roi, one_euro, dominant_hand=Handedness.RIGHT)

    detector.hands = [
        DetectedHand(
            handedness=Handedness.RIGHT, score=0.95, landmarks=_make_landmarks((0.22, 0.22))
        ),
        DetectedHand(
            handedness=Handedness.LEFT, score=0.92, landmarks=_make_landmarks((0.78, 0.78))
        ),
    ]
    right_res = tracker.process_frame(_blank_frame(), timestamp=1.0)
    assert right_res.handedness is Handedness.RIGHT
    assert right_res.roi_point is not None and right_res.roi_point[0] < 0.2

    tracker.set_dominant_hand(Handedness.LEFT)
    assert tracker.dominant_hand is Handedness.LEFT
    left_res = tracker.process_frame(_blank_frame(), timestamp=1.03)
    assert left_res.state is TrackingState.HOVER
    assert left_res.handedness is Handedness.LEFT
    assert left_res.roi_point is not None
    assert left_res.roi_point[0] == pytest.approx(0.9)


def test_hand_tracker_one_euro_enabled_flag_toggles_jitter_filtering() -> None:
    roi = ROIConfig(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0)
    detector = FakeHandDetector()

    raw_tracker = HandTracker(
        detector,
        roi,
        OneEuroConfig(enabled=False, min_cutoff=1.0, beta=0.05, d_cutoff=1.0),
    )
    smoothed_tracker = HandTracker(
        detector,
        roi,
        OneEuroConfig(enabled=True, min_cutoff=1.0, beta=0.05, d_cutoff=1.0),
    )

    raw_xs: list[float] = []
    smooth_xs: list[float] = []
    for idx in range(30):
        x = 0.5 + (0.02 if idx % 2 == 0 else -0.02)
        detector.hands = [
            DetectedHand(
                handedness=Handedness.RIGHT,
                score=0.95,
                landmarks=_make_landmarks((x, 0.5)),
            )
        ]
        raw_pt = raw_tracker.process_frame(_blank_frame(), timestamp=idx / 30.0).roi_point
        smooth_pt = smoothed_tracker.process_frame(_blank_frame(), timestamp=idx / 30.0).roi_point
        assert raw_pt is not None and smooth_pt is not None
        raw_xs.append(raw_pt[0])
        smooth_xs.append(smooth_pt[0])

    assert raw_xs[-1] == pytest.approx(0.48)
    assert max(abs(val - 0.5) for val in smooth_xs[15:]) < 0.008

    raw_tracker.close()
    assert detector.closed is True


def test_interpret_handedness_accounts_for_mirrored_frames() -> None:
    assert interpret_handedness("Left", mirrored=True) is Handedness.RIGHT
    assert interpret_handedness("Right", mirrored=True) is Handedness.LEFT
    assert interpret_handedness("Right", mirrored=False) is Handedness.RIGHT
    assert interpret_handedness("Left", mirrored=False) is Handedness.LEFT

    with pytest.raises(ValueError):
        interpret_handedness("Unknown", mirrored=True)


def test_build_hand_landmarker_options_enforces_single_hand_video_mode(tmp_path: Path) -> None:
    model_file = tmp_path / "hand_landmarker.task"
    model_file.write_bytes(b"stub")

    options = build_hand_landmarker_options(
        model_file,
        min_detection_confidence=0.6,
        min_presence_confidence=0.55,
        min_tracking_confidence=0.65,
    )

    assert options.num_hands == 1
    assert options.running_mode == RunningMode.VIDEO
    assert options.base_options.model_asset_path == str(model_file)
    assert options.min_hand_detection_confidence == pytest.approx(0.6)
    assert options.min_hand_presence_confidence == pytest.approx(0.55)
    assert options.min_tracking_confidence == pytest.approx(0.65)


def test_ensure_hand_model_returns_existing_path_or_raises_when_missing(tmp_path: Path) -> None:
    missing = tmp_path / "missing.task"
    with pytest.raises(FileNotFoundError):
        ensure_hand_model(missing, auto_download=False)

    existing = tmp_path / "hand_landmarker.task"
    existing.write_bytes(b"model-bytes")
    assert ensure_hand_model(existing, auto_download=False) == existing


def test_mediapipe_hand_detector_enforces_monotonic_timestamps_and_maps_results() -> None:
    class FakeLandmarker:
        def __init__(self) -> None:
            self.timestamps_ms: list[int] = []
            self.closed = False

        def detect_for_video(self, mp_image: object, timestamp_ms: int) -> SimpleNamespace:
            self.timestamps_ms.append(timestamp_ms)
            landmarks = [
                SimpleNamespace(x=0.35 if idx == INDEX_FINGER_TIP else 0.5, y=0.65, z=-0.01)
                for idx in range(21)
            ]
            return SimpleNamespace(
                handedness=[[SimpleNamespace(category_name="Left", score=0.91)]],
                hand_landmarks=[landmarks],
            )

        def close(self) -> None:
            self.closed = True

    fake_lm = FakeLandmarker()
    detector = MediaPipeHandDetector(mirrored=True, landmarker=fake_lm)
    frame = np.zeros((24, 24, 3), dtype=np.uint8)

    hands_1 = detector.detect(frame, timestamp_ms=100)
    detector.detect(frame, timestamp_ms=100)
    detector.detect(frame, timestamp_ms=95)

    assert fake_lm.timestamps_ms == [100, 101, 102]
    assert len(hands_1) == 1
    assert hands_1[0].handedness is Handedness.RIGHT
    assert hands_1[0].score == pytest.approx(0.91)
    assert hands_1[0].index_tip == pytest.approx((0.35, 0.65))

    detector.close()
    assert fake_lm.closed is True


def test_mediapipe_hand_detector_downscales_widescreen_frames_to_640px_for_speed() -> None:
    class InspectingLandmarker:
        def __init__(self) -> None:
            self.image_shapes: list[tuple[int, int]] = []

        def detect_for_video(self, mp_image: Any, timestamp_ms: int) -> SimpleNamespace:
            del timestamp_ms
            w = int(mp_image.width)
            h = int(mp_image.height)
            self.image_shapes.append((w, h))
            landmarks = [
                SimpleNamespace(x=0.4 if idx == INDEX_FINGER_TIP else 0.5, y=0.6, z=0.0)
                for idx in range(21)
            ]
            return SimpleNamespace(
                handedness=[[SimpleNamespace(category_name="Left", score=0.95)]],
                hand_landmarks=[landmarks],
            )

        def close(self) -> None:
            pass

    lm = InspectingLandmarker()
    detector = MediaPipeHandDetector(mirrored=True, landmarker=lm)
    hd_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    hands = detector.detect(hd_frame, timestamp_ms=50)

    assert lm.image_shapes == [(640, 360)]
    assert len(hands) == 1
    assert hands[0].index_tip == pytest.approx((0.4, 0.6))


def test_hand_tracker_auto_resets_detector_after_rest_and_recovers_detection() -> None:
    """Prolonged rest after writing resets a stuck VIDEO landmarker so return is detected."""

    class StuckAfterLeaveLandmarker:
        def __init__(self, *, goes_dead_after_leave: bool) -> None:
            self.goes_dead_after_leave = goes_dead_after_leave
            self.timestamps_ms: list[int] = []
            self.closed = False
            self._saw_hand = False
            self._dead = False

        def detect_for_video(self, mp_image: object, timestamp_ms: int) -> SimpleNamespace:
            del mp_image
            self.timestamps_ms.append(timestamp_ms)
            hand_present = timestamp_ms < 500 or timestamp_ms >= 3500
            # Note: once recreated after reset, timestamps start at 0 again
            if self.goes_dead_after_leave:
                if timestamp_ms < 500:
                    self._saw_hand = True
                elif self._saw_hand:
                    self._dead = True
                if self._dead:
                    return SimpleNamespace(handedness=[], hand_landmarks=[])
            if not hand_present and self.goes_dead_after_leave:
                return SimpleNamespace(handedness=[], hand_landmarks=[])
            landmarks = [
                SimpleNamespace(x=0.5 if idx == INDEX_FINGER_TIP else 0.5, y=0.5, z=0.0)
                for idx in range(21)
            ]
            return SimpleNamespace(
                handedness=[[SimpleNamespace(category_name="Left", score=0.92)]],
                hand_landmarks=[landmarks],
            )

        def close(self) -> None:
            self.closed = True

    created: list[StuckAfterLeaveLandmarker] = []

    def _factory() -> StuckAfterLeaveLandmarker:
        lm = StuckAfterLeaveLandmarker(goes_dead_after_leave=(len(created) == 0))
        created.append(lm)
        return lm

    detector = MediaPipeHandDetector(mirrored=True, landmarker_factory=_factory)
    tracker = HandTracker(
        detector,
        ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85),
        OneEuroConfig(enabled=False, min_cutoff=1.0, beta=0.05, d_cutoff=1.0),
        dominant_hand=Handedness.RIGHT,
        idle_reset_s=3.0,
        periodic_reset_s=12.0,
    )
    frame = _blank_frame()

    # 1. Active writing (t = 100.0 .. 100.4s) -> hand tracked, no resets.
    r_write = tracker.process_frame(frame, timestamp=100.0)
    assert r_write.state is TrackingState.HOVER
    assert detector.reset_count == 0

    # 2. User rests hand away for < 3.0s -> still no premature reset.
    r_away_1 = tracker.process_frame(frame, timestamp=100.6)
    assert r_away_1.state is TrackingState.OUT_OF_RANGE
    r_away_2 = tracker.process_frame(frame, timestamp=102.9)
    assert r_away_2.state is TrackingState.OUT_OF_RANGE
    assert detector.reset_count == 0
    assert created[0].closed is False

    # 3. Crossing >= 3.0s rest triggers self-healing reset on worker thread.
    r_away_3 = tracker.process_frame(frame, timestamp=103.6)
    assert r_away_3.state is TrackingState.OUT_OF_RANGE
    assert detector.reset_count == 1
    assert created[0].closed is True

    # 4. Hand returns -> fresh landmarker #2 initializes with 0-based ts and detects immediately.
    r_return = tracker.process_frame(frame, timestamp=104.0)
    assert r_return.state is TrackingState.HOVER
    assert len(created) == 2
    assert created[1].timestamps_ms[0] == 0


def test_hand_tracker_resets_on_non_dominant_lock_periodic_idle_and_handedness_switch() -> None:
    """Tracker resets when stuck on non-dominant hand, on periodic idle, and on hand switch."""

    class NonDominantLandmarker:
        def __init__(self) -> None:
            self.closed = False

        def detect_for_video(self, mp_image: object, timestamp_ms: int) -> SimpleNamespace:
            del mp_image, timestamp_ms
            landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
            return SimpleNamespace(
                handedness=[[SimpleNamespace(category_name="Right", score=0.95)]],
                hand_landmarks=[landmarks],
            )

        def close(self) -> None:
            self.closed = True

    created: list[NonDominantLandmarker] = []

    def _factory() -> NonDominantLandmarker:
        lm = NonDominantLandmarker()
        created.append(lm)
        return lm

    detector = MediaPipeHandDetector(mirrored=True, landmarker_factory=_factory)
    tracker = HandTracker(
        detector,
        ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85),
        OneEuroConfig(enabled=False, min_cutoff=1.0, beta=0.05, d_cutoff=1.0),
        dominant_hand=Handedness.RIGHT,
        idle_reset_s=2.0,
        periodic_reset_s=5.0,
    )
    frame = _blank_frame()

    # Non-dominant (LEFT in mirrored) detection sets _had_detection_since_reset -> resets at 2.0s
    assert tracker.process_frame(frame, timestamp=10.0).state is TrackingState.OUT_OF_RANGE
    assert tracker.process_frame(frame, timestamp=12.1).state is TrackingState.OUT_OF_RANGE
    assert detector.reset_count == 1
    assert created[0].closed is True

    # Switching dominant hand defers detector reset safely until next process_frame()
    tracker.set_dominant_hand(Handedness.LEFT)
    assert detector.reset_count == 1
    res_left = tracker.process_frame(frame, timestamp=12.2)
    assert detector.reset_count == 2
    assert res_left.state is TrackingState.HOVER

    # Empty-frame periodic idle reset triggers even with zero prior detections
    class EmptyLandmarker:
        def __init__(self) -> None:
            self.closed = False

        def detect_for_video(self, mp_image: object, timestamp_ms: int) -> SimpleNamespace:
            del mp_image, timestamp_ms
            return SimpleNamespace(handedness=[], hand_landmarks=[])

        def close(self) -> None:
            self.closed = True

    empty_det = MediaPipeHandDetector(mirrored=True, landmarker_factory=EmptyLandmarker)
    empty_tracker = HandTracker(
        empty_det,
        ROIConfig(x_min=0.15, y_min=0.15, x_max=0.85, y_max=0.85),
        OneEuroConfig(enabled=False, min_cutoff=1.0, beta=0.05, d_cutoff=1.0),
        idle_reset_s=2.0,
        periodic_reset_s=5.0,
    )
    empty_tracker.process_frame(frame, timestamp=0.0)
    empty_tracker.process_frame(frame, timestamp=2.5)
    assert empty_det.reset_count == 0
    empty_tracker.process_frame(frame, timestamp=5.1)
    assert empty_det.reset_count == 1


def test_mediapipe_hand_detector_rebases_timestamps_and_recovers_from_runtime_error() -> None:
    """Factory landmarkers start at timestamp_ms=0 and recover transparently on RuntimeError."""

    class FlakyLandmarker:
        def __init__(self, fail_on_second_call: bool) -> None:
            self.fail_on_second_call = fail_on_second_call
            self.timestamps_ms: list[int] = []
            self.closed = False

        def detect_for_video(self, mp_image: object, timestamp_ms: int) -> SimpleNamespace:
            del mp_image
            self.timestamps_ms.append(timestamp_ms)
            if self.fail_on_second_call and len(self.timestamps_ms) == 2:
                raise RuntimeError("VIDEO graph failure")
            landmarks = [SimpleNamespace(x=0.45, y=0.55, z=0.0) for _ in range(21)]
            return SimpleNamespace(
                handedness=[[SimpleNamespace(category_name="Left", score=0.9)]],
                hand_landmarks=[landmarks],
            )

        def close(self) -> None:
            self.closed = True

    instances: list[FlakyLandmarker] = []

    def _factory() -> FlakyLandmarker:
        lm = FlakyLandmarker(fail_on_second_call=(len(instances) == 0))
        instances.append(lm)
        return lm

    detector = MediaPipeHandDetector(mirrored=True, landmarker_factory=_factory)
    frame = _blank_frame()

    h1 = detector.detect(frame, timestamp_ms=140_000_000)
    assert len(h1) == 1
    assert instances[0].timestamps_ms == [0]

    # Second call raises RuntimeError -> automatically resets and retries at ts=0 on instance #2
    h2 = detector.detect(frame, timestamp_ms=140_000_033)
    assert len(h2) == 1
    assert detector.reset_count == 1
    assert instances[0].closed is True
    assert instances[1].timestamps_ms == [0]

    h3 = detector.detect(frame, timestamp_ms=140_000_066)
    assert len(h3) == 1
    assert instances[1].timestamps_ms == [0, 33]
