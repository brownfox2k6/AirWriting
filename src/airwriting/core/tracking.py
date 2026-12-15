"""Real-time dominant-hand index-fingertip tracking and State 0/1 transitions."""

from __future__ import annotations

import math
import os
import shutil
import threading
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
from numpy.typing import NDArray

from airwriting.config import OneEuroConfig, ROIConfig
from airwriting.core.camera import Handedness
from airwriting.core.filters import OneEuroFilter2D
from airwriting.core.roi import denormalize_point_from_roi, is_point_in_roi, normalize_point_to_roi

INDEX_FINGER_TIP = 8
EXPECTED_HAND_LANDMARKS = 21
DEFAULT_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_HAND_MODEL_PATH = Path.home() / ".cache" / "airwriting" / "hand_landmarker.task"


class TrackingState(StrEnum):
    """Hover-level tracking state before stroke interaction (Buxton State 0 vs State 1)."""

    OUT_OF_RANGE = "state_0"
    HOVER = "state_1"

    @property
    def display_label(self) -> str:
        return "State 1: Hover" if self is TrackingState.HOVER else "State 0: Ngoài vùng"


@dataclass(frozen=True)
class DetectedHand:
    """Single detected hand returned by a `HandDetector` implementation."""

    handedness: Handedness
    score: float
    landmarks: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if len(self.landmarks) != EXPECTED_HAND_LANDMARKS:
            raise ValueError(
                f"Expected {EXPECTED_HAND_LANDMARKS} hand landmarks, got {len(self.landmarks)}"
            )

    @property
    def index_tip(self) -> tuple[float, float]:
        """Normalized `(x, y)` coordinates of landmark #8 (index finger tip)."""
        x, y, _ = self.landmarks[INDEX_FINGER_TIP]
        return (x, y)


class HandDetector(Protocol):
    """Boundary interface for single-hand landmark detection models."""

    def detect(self, rgb_frame: NDArray[np.uint8], timestamp_ms: int) -> list[DetectedHand]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class TrackingResult:
    """Output of tracking the dominant hand's index fingertip on one frame."""

    state: TrackingState
    handedness: Handedness | None
    raw_frame_point: tuple[float, float] | None
    frame_point: tuple[float, float] | None
    roi_point: tuple[float, float] | None
    landmarks: tuple[tuple[float, float, float], ...] | None
    timestamp: float


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _validate_optional_positive_s(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be > 0.0 or None, got {value!r}")
    return float(value)


class HandTracker:
    """Tracks the selected dominant hand, checks Active ROI bounds, and applies One Euro Filter."""

    def __init__(
        self,
        detector: HandDetector,
        roi: ROIConfig,
        one_euro: OneEuroConfig,
        *,
        dominant_hand: Handedness = Handedness.RIGHT,
        min_hand_score: float = 0.5,
        idle_reset_s: float | None = 3.0,
        periodic_reset_s: float | None = 12.0,
    ) -> None:
        self._detector = detector
        self._roi = roi
        self._filter = OneEuroFilter2D(one_euro)
        self._dominant_hand = dominant_hand
        self._min_hand_score = float(min_hand_score)
        self._idle_reset_s = _validate_optional_positive_s(idle_reset_s, "idle_reset_s")
        self._periodic_reset_s = _validate_optional_positive_s(periodic_reset_s, "periodic_reset_s")
        self._had_detection_since_reset = False
        self._missing_since: float | None = None
        self._reset_requested = False
        self._lock = threading.Lock()

    @property
    def dominant_hand(self) -> Handedness:
        with self._lock:
            return self._dominant_hand

    def set_dominant_hand(self, handedness: Handedness) -> None:
        """Switch the tracked writing hand and reset filter/detector state cleanly."""
        with self._lock:
            if handedness is self._dominant_hand:
                return
            self._dominant_hand = handedness
            self._filter.reset()
            self._reset_requested = True

    def _reset_detector(self) -> None:
        reset_fn = getattr(self._detector, "reset", None)
        if callable(reset_fn):
            reset_fn()
        self._had_detection_since_reset = False

    def set_one_euro_config(self, config: OneEuroConfig) -> None:
        """Update One Euro Filter parameters safely."""
        with self._lock:
            self._filter.update_config(config)

    def _select_dominant_hand(
        self,
        hands: list[DetectedHand],
        dominant: Handedness,
    ) -> DetectedHand | None:
        candidates = [
            hand
            for hand in hands
            if hand.handedness is dominant and hand.score >= self._min_hand_score
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda hand: hand.score)

    def process_frame(self, rgb_frame: NDArray[np.uint8], timestamp: float) -> TrackingResult:
        """Detect dominant hand, enforce Active ROI, and return filtered `TrackingResult`."""
        with self._lock:
            dominant = self._dominant_hand
            should_reset = self._reset_requested
            self._reset_requested = False

        if should_reset:
            self._reset_detector()
            self._missing_since = None

        timestamp_ms = int(round(timestamp * 1000.0))
        detections = self._detector.detect(rgb_frame, timestamp_ms)
        hand = self._select_dominant_hand(detections, dominant)

        if hand is None:
            if detections:
                self._had_detection_since_reset = True
            ts_f = float(timestamp)
            if self._missing_since is None or ts_f < self._missing_since:
                self._missing_since = ts_f
            else:
                missing_elapsed = ts_f - self._missing_since
                if (
                    self._had_detection_since_reset
                    and self._idle_reset_s is not None
                    and missing_elapsed + 1e-9 >= self._idle_reset_s
                ) or (
                    self._periodic_reset_s is not None
                    and missing_elapsed + 1e-9 >= self._periodic_reset_s
                ):
                    self._reset_detector()
                    self._missing_since = ts_f
            with self._lock:
                self._filter.reset()
            return TrackingResult(
                state=TrackingState.OUT_OF_RANGE,
                handedness=None,
                raw_frame_point=None,
                frame_point=None,
                roi_point=None,
                landmarks=None,
                timestamp=timestamp,
            )

        self._had_detection_since_reset = True
        self._missing_since = None

        raw_x, raw_y = hand.index_tip
        in_frame = 0.0 <= raw_x <= 1.0 and 0.0 <= raw_y <= 1.0
        if not in_frame or not is_point_in_roi(raw_x, raw_y, self._roi):
            with self._lock:
                self._filter.reset()
            return TrackingResult(
                state=TrackingState.OUT_OF_RANGE,
                handedness=hand.handedness,
                raw_frame_point=(raw_x, raw_y),
                frame_point=None,
                roi_point=None,
                landmarks=hand.landmarks,
                timestamp=timestamp,
            )

        roi_x, roi_y = normalize_point_to_roi(raw_x, raw_y, self._roi, clamp=True)
        with self._lock:
            smooth_x, smooth_y = self._filter.filter(roi_x, roi_y, timestamp)

        clamped_roi_x = _clamp01(smooth_x)
        clamped_roi_y = _clamp01(smooth_y)
        frame_x, frame_y = denormalize_point_from_roi(clamped_roi_x, clamped_roi_y, self._roi)

        return TrackingResult(
            state=TrackingState.HOVER,
            handedness=hand.handedness,
            raw_frame_point=(raw_x, raw_y),
            frame_point=(frame_x, frame_y),
            roi_point=(clamped_roi_x, clamped_roi_y),
            landmarks=hand.landmarks,
            timestamp=timestamp,
        )

    def close(self) -> None:
        """Release underlying detector resources."""
        self._detector.close()


def interpret_handedness(raw_label: str, *, mirrored: bool) -> Handedness:
    """Convert MediaPipe's subject-relative handedness label for mirrored or unmirrored frames."""
    normalized = raw_label.strip().lower()
    if normalized not in {"left", "right"}:
        raise ValueError(f"Unsupported handedness label: {raw_label!r}")
    if mirrored:
        return Handedness.RIGHT if normalized == "left" else Handedness.LEFT
    return Handedness.RIGHT if normalized == "right" else Handedness.LEFT


def build_hand_landmarker_options(
    model_path: Path | str,
    *,
    num_hands: int = 1,
    min_detection_confidence: float = 0.5,
    min_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> HandLandmarkerOptions:
    """Build MediaPipe `HandLandmarkerOptions` configured for VIDEO mode."""
    if isinstance(num_hands, bool) or not isinstance(num_hands, int) or num_hands < 1:
        raise ValueError(f"num_hands must be an integer >= 1, got {num_hands!r}")
    return HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )


def ensure_hand_model(
    model_path: Path | str | None = None,
    *,
    download_url: str = DEFAULT_HAND_MODEL_URL,
    auto_download: bool = True,
) -> Path:
    """Resolve `hand_landmarker.task` path, downloading atomically when allowed."""
    if model_path is not None:
        target = Path(model_path)
    else:
        env_path = os.environ.get("AIRWRITING_HAND_MODEL_PATH")
        target = Path(env_path) if env_path else DEFAULT_HAND_MODEL_PATH

    if target.is_file():
        return target
    if not auto_download:
        raise FileNotFoundError(f"MediaPipe hand model asset not found: {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = target.with_suffix(f"{target.suffix}.part")
    try:
        with (
            urllib.request.urlopen(download_url, timeout=30) as response,
            tmp_target.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
        tmp_target.replace(target)
    except Exception:
        if tmp_target.exists():
            tmp_target.unlink()
        raise
    return target


class MediaPipeHandDetector:
    """MediaPipe Tasks `HandLandmarker` wrapper with self-healing reset and dual-hand support."""

    def __init__(
        self,
        *,
        mirrored: bool = True,
        model_path: Path | str | None = None,
        auto_download: bool = True,
        min_detection_confidence: float = 0.4,
        min_presence_confidence: float = 0.4,
        min_tracking_confidence: float = 0.4,
        num_hands: int = 2,
        max_detect_width: int | None = 640,
        landmarker: Any | None = None,
        landmarker_factory: Callable[[], Any] | None = None,
    ) -> None:
        if max_detect_width is not None and (
            isinstance(max_detect_width, bool)
            or not isinstance(max_detect_width, int)
            or max_detect_width <= 0
        ):
            raise ValueError(f"max_detect_width must be positive or None, got {max_detect_width!r}")
        if isinstance(num_hands, bool) or not isinstance(num_hands, int) or num_hands < 1:
            raise ValueError(f"num_hands must be an integer >= 1, got {num_hands!r}")
        self._mirrored = mirrored
        self._model_path = model_path
        self._auto_download = auto_download
        self._min_detection_confidence = min_detection_confidence
        self._min_presence_confidence = min_presence_confidence
        self._min_tracking_confidence = min_tracking_confidence
        self._num_hands = num_hands
        self._max_detect_width = max_detect_width
        self._uses_injected_landmarker: bool = landmarker is not None
        self._landmarker: Any | None = landmarker
        self._landmarker_factory: Callable[[], Any] | None = landmarker_factory
        self._last_timestamp_ms: int | None = None
        self._timestamp_origin_ms: int | None = None
        self._reset_count: int = 0

    @property
    def reset_count(self) -> int:
        """Number of times the underlying HandLandmarker was recreated."""
        return self._reset_count

    def _get_landmarker(self) -> Any:
        if self._landmarker is None:
            if self._landmarker_factory is not None:
                self._landmarker = self._landmarker_factory()
            else:
                resolved_path = ensure_hand_model(
                    self._model_path,
                    auto_download=self._auto_download,
                )
                options = build_hand_landmarker_options(
                    resolved_path,
                    num_hands=self._num_hands,
                    min_detection_confidence=self._min_detection_confidence,
                    min_presence_confidence=self._min_presence_confidence,
                    min_tracking_confidence=self._min_tracking_confidence,
                )
                self._landmarker = HandLandmarker.create_from_options(options)
        return self._landmarker

    def reset(self) -> None:
        """Recreate the underlying MediaPipe VIDEO tracker so palm detection starts fresh."""
        if self._uses_injected_landmarker:
            self._last_timestamp_ms = None
            return
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        self._last_timestamp_ms = None
        self._timestamp_origin_ms = None
        self._reset_count += 1

    def detect(self, rgb_frame: NDArray[np.uint8], timestamp_ms: int) -> list[DetectedHand]:
        """Run hand landmark detection on a contiguous RGB uint8 frame."""
        detect_frame = rgb_frame
        height, width = rgb_frame.shape[:2]
        if self._max_detect_width is not None and width > self._max_detect_width:
            target_h = max(1, round(height * (self._max_detect_width / width)))
            detect_frame = np.asarray(
                cv2.resize(
                    rgb_frame,
                    (self._max_detect_width, target_h),
                    interpolation=cv2.INTER_LINEAR,
                ),
                dtype=np.uint8,
            )
        contiguous = (
            detect_frame
            if (detect_frame.flags.c_contiguous and detect_frame.dtype == np.uint8)
            else np.ascontiguousarray(detect_frame, dtype=np.uint8)
        )
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous)

        raw_ms = int(timestamp_ms)
        if self._uses_injected_landmarker:
            ts = raw_ms
        else:
            if self._timestamp_origin_ms is None:
                self._timestamp_origin_ms = raw_ms
            ts = max(0, raw_ms - self._timestamp_origin_ms)
        if self._last_timestamp_ms is not None and ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts

        landmarker = self._get_landmarker()
        try:
            result = landmarker.detect_for_video(mp_image, ts)
        except RuntimeError:
            if self._uses_injected_landmarker:
                raise
            self.reset()
            landmarker = self._get_landmarker()
            self._timestamp_origin_ms = raw_ms
            self._last_timestamp_ms = 0
            result = landmarker.detect_for_video(mp_image, 0)

        detected: list[DetectedHand] = []
        hand_landmarks_list = getattr(result, "hand_landmarks", ()) or ()
        handedness_list = getattr(result, "handedness", ()) or ()
        for hand_landmarks, hand_cats in zip(hand_landmarks_list, handedness_list, strict=False):
            if not hand_cats or len(hand_landmarks) != EXPECTED_HAND_LANDMARKS:
                continue
            top_cat = hand_cats[0]
            try:
                handedness = interpret_handedness(
                    str(top_cat.category_name),
                    mirrored=self._mirrored,
                )
            except ValueError:
                continue
            points = tuple((float(lm.x), float(lm.y), float(lm.z)) for lm in hand_landmarks)
            detected.append(
                DetectedHand(
                    handedness=handedness,
                    score=float(top_cat.score),
                    landmarks=points,
                )
            )
        return detected

    def close(self) -> None:
        """Release underlying MediaPipe `HandLandmarker` if initialized."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
