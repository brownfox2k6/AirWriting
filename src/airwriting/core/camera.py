"""Webcam capture thread, horizontal mirroring, FPS counter, and handedness state."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PyQt6.QtCore import QObject, QThread, pyqtSignal
from PyQt6.QtGui import QImage

if TYPE_CHECKING:
    from airwriting.core.tracking import HandTracker

DEFAULT_TARGET_FPS: Final[float] = 60.0
DEFAULT_FRAME_WIDTH: Final[int] = 1280
DEFAULT_FRAME_HEIGHT: Final[int] = 720
DEFAULT_BUFFER_SIZE: Final[int] = 1


class Handedness(StrEnum):
    """Dominant writing hand selected by the user."""

    RIGHT = "right"
    LEFT = "left"

    @property
    def display_label(self) -> str:
        return "Phải" if self is Handedness.RIGHT else "Trái"


class FPSCounter:
    """Sliding-window frame-rate estimator using a monotonic clock."""

    def __init__(
        self,
        window_size: int = 30,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if window_size < 2:
            raise ValueError(f"window_size must be >= 2, got {window_size}")
        self._timestamps: deque[float] = deque(maxlen=window_size)
        self._clock = clock

    @property
    def fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def tick(self, timestamp: float | None = None) -> float:
        now = self._clock() if timestamp is None else timestamp
        self._timestamps.append(now)
        return self.fps

    def reset(self) -> None:
        self._timestamps.clear()


class FrameSource(Protocol):
    """Minimal frame source protocol for webcam capture and headless test doubles."""

    def open(self) -> bool: ...

    def read(self) -> tuple[bool, NDArray[np.uint8] | None]: ...

    def release(self) -> None: ...


def mirror_frame(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Return a horizontally mirrored copy of a BGR/RGB image frame."""
    flipped = cv2.flip(frame, 1)
    if flipped.flags.c_contiguous and flipped.dtype == np.uint8:
        return cast(NDArray[np.uint8], flipped)
    return np.ascontiguousarray(flipped, dtype=np.uint8)


def bgr_to_rgb(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Convert an OpenCV BGR frame to a contiguous RGB uint8 array."""
    converted = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if converted.flags.c_contiguous and converted.dtype == np.uint8:
        return cast(NDArray[np.uint8], converted)
    return np.ascontiguousarray(converted, dtype=np.uint8)


def rgb_to_qimage(rgb: NDArray[np.uint8]) -> QImage:
    """Convert a contiguous RGB uint8 frame to an owned RGB888 QImage safe across threads."""
    contiguous = (
        rgb
        if (rgb.flags.c_contiguous and rgb.dtype == np.uint8)
        else np.ascontiguousarray(rgb, dtype=np.uint8)
    )
    height, width, channels = contiguous.shape
    bytes_per_line = int(channels * width)
    image = QImage(
        cast(Any, memoryview(contiguous)),
        int(width),
        int(height),
        bytes_per_line,
        QImage.Format.Format_RGB888,
    )
    return image.copy()


def bgr_to_qimage(frame: NDArray[np.uint8]) -> QImage:
    """Convert an OpenCV BGR frame to an owned RGB888 QImage safe across threads."""
    return rgb_to_qimage(bgr_to_rgb(frame))


class OpenCVFrameSource:
    """OpenCV VideoCapture wrapper implementing FrameSource."""

    def __init__(
        self,
        camera_index: int = 0,
        *,
        target_fps: float = DEFAULT_TARGET_FPS,
        frame_width: int | None = DEFAULT_FRAME_WIDTH,
        frame_height: int | None = DEFAULT_FRAME_HEIGHT,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
        capture_factory: Callable[[int], Any] = cv2.VideoCapture,
    ) -> None:
        if (
            isinstance(target_fps, bool)
            or not isinstance(target_fps, (int, float))
            or not math.isfinite(target_fps)
            or float(target_fps) <= 0.0
        ):
            raise ValueError(f"target_fps must be finite and > 0.0, got {target_fps!r}")
        if isinstance(buffer_size, bool) or not isinstance(buffer_size, int) or buffer_size < 1:
            raise ValueError(f"buffer_size must be an integer >= 1, got {buffer_size!r}")
        for dim_name, dim_val in (("frame_width", frame_width), ("frame_height", frame_height)):
            if dim_val is not None and (
                isinstance(dim_val, bool) or not isinstance(dim_val, int) or dim_val <= 0
            ):
                raise ValueError(f"{dim_name} must be positive or None, got {dim_val!r}")

        self._camera_index = camera_index
        self._target_fps = float(target_fps)
        self._frame_width = frame_width
        self._frame_height = frame_height
        self._buffer_size = buffer_size
        self._capture_factory = capture_factory
        self._capture: Any | None = None

    @property
    def camera_index(self) -> int:
        return self._camera_index

    @property
    def target_fps(self) -> float:
        return self._target_fps

    def open(self) -> bool:
        self.release()
        capture = self._capture_factory(self._camera_index)
        if not capture.isOpened():
            capture.release()
            return False
        if hasattr(capture, "set"):
            capture.set(cv2.CAP_PROP_BUFFERSIZE, float(self._buffer_size))
            if self._frame_width is not None:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._frame_width))
            if self._frame_height is not None:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._frame_height))
            capture.set(cv2.CAP_PROP_FPS, float(self._target_fps))
        self._capture = capture
        return True

    def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
        if self._capture is None:
            return (False, None)
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return (False, None)
        return (True, np.asarray(frame, dtype=np.uint8))

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class CameraWorker(QThread):
    """Background QThread that reads, mirrors, tracks, and emits webcam frames."""

    frame_ready = pyqtSignal(QImage, float, arguments=["image", "fps"])
    tracking_ready = pyqtSignal(object, arguments=["result"])
    error_occurred = pyqtSignal(str, arguments=["message"])

    def __init__(
        self,
        source: FrameSource,
        *,
        mirror: bool = True,
        fps_window: int = 30,
        hand_tracker: HandTracker | None = None,
        clock: Callable[[], float] = time.perf_counter,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._source = source
        self._mirror = mirror
        self._hand_tracker = hand_tracker
        self._clock = clock
        self._fps_counter = FPSCounter(window_size=fps_window, clock=clock)
        self._stop_event = threading.Event()

    def run(self) -> None:
        self._stop_event.clear()
        self._fps_counter.reset()
        try:
            if not self._source.open():
                self.error_occurred.emit(
                    "Không mở được webcam. Hãy kiểm tra kết nối hoặc quyền camera."
                )
                return

            while not self._stop_event.is_set():
                ok, frame = self._source.read()
                if not ok or frame is None:
                    if not self._stop_event.is_set():
                        self.error_occurred.emit("Mất tín hiệu từ webcam.")
                    break

                processed = mirror_frame(frame) if self._mirror else frame
                rgb = bgr_to_rgb(processed)
                image = rgb_to_qimage(rgb)
                now = self._clock()
                tracking_result = (
                    self._hand_tracker.process_frame(rgb, now)
                    if self._hand_tracker is not None and not self._stop_event.is_set()
                    else None
                )
                fps = self._fps_counter.tick(now)
                if not self._stop_event.is_set():
                    self.frame_ready.emit(image, fps)
                    if tracking_result is not None:
                        self.tracking_ready.emit(tracking_result)
        except Exception as exc:
            if not self._stop_event.is_set():
                self.error_occurred.emit(f"Lỗi webcam: {exc}")
        finally:
            if self._hand_tracker is not None:
                self._hand_tracker.close()
            self._source.release()

    def stop(self, timeout_ms: int = 3000) -> None:
        """Signal the capture loop to exit and wait for clean camera release."""
        self._stop_event.set()
        if self.isRunning():
            self.wait(timeout_ms)
