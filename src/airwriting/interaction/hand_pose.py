"""Scale-invariant 2D hand pose classifier for M2 touchless air-writing gestures."""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum

from airwriting.core.tracking import EXPECTED_HAND_LANDMARKS

Landmark3D = tuple[float, float, float]

WRIST = 0
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
PINKY_MCP = 17

# (mcp, pip, tip) triplets for index, middle, ring, and pinky fingers.
_FINGER_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (5, 6, 8),
    (9, 10, 12),
    (13, 14, 16),
    (17, 18, 20),
)

_EPS = 1e-6
PALM_SCALE_TOO_FAR_MAX: float = 0.10
PALM_SCALE_TOO_CLOSE_MIN: float = 0.30
PINCH_ENTER_RATIO: float = 0.26
PINCH_EXIT_RATIO: float = 0.38
PINCH_MIN_INDEX_REACH: float = 1.05
OPEN_PALM_MIN_PINCH_RATIO: float = 0.65
DEFAULT_PINCH_RELEASE_DEBOUNCE_S: float = 0.05


class HandDistanceStatus(StrEnum):
    """Categorical 3D hand-to-camera distance guidance derived from palm scale."""

    UNKNOWN = "unknown"
    TOO_FAR = "too_far"
    OPTIMAL = "optimal"
    TOO_CLOSE = "too_close"

    @property
    def display_label(self) -> str:
        labels = {
            HandDistanceStatus.UNKNOWN: "Chưa thấy tay",
            HandDistanceStatus.TOO_FAR: "Quá xa — đưa tay lại gần",
            HandDistanceStatus.OPTIMAL: "Khoảng cách chuẩn",
            HandDistanceStatus.TOO_CLOSE: "Quá gần — lùi tay ra chút",
        }
        return labels[self]


class HandPose(StrEnum):
    """Discrete static hand poses recognized for the Pinch-to-Ink M2 gesture mechanism."""

    PINCH = "pinch"
    RELEASED = "released"
    OPEN_PALM = "open_palm"
    UNKNOWN = "unknown"

    @property
    def display_label(self) -> str:
        labels = {
            HandPose.PINCH: "Chụm ngón (Viết)",
            HandPose.RELEASED: "Mở ngón (Nhấc bút)",
            HandPose.OPEN_PALM: "Xòe 5 ngón (Chốt)",
            HandPose.UNKNOWN: "Không xác định",
        }
        return labels[self]


def _dist3d(a: Landmark3D, b: Landmark3D) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _cos_angle_3d(a: Landmark3D, vertex: Landmark3D, b: Landmark3D) -> float | None:
    v1x, v1y, v1z = vertex[0] - a[0], vertex[1] - a[1], vertex[2] - a[2]
    v2x, v2y, v2z = b[0] - vertex[0], b[1] - vertex[1], b[2] - vertex[2]
    norm1 = math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
    norm2 = math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
    if norm1 < _EPS or norm2 < _EPS:
        return None
    return (v1x * v2x + v1y * v2y + v1z * v2z) / (norm1 * norm2)


def _classify_finger(
    landmarks: Sequence[Landmark3D],
    mcp_idx: int,
    pip_idx: int,
    tip_idx: int,
    palm_scale: float,
) -> bool | None:
    wrist = landmarks[WRIST]
    mcp = landmarks[mcp_idx]
    pip = landmarks[pip_idx]
    tip = landmarks[tip_idx]

    wrist_to_pip = _dist3d(wrist, pip)
    if wrist_to_pip < _EPS:
        return None
    ratio = _dist3d(wrist, tip) / wrist_to_pip
    tip_to_mcp_norm = _dist3d(mcp, tip) / palm_scale
    cos_bend = _cos_angle_3d(mcp, pip, tip)
    if cos_bend is None:
        return None

    if ratio >= 1.15 and tip_to_mcp_norm >= 0.45 and cos_bend >= 0.25:
        return True
    if ratio <= 1.05 or cos_bend <= -0.15:
        return False
    return None


def _is_strict_open_palm(
    landmarks: Sequence[Landmark3D],
    palm_scale: float,
    pinch_ratio: float,
) -> bool:
    """Require all five digits genuinely straight and separated before signaling OPEN_PALM."""
    if pinch_ratio < OPEN_PALM_MIN_PINCH_RATIO:
        return False

    ip_to_pinky = _dist3d(landmarks[THUMB_IP], landmarks[PINKY_MCP])
    if ip_to_pinky < _EPS:
        return False
    thumb_ratio = _dist3d(landmarks[THUMB_TIP], landmarks[PINKY_MCP]) / ip_to_pinky
    tip_to_index_norm = _dist3d(landmarks[THUMB_TIP], landmarks[INDEX_MCP]) / palm_scale
    if thumb_ratio < 1.18 or tip_to_index_norm < 0.48:
        return False

    wrist = landmarks[WRIST]
    for mcp_idx, pip_idx, tip_idx in _FINGER_TRIPLETS:
        wrist_to_pip = _dist3d(wrist, landmarks[pip_idx])
        if wrist_to_pip < _EPS:
            return False
        ratio = _dist3d(wrist, landmarks[tip_idx]) / wrist_to_pip
        tip_to_mcp_norm = _dist3d(landmarks[mcp_idx], landmarks[tip_idx]) / palm_scale
        cos_bend = _cos_angle_3d(landmarks[mcp_idx], landmarks[pip_idx], landmarks[tip_idx])
        if cos_bend is None or ratio < 1.25 or tip_to_mcp_norm < 0.55 or cos_bend < 0.60:
            return False

    return True


def _is_positive_finite(value: float) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and float(value) > 0.0
    )


def _to_isotropic_landmarks(
    landmarks: Sequence[Landmark3D],
    aspect_ratio: float,
) -> Sequence[Landmark3D]:
    if aspect_ratio == 1.0:
        return landmarks
    return [(x * aspect_ratio, y, z * aspect_ratio) for x, y, z in landmarks]


def compute_palm_scale(
    landmarks: Sequence[Landmark3D] | None,
    *,
    aspect_ratio: float = 1.0,
) -> float | None:
    """Compute isotropic wrist-to-middle-MCP distance as a normalized 3D palm scale proxy."""
    if not _is_positive_finite(aspect_ratio):
        raise ValueError(f"aspect_ratio must be > 0.0, got {aspect_ratio}")
    if landmarks is None or len(landmarks) != EXPECTED_HAND_LANDMARKS:
        return None
    isotropic = _to_isotropic_landmarks(landmarks, aspect_ratio)
    palm_scale = _dist3d(isotropic[WRIST], isotropic[MIDDLE_MCP])
    if palm_scale < _EPS:
        return None
    return float(palm_scale)


def classify_hand_distance(
    landmarks: Sequence[Landmark3D] | None,
    *,
    aspect_ratio: float = 1.0,
    too_far_max: float = PALM_SCALE_TOO_FAR_MAX,
    too_close_min: float = PALM_SCALE_TOO_CLOSE_MIN,
) -> HandDistanceStatus:
    """Classify hand-to-camera proximity from 3D landmarks (`TOO_FAR`, `OPTIMAL`, `TOO_CLOSE`)."""
    if (
        not _is_positive_finite(too_far_max)
        or not _is_positive_finite(too_close_min)
        or float(too_far_max) >= float(too_close_min)
    ):
        raise ValueError(
            "Thresholds must satisfy 0.0 < too_far_max < too_close_min, "
            f"got too_far_max={too_far_max!r}, too_close_min={too_close_min!r}"
        )
    scale = compute_palm_scale(landmarks, aspect_ratio=aspect_ratio)
    if scale is None:
        return HandDistanceStatus.UNKNOWN
    if scale < float(too_far_max):
        return HandDistanceStatus.TOO_FAR
    if scale > float(too_close_min):
        return HandDistanceStatus.TOO_CLOSE
    return HandDistanceStatus.OPTIMAL


def classify_hand_pose(
    landmarks: Sequence[Landmark3D] | None,
    *,
    aspect_ratio: float = 1.0,
    was_pinching: bool = False,
) -> HandPose:
    """Classify 21 MediaPipe 3D landmarks into ``PINCH``, ``RELEASED``, or ``OPEN_PALM``."""
    palm_scale = compute_palm_scale(landmarks, aspect_ratio=aspect_ratio)
    if palm_scale is None or landmarks is None:
        return HandPose.UNKNOWN

    isotropic = _to_isotropic_landmarks(landmarks, aspect_ratio)

    index_ext = _classify_finger(isotropic, *_FINGER_TRIPLETS[0], palm_scale)

    pinch_ratio = _dist3d(isotropic[THUMB_TIP], isotropic[INDEX_TIP]) / palm_scale
    index_reach = _dist3d(isotropic[WRIST], isotropic[INDEX_TIP]) / palm_scale

    if _is_strict_open_palm(isotropic, palm_scale, pinch_ratio):
        return HandPose.OPEN_PALM

    pinch_threshold = PINCH_EXIT_RATIO if was_pinching else PINCH_ENTER_RATIO
    if pinch_ratio <= pinch_threshold and index_reach >= PINCH_MIN_INDEX_REACH:
        return HandPose.PINCH

    if pinch_ratio > PINCH_EXIT_RATIO and (
        index_ext is True or (was_pinching and index_ext is not False)
    ):
        return HandPose.RELEASED

    return HandPose.UNKNOWN


_RELEASE_POSES: tuple[HandPose, ...] = (HandPose.RELEASED, HandPose.OPEN_PALM)


class PoseDebouncer:
    """Temporal stability filter requiring a pose to hold for `debounce_s` seconds."""

    def __init__(
        self,
        debounce_s: float = 0.18,
        *,
        initial_pose: HandPose = HandPose.UNKNOWN,
        release_debounce_s: float | None = None,
    ) -> None:
        self._debounce_s = 0.0
        self._release_debounce_s: float | None = None
        self.set_debounce_s(debounce_s)
        self.set_release_debounce_s(release_debounce_s)
        self._stable_pose = initial_pose
        self._candidate_pose: HandPose | None = None
        self._candidate_since: float | None = None

    @property
    def debounce_s(self) -> float:
        return self._debounce_s

    @property
    def release_debounce_s(self) -> float | None:
        return self._release_debounce_s

    @property
    def effective_release_debounce_s(self) -> float:
        if self._release_debounce_s is None:
            return self._debounce_s
        return min(self._debounce_s, self._release_debounce_s)

    @property
    def candidate_since(self) -> float | None:
        return self._candidate_since

    @property
    def stable_pose(self) -> HandPose:
        return self._stable_pose

    def set_debounce_s(self, debounce_s: float) -> None:
        """Update the required hold duration (`>= 0.0` seconds)."""
        if debounce_s < 0.0:
            raise ValueError(f"debounce_s must be >= 0.0, got {debounce_s}")
        self._debounce_s = float(debounce_s)

    def set_release_debounce_s(self, release_debounce_s: float | None) -> None:
        """Update optional fast release hold duration (`>= 0.0` seconds or `None`)."""
        if release_debounce_s is not None and release_debounce_s < 0.0:
            raise ValueError(f"release_debounce_s must be >= 0.0, got {release_debounce_s}")
        self._release_debounce_s = None if release_debounce_s is None else float(release_debounce_s)

    def reset(self, pose: HandPose = HandPose.UNKNOWN) -> None:
        """Reset debouncer state to `pose` and clear any pending transition."""
        self._stable_pose = pose
        self._candidate_pose = None
        self._candidate_since = None

    def update(self, raw_pose: HandPose, timestamp: float) -> HandPose:
        """Feed one raw classification at `timestamp` seconds and return stable `HandPose`."""
        t = float(timestamp)
        if raw_pose is self._stable_pose:
            self._candidate_pose = None
            self._candidate_since = None
            return self._stable_pose

        if (
            self._release_debounce_s is not None
            and self._stable_pose is HandPose.PINCH
            and raw_pose in _RELEASE_POSES
        ):
            threshold = self.effective_release_debounce_s
            if threshold == 0.0:
                self._stable_pose = raw_pose
                self._candidate_pose = None
                self._candidate_since = None
                return self._stable_pose
            if self._candidate_pose not in _RELEASE_POSES or self._candidate_since is None:
                self._candidate_pose = raw_pose
                self._candidate_since = t
                return self._stable_pose
            self._candidate_pose = raw_pose
            elapsed = t - self._candidate_since
            if elapsed + 1e-9 >= threshold:
                self._stable_pose = raw_pose
                self._candidate_pose = None
                self._candidate_since = None
            return self._stable_pose

        if self._debounce_s == 0.0:
            self._stable_pose = raw_pose
            self._candidate_pose = None
            self._candidate_since = None
            return self._stable_pose

        if self._candidate_pose is not raw_pose or self._candidate_since is None:
            self._candidate_pose = raw_pose
            self._candidate_since = t
            return self._stable_pose

        elapsed = t - self._candidate_since
        if elapsed + 1e-9 >= self._debounce_s:
            self._stable_pose = raw_pose
            self._candidate_pose = None
            self._candidate_since = None
        return self._stable_pose
