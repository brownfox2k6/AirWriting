"""Multi-stroke $P point-cloud recognizer (Vatavu, Anthony & Wobbrock, 2012)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from airwriting.core.trajectory import CharacterSample, Stroke
from airwriting.recognition.base import Prediction

_EPSILON_LENGTH: Final[float] = 1e-12


def _require_int_at_least(value: int, minimum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _validate_epsilon(epsilon: float) -> float:
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or not (0.0 <= float(epsilon) <= 1.0)
    ):
        raise ValueError(f"epsilon must be finite and in [0.0, 1.0], got {epsilon!r}")
    return float(epsilon)


def _compute_step(num_points: int, epsilon: float) -> int:
    return max(1, int(math.floor(num_points ** (1.0 - epsilon))))


def _stroke_points_array(stroke: Stroke) -> NDArray[np.float64]:
    if not stroke.points:
        raise ValueError("Each stroke must contain at least one point")
    coords = np.array([(float(p.x), float(p.y)) for p in stroke.points], dtype=np.float64)
    if not np.all(np.isfinite(coords)):
        raise ValueError("Stroke coordinates must be finite numbers")
    return coords


def _stroke_arc_lengths(points: NDArray[np.float64]) -> NDArray[np.float64]:
    if points.shape[0] == 1:
        return np.zeros(1, dtype=np.float64)
    diffs = np.diff(points, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    return np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(seg_lengths)))


def _allocate_points_per_stroke(lengths: NDArray[np.float64], n: int) -> list[int]:
    """Allocate exactly ``n`` resampled points proportionally across strokes."""
    num_strokes = int(lengths.shape[0])
    total_length = float(np.sum(lengths))
    if total_length <= _EPSILON_LENGTH:
        # Degenerate all-zero strokes: distribute counts evenly across strokes.
        base, rem = divmod(n, num_strokes)
        return [base + (1 if idx < rem else 0) for idx in range(num_strokes)]

    if num_strokes <= n:
        counts = [1] * num_strokes
        remaining = n - num_strokes
        if remaining == 0:
            return counts
        quotas = (lengths / total_length) * remaining
    else:
        counts = [0] * num_strokes
        quotas = (lengths / total_length) * n

    floors = [int(math.floor(q)) for q in quotas]
    for idx, extra in enumerate(floors):
        counts[idx] += extra
    deficit = n - sum(counts)
    if deficit > 0:
        remainders = sorted(
            range(num_strokes),
            key=lambda idx: (quotas[idx] - floors[idx], lengths[idx]),
            reverse=True,
        )
        for idx in remainders[:deficit]:
            counts[idx] += 1
    return counts


def _resample_single_stroke(
    points: NDArray[np.float64], arc: NDArray[np.float64], count: int
) -> NDArray[np.float64]:
    if count == 0:
        return np.empty((0, 2), dtype=np.float64)
    total = float(arc[-1])
    if points.shape[0] == 1 or total <= _EPSILON_LENGTH:
        return np.repeat(points[:1], count, axis=0)
    if count == 1:
        targets = np.array([total * 0.5], dtype=np.float64)
    else:
        targets = np.linspace(0.0, total, num=count, dtype=np.float64)
    xs = np.interp(targets, arc, points[:, 0])
    ys = np.interp(targets, arc, points[:, 1])
    return np.column_stack((xs, ys)).astype(np.float64, copy=False)


def resample_cloud(strokes: Sequence[Stroke], n: int = 32) -> NDArray[np.float64]:
    """Resample multi-stroke trajectories into a cloud of ``n`` points without bridging strokes."""
    n = _require_int_at_least(n, 2, "n")
    if not strokes:
        raise ValueError("strokes must contain at least one stroke")

    stroke_arrays = [_stroke_points_array(stroke) for stroke in strokes]
    arc_arrays = [_stroke_arc_lengths(arr) for arr in stroke_arrays]
    lengths = np.array([float(arc[-1]) for arc in arc_arrays], dtype=np.float64)
    counts = _allocate_points_per_stroke(lengths, n)

    chunks = [
        _resample_single_stroke(points, arc, count)
        for points, arc, count in zip(stroke_arrays, arc_arrays, counts, strict=True)
        if count > 0
    ]
    return np.vstack(chunks)


def normalize_cloud(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Scale preserving aspect ratio and translate the point-cloud centroid to ``(0, 0)``."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
        raise ValueError(f"points must have shape (m, 2) with m >= 1, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("points must contain finite coordinates")

    min_xy = np.min(arr, axis=0)
    max_xy = np.max(arr, axis=0)
    width = float(max_xy[0] - min_xy[0])
    height = float(max_xy[1] - min_xy[1])
    scale = max(width, height)

    shifted = arr - min_xy
    scaled = shifted / scale if scale > _EPSILON_LENGTH else shifted
    centroid = np.mean(scaled, axis=0)
    return (scaled - centroid).astype(np.float64, copy=False)


def _cloud_distance_one_way(
    dist_matrix: NDArray[np.float64],
    step: int,
    cutoff: float = math.inf,
) -> float:
    n = int(dist_matrix.shape[0])
    sorted_cols: list[list[int]] = np.argsort(dist_matrix, axis=1).tolist()
    dist_rows: list[list[float]] = dist_matrix.tolist()
    weights = [1.0 - (k / n) for k in range(n)]
    weight_sum = sum(weights)

    best = cutoff
    for start in range(0, n, step):
        matched = [False] * n
        total = 0.0
        limit = best * weight_sum
        for k in range(n):
            row_idx = (start + k) % n
            row_d = dist_rows[row_idx]
            chosen_dist = 0.0
            for col_idx in sorted_cols[row_idx]:
                if not matched[col_idx]:
                    matched[col_idx] = True
                    chosen_dist = row_d[col_idx]
                    break
            total += weights[k] * chosen_dist
            if total >= limit:
                break
        else:
            normalized_dist = total / weight_sum
            if normalized_dist < best:
                best = normalized_dist
    return best


def _greedy_match_from_matrix(
    dist_matrix: NDArray[np.float64],
    step: int,
    cutoff: float = math.inf,
) -> float:
    d_ab = _cloud_distance_one_way(dist_matrix, step, cutoff=cutoff)
    d_ba = _cloud_distance_one_way(dist_matrix.T, step, cutoff=d_ab)
    return float(d_ba)


def greedy_cloud_match(
    cloud_a: NDArray[np.float64],
    cloud_b: NDArray[np.float64],
    *,
    epsilon: float = 0.5,
) -> float:
    """Compute minimum bidirectional greedy point-cloud distance invariant to order/direction."""
    arr_a = np.asarray(cloud_a, dtype=np.float64)
    arr_b = np.asarray(cloud_b, dtype=np.float64)
    if arr_a.ndim != 2 or arr_a.shape[1] != 2 or arr_a.shape[0] < 1:
        raise ValueError(f"cloud_a must have shape (n, 2) with n >= 1, got {arr_a.shape}")
    if arr_b.shape != arr_a.shape:
        raise ValueError(f"cloud_b shape {arr_b.shape} must match cloud_a shape {arr_a.shape}")
    if not np.all(np.isfinite(arr_a)) or not np.all(np.isfinite(arr_b)):
        raise ValueError("cloud_a and cloud_b must contain finite coordinates")
    validated_epsilon = _validate_epsilon(epsilon)

    diff = arr_a[:, None, :] - arr_b[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff * diff, axis=2))
    step = _compute_step(int(arr_a.shape[0]), validated_epsilon)
    return _greedy_match_from_matrix(dist_matrix, step)


class DollarPRecognizer:
    """$P point-cloud recognizer implementing the shared ``Recognizer`` protocol."""

    def __init__(
        self,
        templates: Sequence[CharacterSample],
        *,
        num_points: int = 32,
        epsilon: float = 0.5,
    ) -> None:
        if not templates:
            raise ValueError("templates must contain at least one CharacterSample")
        self._num_points = _require_int_at_least(num_points, 2, "num_points")
        self._epsilon = _validate_epsilon(epsilon)
        self._step = _compute_step(self._num_points, self._epsilon)

        labels: list[str] = []
        clouds: list[NDArray[np.float64]] = []
        for sample in templates:
            if not isinstance(sample.label, str) or not sample.label:
                raise ValueError("Each template CharacterSample.label must be a non-empty string")
            labels.append(sample.label)
            clouds.append(normalize_cloud(resample_cloud(sample.strokes, n=self._num_points)))

        self._template_labels: tuple[str, ...] = tuple(labels)
        self._template_clouds: NDArray[np.float64] = np.stack(clouds, axis=0)

    @property
    def num_points(self) -> int:
        """Return the number of points resampled per character cloud."""
        return self._num_points

    @property
    def epsilon(self) -> float:
        """Return the step exponent parameter in ``[0.0, 1.0]``."""
        return self._epsilon

    @property
    def template_count(self) -> int:
        """Return the total number of indexed template clouds."""
        return len(self._template_labels)

    def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
        """Return up to ``k`` distinct character predictions sorted by confidence."""
        k = _require_int_at_least(k, 1, "k")
        if not sample.strokes:
            raise ValueError("sample.strokes must contain at least one stroke")

        query_cloud = normalize_cloud(resample_cloud(sample.strokes, n=self._num_points))
        diff = query_cloud[None, :, None, :] - self._template_clouds[:, None, :, :]
        dist_matrices = np.sqrt(np.sum(diff * diff, axis=3))

        best_by_label: dict[str, float] = {}
        for idx, label in enumerate(self._template_labels):
            prev = best_by_label.get(label, math.inf)
            distance = _greedy_match_from_matrix(dist_matrices[idx], self._step, cutoff=prev)
            if distance < prev:
                best_by_label[label] = distance

        ranked = sorted(best_by_label.items(), key=lambda item: (item[1], item[0]))[:k]
        return [
            Prediction(
                label=label,
                confidence=max(0.0, min(100.0, 100.0 / (1.0 + distance))),
            )
            for label, distance in ranked
        ]
