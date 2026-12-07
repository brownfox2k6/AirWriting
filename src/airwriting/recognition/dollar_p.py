"""Multi-stroke $P point-cloud recognizer (Vatavu, Anthony & Wobbrock, 2012)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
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


def _validate_non_neg_finite(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return float(value)


def _validate_positive_finite(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}")
    return float(value)


def _filter_micro_strokes(
    strokes: Sequence[Stroke],
    *,
    roi_aspect_ratio: float = 1.0,
    min_stroke_length: float = 0.025,
    min_relative_stroke_length: float = 0.12,
) -> tuple[Stroke, ...]:
    """Drop tiny accidental pen-down specks when substantive strokes exist."""
    if len(strokes) <= 1:
        return tuple(strokes)
    aspect = float(roi_aspect_ratio)
    lengths: list[float] = []
    for stroke in strokes:
        pts = stroke.points
        path_len = sum(
            math.hypot((p2.x - p1.x) * aspect, p2.y - p1.y)
            for p1, p2 in zip(pts, pts[1:], strict=False)
        )
        lengths.append(path_len)

    max_len = max(lengths)
    if max_len <= _EPSILON_LENGTH:
        return (strokes[0],)

    min_rel = float(min_relative_stroke_length) * max_len
    kept = tuple(
        stroke
        for stroke, path_len in zip(strokes, lengths, strict=True)
        if path_len >= min_stroke_length and path_len >= min_rel
    )
    if kept:
        return kept
    best_idx = max(range(len(strokes)), key=lambda idx: lengths[idx])
    return (strokes[best_idx],)


def preprocess_sample_for_recognition(
    sample: CharacterSample,
    *,
    roi_aspect_ratio: float = 1.0,
    min_stroke_length: float = 0.025,
    min_relative_stroke_length: float = 0.12,
    padding: float = 0.10,
) -> CharacterSample:
    """Filter stray micro-specks, correct webcam/ROI aspect distortion, and fit into ROI.

    Scales x-coordinates by ``roi_aspect_ratio`` before uniform bounding-box normalization
    into ``[padding, 1 - padding]^2`` so wide characters drawn in a 16:9 ROI keep true
    physical proportions instead of collapsing horizontally onto narrow symbols like ``1``.
    """
    if not sample.strokes:
        raise ValueError("sample.strokes must contain at least one stroke")
    aspect = _validate_positive_finite(roi_aspect_ratio, "roi_aspect_ratio")
    min_len = _validate_non_neg_finite(min_stroke_length, "min_stroke_length")
    min_rel = _validate_non_neg_finite(min_relative_stroke_length, "min_relative_stroke_length")
    if (
        isinstance(padding, bool)
        or not isinstance(padding, (int, float))
        or not math.isfinite(padding)
        or not (0.0 <= float(padding) < 0.45)
    ):
        raise ValueError(f"padding must be finite and in [0.0, 0.45), got {padding!r}")
    pad = float(padding)

    cleaned_strokes = _filter_micro_strokes(
        sample.strokes,
        roi_aspect_ratio=aspect,
        min_stroke_length=min_len,
        min_relative_stroke_length=min_rel,
    )
    all_px: list[float] = []
    all_py: list[float] = []
    for stroke in cleaned_strokes:
        for pt in stroke.points:
            all_px.append(float(pt.x) * aspect)
            all_py.append(float(pt.y))

    min_x, max_x = min(all_px), max(all_px)
    min_y, max_y = min(all_py), max(all_py)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    span = max(max_x - min_x, max_y - min_y)
    usable = 1.0 - 2.0 * pad

    normalized_strokes: list[Stroke] = []
    for stroke in cleaned_strokes:
        pts: list[TrajectoryPoint] = []
        for pt in stroke.points:
            if span <= _EPSILON_LENGTH:
                nx, ny = 0.5, 0.5
            else:
                scale = usable / span
                nx = min(1.0, max(0.0, 0.5 + (float(pt.x) * aspect - cx) * scale))
                ny = min(1.0, max(0.0, 0.5 + (float(pt.y) - cy) * scale))
            pts.append(TrajectoryPoint(x=nx, y=ny, t=pt.t))
        normalized_strokes.append(Stroke(points=tuple(pts)))

    return CharacterSample(
        label=sample.label,
        writer_id=sample.writer_id,
        mechanism=sample.mechanism,
        roi_size=sample.roi_size,
        strokes=tuple(normalized_strokes),
        timestamp_iso=sample.timestamp_iso,
        notes=sample.notes,
    )


def _cloud_bbox_ratios(points: NDArray[np.float64]) -> tuple[float, float]:
    """Return normalized ``(width / scale, height / scale)`` in ``[0.0, 1.0]^2``."""
    min_xy = np.min(points, axis=0)
    max_xy = np.max(points, axis=0)
    width = float(max_xy[0] - min_xy[0])
    height = float(max_xy[1] - min_xy[1])
    scale = max(width, height)
    if scale <= _EPSILON_LENGTH:
        return (0.0, 0.0)
    return (width / scale, height / scale)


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
    *,
    weights: tuple[float, ...] | None = None,
    weight_sum: float | None = None,
) -> float:
    n = int(dist_matrix.shape[0])
    sorted_cols: list[list[int]] = np.argsort(dist_matrix, axis=1).tolist()
    dist_rows: list[list[float]] = dist_matrix.tolist()
    if weights is None or weight_sum is None:
        w_list = tuple(1.0 - (k / n) for k in range(n))
        w_sum = sum(w_list)
    else:
        w_list = weights
        w_sum = weight_sum

    best = cutoff
    for start in range(0, n, step):
        matched = [False] * n
        total = 0.0
        limit = best * w_sum
        for k in range(n):
            row_idx = (start + k) % n
            row_d = dist_rows[row_idx]
            chosen_dist = 0.0
            for col_idx in sorted_cols[row_idx]:
                if not matched[col_idx]:
                    matched[col_idx] = True
                    chosen_dist = row_d[col_idx]
                    break
            total += w_list[k] * chosen_dist
            if total >= limit:
                break
        else:
            normalized_dist = total / w_sum
            if normalized_dist < best:
                best = normalized_dist
    return best


def _greedy_match_from_matrix(
    dist_matrix: NDArray[np.float64],
    step: int,
    cutoff: float = math.inf,
    *,
    weights: tuple[float, ...] | None = None,
    weight_sum: float | None = None,
) -> float:
    d_ab = _cloud_distance_one_way(
        dist_matrix, step, cutoff=cutoff, weights=weights, weight_sum=weight_sum
    )
    d_ba = _cloud_distance_one_way(
        dist_matrix.T, step, cutoff=d_ab, weights=weights, weight_sum=weight_sum
    )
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
        aspect_weight: float = 0.0,
        calibrated_confidence: bool = False,
        filter_micro_strokes: bool = False,
    ) -> None:
        if not templates:
            raise ValueError("templates must contain at least one CharacterSample")
        self._num_points = _require_int_at_least(num_points, 2, "num_points")
        self._epsilon = _validate_epsilon(epsilon)
        self._aspect_weight = _validate_non_neg_finite(aspect_weight, "aspect_weight")
        self._calibrated_confidence = bool(calibrated_confidence)
        self._filter_micro_strokes = bool(filter_micro_strokes)
        self._step = _compute_step(self._num_points, self._epsilon)

        labels: list[str] = []
        clouds: list[NDArray[np.float64]] = []
        aspects: list[tuple[float, float]] = []
        for sample in templates:
            if not isinstance(sample.label, str) or not sample.label:
                raise ValueError("Each template CharacterSample.label must be a non-empty string")
            labels.append(sample.label)
            cloud = normalize_cloud(resample_cloud(sample.strokes, n=self._num_points))
            clouds.append(cloud)
            aspects.append(_cloud_bbox_ratios(cloud))

        self._template_labels: tuple[str, ...] = tuple(labels)
        self._template_clouds: NDArray[np.float64] = np.stack(clouds, axis=0)
        self._template_aspects: NDArray[np.float64] = np.array(aspects, dtype=np.float64)
        self._flat_templates: NDArray[np.float64] = np.ascontiguousarray(
            self._template_clouds.reshape(-1, 2)
        )
        self._weights: tuple[float, ...] = tuple(
            1.0 - (idx / self._num_points) for idx in range(self._num_points)
        )
        self._weight_sum: float = sum(self._weights)
        starts = range(0, self._num_points, self._step)
        norm_weights = np.array(self._weights, dtype=np.float64) / self._weight_sum
        cyclic_weights = np.zeros((self._num_points, len(starts)), dtype=np.float64)
        for s_idx, start in enumerate(starts):
            for k_idx in range(self._num_points):
                cyclic_weights[(start + k_idx) % self._num_points, s_idx] = norm_weights[k_idx]
        self._cyclic_weights: NDArray[np.float64] = cyclic_weights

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

        query_strokes = (
            _filter_micro_strokes(sample.strokes) if self._filter_micro_strokes else sample.strokes
        )
        query_cloud = normalize_cloud(resample_cloud(query_strokes, n=self._num_points))
        n = self._num_points
        num_templates = len(self._template_labels)
        dist_matrices = (
            cdist(query_cloud, self._flat_templates, metric="euclidean")
            .reshape(n, num_templates, n)
            .transpose(1, 0, 2)
        )

        # Exact cyclic-shift lower bound per direction enables safe branch-and-bound pruning.
        rm = np.min(dist_matrices, axis=2)
        cm = np.min(dist_matrices, axis=1)
        lb_ab = np.min(rm @ self._cyclic_weights, axis=1)
        lb_ba = np.min(cm @ self._cyclic_weights, axis=1)

        if self._aspect_weight > 0.0:
            q_aspect = np.array(_cloud_bbox_ratios(query_cloud), dtype=np.float64)
            aspect_penalties = (
                0.5
                * self._aspect_weight
                * np.sum(np.abs(self._template_aspects - q_aspect), axis=1)
            )
        else:
            aspect_penalties = np.zeros(num_templates, dtype=np.float64)

        lower_bounds = np.minimum(lb_ab, lb_ba) + aspect_penalties
        ordered_indices: list[int] = np.argsort(lower_bounds).tolist()
        lb_list: list[float] = lower_bounds.tolist()
        raw_lb_ab: list[float] = lb_ab.tolist()
        raw_lb_ba: list[float] = lb_ba.tolist()
        ap_list: list[float] = aspect_penalties.tolist()

        best_by_label: dict[str, float] = {}
        for idx in ordered_indices:
            lb = lb_list[idx]
            if len(best_by_label) >= k:
                kth_best = sorted(best_by_label.values())[k - 1]
                if lb > kth_best + _EPSILON_LENGTH:
                    break
            else:
                kth_best = math.inf

            label = self._template_labels[idx]
            prev = best_by_label.get(label, math.inf)
            if prev == 0.0 or lb > prev + _EPSILON_LENGTH:
                continue

            cutoff = (
                prev
                if (label in best_by_label or len(best_by_label) < k)
                else min(prev, kth_best + 1e-9)
            )
            pen = ap_list[idx]
            raw_cutoff = cutoff - pen
            if raw_cutoff <= 0.0 and not math.isinf(cutoff):
                continue

            raw_distance = raw_cutoff
            mat = dist_matrices[idx]
            for oriented_mat, raw_dir_lb in ((mat, raw_lb_ab[idx]), (mat.T, raw_lb_ba[idx])):
                if raw_dir_lb < raw_distance + _EPSILON_LENGTH:
                    raw_distance = _cloud_distance_one_way(
                        oriented_mat,
                        self._step,
                        cutoff=raw_distance,
                        weights=self._weights,
                        weight_sum=self._weight_sum,
                    )
            distance = raw_distance + pen
            if distance < cutoff and distance < prev:
                best_by_label[label] = distance

        ranked = sorted(best_by_label.items(), key=lambda item: (item[1], item[0]))[:k]
        return [
            Prediction(
                label=label,
                confidence=(
                    max(0.0, min(100.0, 100.0 * math.exp(-3.8 * distance)))
                    if self._calibrated_confidence
                    else max(0.0, min(100.0, 100.0 / (1.0 + distance)))
                ),
            )
            for label, distance in ranked
        ]
