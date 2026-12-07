"""Tests for the Recognizer protocol and the $P point-cloud recognizer."""

from __future__ import annotations

import time
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
from airwriting.recognition import (
    AugmentConfig,
    DollarPRecognizer,
    Prediction,
    Recognizer,
    augment_sample,
    build_default_36_samples,
    greedy_cloud_match,
    normalize_cloud,
    resample_cloud,
)


def _make_sample(
    label: str,
    stroke_coords: list[list[tuple[float, float]]],
    *,
    writer_id: str = "tester",
) -> CharacterSample:
    t = 0.0
    strokes: list[Stroke] = []
    for raw_stroke in stroke_coords:
        pts: list[TrajectoryPoint] = []
        for x, y in raw_stroke:
            pts.append(TrajectoryPoint(x=x, y=y, t=t))
            t += 0.02
        strokes.append(Stroke(points=tuple(pts)))
    return CharacterSample(
        label=label,
        writer_id=writer_id,
        mechanism="M3",
        roi_size=(640, 480),
        strokes=tuple(strokes),
    )


def _offset_coords(
    stroke_coords: list[list[tuple[float, float]]],
    dx: float,
    dy: float,
    scale: float = 1.0,
) -> list[list[tuple[float, float]]]:
    return [
        [
            (min(0.98, max(0.02, x * scale + dx)), min(0.98, max(0.02, y * scale + dy)))
            for x, y in stroke
        ]
        for stroke in stroke_coords
    ]


# Canonical synthetic strokes for single- and multi-stroke letters/digits
_BASE_PATTERNS: dict[str, list[list[tuple[float, float]]]] = {
    "C": [[(0.75, 0.25), (0.50, 0.18), (0.28, 0.35), (0.28, 0.65), (0.50, 0.82), (0.75, 0.75)]],
    "L": [[(0.30, 0.20), (0.30, 0.80), (0.75, 0.80)]],
    "U": [[(0.25, 0.20), (0.25, 0.72), (0.50, 0.82), (0.75, 0.72), (0.75, 0.20)]],
    "A": [
        [(0.25, 0.80), (0.50, 0.20), (0.75, 0.80)],
        [(0.35, 0.56), (0.65, 0.56)],
    ],
    "E": [
        [(0.30, 0.20), (0.30, 0.80)],
        [(0.30, 0.20), (0.72, 0.20)],
        [(0.30, 0.50), (0.65, 0.50)],
        [(0.30, 0.80), (0.72, 0.80)],
    ],
    "H": [
        [(0.28, 0.20), (0.28, 0.80)],
        [(0.72, 0.20), (0.72, 0.80)],
        [(0.28, 0.50), (0.72, 0.50)],
    ],
    "K": [
        [(0.28, 0.20), (0.28, 0.80)],
        [(0.72, 0.20), (0.28, 0.52)],
        [(0.42, 0.42), (0.74, 0.80)],
    ],
    "X": [
        [(0.25, 0.20), (0.75, 0.80)],
        [(0.75, 0.20), (0.25, 0.80)],
    ],
    "4": [
        [(0.62, 0.20), (0.25, 0.60), (0.76, 0.60)],
        [(0.62, 0.20), (0.62, 0.82)],
    ],
    "5": [
        [(0.72, 0.20), (0.32, 0.20)],
        [(0.32, 0.20), (0.32, 0.48), (0.65, 0.50), (0.72, 0.68), (0.55, 0.82), (0.30, 0.78)],
    ],
}


def test_prediction_and_recognizer_protocol_contract() -> None:
    pred = Prediction(label="A", confidence=92.5)
    assert pred.label == "A"
    assert pred.confidence == 92.5
    with pytest.raises(FrozenInstanceError):
        pred.label = "B"  # type: ignore[misc]

    templates = [_make_sample(label, coords) for label, coords in _BASE_PATTERNS.items()]
    recognizer = DollarPRecognizer(templates)
    assert isinstance(recognizer, Recognizer)


def test_predict_top_k_returns_unique_sorted_labels_with_valid_confidence() -> None:
    templates: list[CharacterSample] = []
    offsets = [(0.0, 0.0, 1.0), (0.04, -0.03, 0.92), (-0.03, 0.05, 1.05)]
    for label, coords in _BASE_PATTERNS.items():
        for idx, (dx, dy, scale) in enumerate(offsets):
            templates.append(
                _make_sample(
                    label,
                    _offset_coords(coords, dx, dy, scale),
                    writer_id=f"w{idx}",
                )
            )

    recognizer = DollarPRecognizer(templates)

    for label, coords in _BASE_PATTERNS.items():
        query = _make_sample(label, _offset_coords(coords, 0.02, -0.01, 0.97), writer_id="query")
        preds = recognizer.predict_top_k(query, k=3)

        assert len(preds) == 3
        assert len({p.label for p in preds}) == len(preds)
        assert preds[0].label == label
        assert all(0.0 <= p.confidence <= 100.0 for p in preds)
        assert preds[0].confidence >= preds[1].confidence >= preds[2].confidence

    # When k exceeds the number of distinct classes, cap at distinct class count
    preds_all = recognizer.predict_top_k(_make_sample("C", _BASE_PATTERNS["C"]), k=50)
    assert len(preds_all) == len(_BASE_PATTERNS)
    assert len({p.label for p in preds_all}) == len(_BASE_PATTERNS)


@pytest.mark.parametrize("label", ["A", "E", "H", "K", "X", "4", "5"])
def test_multi_stroke_order_and_direction_invariance(label: str) -> None:
    templates = [_make_sample(lbl, coords) for lbl, coords in _BASE_PATTERNS.items()]
    recognizer = DollarPRecognizer(templates)
    coords = _BASE_PATTERNS[label]

    reversed_order = list(reversed(coords))
    reversed_direction = [list(reversed(stroke)) for stroke in coords]
    both_reversed = [list(reversed(stroke)) for stroke in reversed(coords)]

    for variant_name, variant_coords in (
        ("reversed_order", reversed_order),
        ("reversed_direction", reversed_direction),
        ("both_reversed", both_reversed),
    ):
        query = _make_sample(label, variant_coords, writer_id=variant_name)
        preds = recognizer.predict_top_k(query, k=3)
        assert preds[0].label == label, f"Expected {label} for {variant_name}, got {preds}"


def test_resample_cloud_does_not_bridge_pen_up_gap() -> None:
    # Two parallel horizontal strokes separated vertically by y=0.2 vs y=0.8 (gap in [0.3, 0.7])
    strokes = (
        Stroke(points=(TrajectoryPoint(0.1, 0.2, 0.0), TrajectoryPoint(0.9, 0.2, 0.2))),
        Stroke(points=(TrajectoryPoint(0.1, 0.8, 0.4), TrajectoryPoint(0.9, 0.8, 0.6))),
    )
    cloud = resample_cloud(strokes, n=32)
    assert cloud.shape == (32, 2)
    assert not np.any((cloud[:, 1] > 0.25) & (cloud[:, 1] < 0.75))


def test_zero_width_horizontal_and_degenerate_strokes_safe() -> None:
    vertical_one = _make_sample("1", [[(0.5, 0.2), (0.5, 0.8)]])
    horizontal_bar = _make_sample("I", [[(0.2, 0.5), (0.8, 0.5)]])
    square_zero = _make_sample("0", [[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8), (0.2, 0.2)]])

    for sample in (vertical_one, horizontal_bar, square_zero):
        cloud = normalize_cloud(resample_cloud(sample.strokes, n=32))
        assert cloud.shape == (32, 2)
        assert np.all(np.isfinite(cloud))
        assert np.allclose(np.mean(cloud, axis=0), 0.0, atol=1e-12)

    recognizer = DollarPRecognizer([vertical_one, horizontal_bar, square_zero])
    pred_v = recognizer.predict_top_k(vertical_one, k=3)
    pred_h = recognizer.predict_top_k(horizontal_bar, k=3)
    assert pred_v[0].label == "1"
    assert pred_v[0].confidence == pytest.approx(100.0)
    assert pred_h[0].label == "I"

    # Degenerate zero-length point strokes must not divide by zero or produce NaN
    dot_strokes = (Stroke(points=(TrajectoryPoint(0.4, 0.4, 0.0), TrajectoryPoint(0.4, 0.4, 0.1))),)
    dot_cloud = normalize_cloud(resample_cloud(dot_strokes, n=32))
    assert dot_cloud.shape == (32, 2)
    assert np.all(np.isfinite(dot_cloud))
    assert np.allclose(dot_cloud, 0.0, atol=1e-12)


def test_normalize_cloud_preserves_aspect_ratio() -> None:
    narrow_strokes = (
        Stroke(
            points=(
                TrajectoryPoint(0.45, 0.10, 0.0),
                TrajectoryPoint(0.55, 0.10, 0.1),
                TrajectoryPoint(0.55, 0.90, 0.2),
                TrajectoryPoint(0.45, 0.90, 0.3),
            )
        ),
    )
    normalized = normalize_cloud(resample_cloud(narrow_strokes, n=32))
    x_span = float(np.max(normalized[:, 0]) - np.min(normalized[:, 0]))
    y_span = float(np.max(normalized[:, 1]) - np.min(normalized[:, 1]))
    assert y_span == pytest.approx(1.0, abs=1e-6)
    assert x_span == pytest.approx(0.1 / 0.8, abs=0.02)


def test_resample_cloud_handles_more_strokes_than_n() -> None:
    many_strokes = tuple(
        Stroke(
            points=(
                TrajectoryPoint(0.1 + i * 0.01, 0.2, 0.0),
                TrajectoryPoint(0.1 + i * 0.01, 0.8, 0.1),
            )
        )
        for i in range(40)
    )
    cloud = resample_cloud(many_strokes, n=16)
    assert cloud.shape == (16, 2)
    assert np.all(np.isfinite(cloud))


def test_validation_errors_on_invalid_inputs() -> None:
    sample = _make_sample("C", _BASE_PATTERNS["C"])
    empty_label_sample = _make_sample("", _BASE_PATTERNS["C"])
    nan_stroke = (Stroke(points=(TrajectoryPoint(float("nan"), 0.2, 0.0),)),)

    with pytest.raises(ValueError):
        DollarPRecognizer([])
    with pytest.raises(ValueError):
        DollarPRecognizer([empty_label_sample])
    with pytest.raises(ValueError):
        DollarPRecognizer([sample], num_points=1)
    with pytest.raises(ValueError):
        DollarPRecognizer([sample], num_points=True)
    with pytest.raises(ValueError):
        DollarPRecognizer([sample], epsilon=1.5)
    with pytest.raises(ValueError):
        DollarPRecognizer([sample], epsilon=-0.1)
    with pytest.raises(ValueError):
        DollarPRecognizer([sample], epsilon=float("nan"))

    recognizer = DollarPRecognizer([sample])
    with pytest.raises(ValueError):
        recognizer.predict_top_k(sample, k=0)
    with pytest.raises(ValueError):
        recognizer.predict_top_k(sample, k=True)
    empty_sample = CharacterSample(
        label="C",
        writer_id="w",
        mechanism="M3",
        roi_size=(640, 480),
        strokes=(),
    )
    with pytest.raises(ValueError):
        recognizer.predict_top_k(empty_sample, k=3)
    with pytest.raises(ValueError):
        resample_cloud(sample.strokes, n=1)
    with pytest.raises(ValueError):
        resample_cloud((Stroke(points=()),), n=8)
    with pytest.raises(ValueError):
        resample_cloud(nan_stroke, n=8)
    with pytest.raises(ValueError):
        normalize_cloud(np.empty((0, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        normalize_cloud(np.array([[float("inf"), 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        greedy_cloud_match(np.zeros((8, 2)), np.zeros((16, 2)))
    with pytest.raises(ValueError):
        greedy_cloud_match(
            np.array([[float("nan"), 0.0], [0.0, 1.0]]),
            np.array([[0.0, 0.0], [0.0, 1.0]]),
        )
    with pytest.raises(ValueError):
        Prediction(label="", confidence=50.0)
    with pytest.raises(ValueError):
        Prediction(label="A", confidence=101.0)
    with pytest.raises(ValueError):
        Prediction(label="A", confidence=-1.0)
    with pytest.raises(ValueError):
        Prediction(label="A", confidence=True)
    with pytest.raises(ValueError):
        Prediction(label="A", confidence=float("nan"))


def test_cpu_latency_under_20ms_for_36_classes_108_templates() -> None:
    base_samples = build_default_36_samples()
    assert len(base_samples) == 36

    rng = np.random.default_rng(12345)
    aug_cfg = AugmentConfig(max_rotation_deg=6.0, scale_range=(0.95, 1.05), max_shift_ratio=0.04)
    templates: list[CharacterSample] = []
    for sample in base_samples.values():
        templates.append(sample)
        templates.append(augment_sample(sample, rng, aug_cfg))
        templates.append(augment_sample(sample, rng, aug_cfg))

    assert len(templates) == 108
    recognizer = DollarPRecognizer(templates)
    assert recognizer.template_count == 108

    queries = [augment_sample(sample, rng, aug_cfg) for sample in base_samples.values()]
    # Warm-up call
    recognizer.predict_top_k(queries[0], k=3)

    start = time.perf_counter()
    for query in queries:
        preds = recognizer.predict_top_k(query, k=3)
        assert len(preds) == 3
        assert len({p.label for p in preds}) == 3
        assert preds[0].label == query.label
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    avg_ms = elapsed_ms / len(queries)

    assert avg_ms < 20.0, f"Expected < 20ms/char on CPU, got {avg_ms:.2f}ms"


def test_predict_top_k_pruning_matches_brute_force_exact_results() -> None:
    base_samples = build_default_36_samples()
    rng = np.random.default_rng(777)
    aug_cfg = AugmentConfig(max_rotation_deg=8.0, scale_range=(0.92, 1.08), max_shift_ratio=0.05)
    templates: list[CharacterSample] = []
    for sample in base_samples.values():
        templates.append(sample)
        templates.append(augment_sample(sample, rng, aug_cfg))
        templates.append(augment_sample(sample, rng, aug_cfg))

    recognizer = DollarPRecognizer(templates)
    template_clouds = [
        (t.label, normalize_cloud(resample_cloud(t.strokes, n=recognizer.num_points)))
        for t in templates
    ]
    queries = [augment_sample(sample, rng, aug_cfg) for sample in list(base_samples.values())[:10]]

    for query in queries:
        q_cloud = normalize_cloud(resample_cloud(query.strokes, n=recognizer.num_points))
        brute_by_label: dict[str, float] = {}
        for label, t_cloud in template_clouds:
            dist = greedy_cloud_match(q_cloud, t_cloud, epsilon=recognizer.epsilon)
            prev = brute_by_label.get(label)
            if prev is None or dist < prev:
                brute_by_label[label] = dist
        sorted_brute = sorted(brute_by_label.items(), key=lambda item: (item[1], item[0]))

        for k in (1, 3, 10, 36):
            expected = [
                Prediction(
                    label=lbl,
                    confidence=max(0.0, min(100.0, 100.0 / (1.0 + d))),
                )
                for lbl, d in sorted_brute[:k]
            ]
            actual = recognizer.predict_top_k(query, k=k)
            assert [p.label for p in actual] == [p.label for p in expected]
            assert [p.confidence for p in actual] == pytest.approx(
                [p.confidence for p in expected], abs=1e-9
            )


def test_preprocess_aspect_ratio_filters_micro_speck_and_prevents_one_collapse() -> None:
    """Reproduce 16:9 horizontal squash + stray micro-dot causing 'H' to collapse onto '1'."""
    from airwriting.recognition import load_starter_templates, preprocess_sample_for_recognition

    # 3-stroke 'H' squashed by 16:9 ROI plus a stray top-right micro-dot (as seen in live M2)
    squashed_h_with_speck = _make_sample(
        "0",
        [
            [(0.78, 0.25), (0.785, 0.254)],  # stray micro-speck (~0.009 length)
            [(0.44, 0.42), (0.44, 0.72)],  # left vertical leg (narrow in ROI x)
            [(0.44, 0.56), (0.54, 0.56)],  # crossbar (appears narrow before 16:9 correction)
            [(0.54, 0.42), (0.54, 0.72)],  # right vertical leg
        ],
    )

    cleaned = preprocess_sample_for_recognition(
        squashed_h_with_speck,
        roi_aspect_ratio=16.0 / 9.0,
    )
    assert cleaned.num_strokes == 3  # stray micro-speck filtered out
    all_xs = [pt.x for s in cleaned.strokes for pt in s.points]
    all_ys = [pt.y for s in cleaned.strokes for pt in s.points]
    # Physical width should be comparable to height once 16:9 ratio (~0.10*1.78 vs 0.30) is restored
    width = max(all_xs) - min(all_xs)
    height = max(all_ys) - min(all_ys)
    assert width > 0.4 * height

    recognizer = DollarPRecognizer(
        load_starter_templates(),
        aspect_weight=0.35,
        calibrated_confidence=True,
        filter_micro_strokes=True,
    )
    preds = recognizer.predict_top_k(cleaned, k=3)
    assert preds[0].label == "H"
    assert preds[0].confidence > 70.0


def test_calibrated_confidence_and_aspect_penalty_separate_exact_from_mismatch() -> None:
    templates = [_make_sample(lbl, coords) for lbl, coords in _BASE_PATTERNS.items()]
    templates.append(_make_sample("1", [[(0.50, 0.16), (0.50, 0.84)]]))
    recognizer = DollarPRecognizer(
        templates,
        aspect_weight=0.35,
        calibrated_confidence=True,
        filter_micro_strokes=True,
    )

    exact_preds = recognizer.predict_top_k(_make_sample("H", _BASE_PATTERNS["H"]), k=3)
    assert exact_preds[0].label == "H"
    assert exact_preds[0].confidence == pytest.approx(100.0)
    assert exact_preds[1].confidence < 70.0  # runner-up drops well below 70% threshold

    # Vertical line must NOT beat wide 3-stroke 'H' when aspect_weight is enabled
    squashed_bar = _make_sample("1", [[(0.50, 0.20), (0.50, 0.80)]])
    bar_preds = recognizer.predict_top_k(squashed_bar, k=3)
    assert bar_preds[0].label == "1"

    # Scribble / unrecognizable shape produces confidence < 70% instead of fake ~90%
    weird_zigzag = _make_sample(
        "C",
        [[(0.2, 0.2), (0.8, 0.25), (0.25, 0.5), (0.8, 0.55), (0.2, 0.8), (0.8, 0.85)]],
    )
    weird_preds = recognizer.predict_top_k(weird_zigzag, k=3)
    assert weird_preds[0].confidence < 70.0
