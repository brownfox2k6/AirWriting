"""Validated canonical trajectory templates for configured character labels."""

from __future__ import annotations

import math
from collections.abc import Sequence

from airwriting.config import AppConfig, load_config
from airwriting.core.trajectory import (
    CharacterSample,
    Stroke,
    TrajectoryPoint,
    validate_sample,
)
from airwriting.recognition.renderer import build_default_36_samples

_SAFE_MIN = 0.15
_SAFE_MAX = 0.85
_SAMPLE_PERIOD_S = 0.04

_CUSTOM_STROKE_PATHS: dict[tuple[str, int], tuple[tuple[tuple[float, float], ...], ...]] = {
    ("A", 2): (
        ((0.24, 0.82), (0.50, 0.18), (0.76, 0.82)),
        ((0.34, 0.57), (0.66, 0.57)),
    ),
    ("?", 2): (
        (
            (0.27, 0.34),
            (0.32, 0.24),
            (0.43, 0.19),
            (0.57, 0.19),
            (0.68, 0.25),
            (0.72, 0.35),
            (0.68, 0.44),
            (0.58, 0.51),
            (0.50, 0.58),
            (0.50, 0.66),
        ),
        ((0.48, 0.76), (0.52, 0.76), (0.52, 0.80), (0.48, 0.80), (0.48, 0.76)),
    ),
}


def _resample_stroke(points: Sequence[TrajectoryPoint]) -> list[tuple[float, float]]:
    """Resample a polyline uniformly by arc length, with at least four points."""
    coordinates = [
        (min(_SAFE_MAX, max(_SAFE_MIN, point.x)), min(_SAFE_MAX, max(_SAFE_MIN, point.y)))
        for point in points
    ]
    cumulative = [0.0]
    for first, second in zip(coordinates, coordinates[1:], strict=False):
        cumulative.append(cumulative[-1] + math.hypot(second[0] - first[0], second[1] - first[1]))

    point_count = max(4, len(coordinates))
    total_length = cumulative[-1]
    if total_length <= 1e-12:
        return [coordinates[0]] * point_count

    result: list[tuple[float, float]] = []
    segment_index = 0
    for sample_index in range(point_count):
        target = total_length * sample_index / (point_count - 1)
        while segment_index < len(cumulative) - 2 and cumulative[segment_index + 1] < target:
            segment_index += 1
        segment_start = cumulative[segment_index]
        segment_end = cumulative[segment_index + 1]
        first = coordinates[segment_index]
        second = coordinates[segment_index + 1]
        fraction = (
            0.0
            if segment_end == segment_start
            else (target - segment_start) / (segment_end - segment_start)
        )
        result.append(
            (
                first[0] + (second[0] - first[0]) * fraction,
                first[1] + (second[1] - first[1]) * fraction,
            )
        )
    return result


def _custom_strokes(label: str, stroke_count: int) -> tuple[Stroke, ...]:
    """Build explicitly defined geometry for supported custom label/count pairs."""
    paths = _CUSTOM_STROKE_PATHS.get((label, stroke_count))
    if paths is None:
        raise ValueError(
            f"No starter geometry is defined for configured label {label!r} "
            f"with {stroke_count} stroke(s)"
        )
    return tuple(
        Stroke(
            points=tuple(
                TrajectoryPoint(x=x, y=y, t=point_index * _SAMPLE_PERIOD_S)
                for point_index, (x, y) in enumerate(path)
            )
        )
        for path in paths
    )


def _fresh_template(
    label: str, source: CharacterSample | None, config: AppConfig
) -> CharacterSample:
    expected = config.characters.expected_strokes(label)
    source_strokes = (
        source.strokes if source is not None and source.num_strokes == expected else None
    )
    if source_strokes is None:
        source_strokes = _custom_strokes(label, expected)

    strokes: list[Stroke] = []
    elapsed_points = 0
    for source_stroke in source_strokes:
        coordinates = _resample_stroke(source_stroke.points)
        points = tuple(
            TrajectoryPoint(x=x, y=y, t=(elapsed_points + index) * _SAMPLE_PERIOD_S)
            for index, (x, y) in enumerate(coordinates)
        )
        strokes.append(Stroke(points=points))
        elapsed_points += len(points)

    sample = CharacterSample(
        label=label,
        writer_id="starter-template",
        mechanism="starter_template",
        roi_size=(640, 480),
        strokes=tuple(strokes),
        notes="Canonical geometric starter template.",
    )
    validate_sample(sample, config)
    return sample


def load_starter_templates(config: AppConfig | None = None) -> list[CharacterSample]:
    """Return a fresh primary geometric template for every configured label, in config order."""
    selected_config = load_config() if config is None else config
    source_templates = build_default_36_samples()
    templates: list[CharacterSample] = []
    for label in selected_config.characters.all_labels:
        templates.append(_fresh_template(label, source_templates.get(label), selected_config))
    return templates


def get_reference_template(label: str, config: AppConfig | None = None) -> CharacterSample:
    """Return a fresh primary template for ``label`` or raise ``KeyError`` if unknown."""
    selected_config = load_config() if config is None else config
    if label not in selected_config.characters.all_labels:
        raise KeyError(f"Unknown character label: {label!r}")
    source = build_default_36_samples().get(label)
    return _fresh_template(label, source, selected_config)
