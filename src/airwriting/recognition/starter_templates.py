"""Validated canonical trajectory templates for configured character labels."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from airwriting.config import AppConfig, load_config
from airwriting.core.trajectory import (
    CharacterSample,
    Stroke,
    TrajectoryPoint,
    TrajectoryValidationError,
    load_sample,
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

# Curated multi-style handwriting variants for live $P recognition accuracy without
# breaking the single canonical template per label returned by load_starter_templates().
_HANDWRITING_VARIANTS: dict[str, tuple[tuple[tuple[tuple[float, float], ...], ...], ...]] = {
    "0": (
        (
            (
                (0.50, 0.16),
                (0.34, 0.32),
                (0.34, 0.68),
                (0.50, 0.84),
                (0.66, 0.68),
                (0.66, 0.32),
                (0.50, 0.16),
            ),
        ),
        (
            (
                (0.50, 0.16),
                (0.68, 0.32),
                (0.68, 0.68),
                (0.50, 0.84),
                (0.32, 0.68),
                (0.32, 0.32),
                (0.50, 0.16),
            ),
        ),
        (
            (
                (0.50, 0.16),
                (0.32, 0.32),
                (0.32, 0.68),
                (0.50, 0.84),
                (0.68, 0.68),
                (0.68, 0.32),
                (0.50, 0.16),
            ),
            ((0.70, 0.20), (0.30, 0.80)),
        ),
    ),
    "1": (
        (((0.36, 0.30), (0.52, 0.16), (0.52, 0.84)),),
        (((0.38, 0.28), (0.50, 0.16), (0.50, 0.84)), ((0.36, 0.84), (0.64, 0.84))),
    ),
    "2": (
        (
            (
                (0.28, 0.28),
                (0.40, 0.17),
                (0.62, 0.17),
                (0.72, 0.32),
                (0.60, 0.52),
                (0.28, 0.84),
                (0.74, 0.84),
            ),
        ),
    ),
    "3": ((((0.30, 0.20), (0.70, 0.20), (0.48, 0.46), (0.70, 0.60), (0.64, 0.80), (0.30, 0.82)),),),
    "4": (
        (((0.26, 0.18), (0.26, 0.56), (0.74, 0.56)), ((0.64, 0.18), (0.64, 0.84))),
        (((0.28, 0.18), (0.28, 0.54), (0.72, 0.54), (0.60, 0.18), (0.60, 0.84)),),
        (((0.60, 0.16), (0.24, 0.60)), ((0.24, 0.60), (0.76, 0.60)), ((0.62, 0.16), (0.62, 0.84))),
    ),
    "5": (
        (
            (
                (0.72, 0.18),
                (0.30, 0.18),
                (0.30, 0.48),
                (0.62, 0.48),
                (0.74, 0.66),
                (0.56, 0.84),
                (0.28, 0.80),
            ),
        ),
    ),
    "6": (
        (
            (
                (0.66, 0.18),
                (0.36, 0.26),
                (0.28, 0.62),
                (0.46, 0.84),
                (0.70, 0.72),
                (0.64, 0.50),
                (0.32, 0.52),
            ),
        ),
    ),
    "7": (
        (((0.24, 0.18), (0.76, 0.18), (0.40, 0.84)), ((0.36, 0.52), (0.66, 0.52))),
        (((0.26, 0.18), (0.74, 0.18), (0.46, 0.84)),),
    ),
    "8": (
        (
            (
                (0.50, 0.16),
                (0.32, 0.30),
                (0.68, 0.66),
                (0.50, 0.84),
                (0.32, 0.66),
                (0.68, 0.30),
                (0.50, 0.16),
            ),
        ),
    ),
    "9": (
        (
            (
                (0.70, 0.32),
                (0.54, 0.16),
                (0.32, 0.26),
                (0.32, 0.48),
                (0.58, 0.52),
                (0.70, 0.32),
                (0.56, 0.84),
            ),
        ),
    ),
    "A": (
        (((0.24, 0.82), (0.50, 0.18), (0.76, 0.82)), ((0.34, 0.57), (0.66, 0.57))),
        (((0.30, 0.84), (0.50, 0.18), (0.70, 0.84)), ((0.36, 0.58), (0.64, 0.58))),
        (((0.22, 0.84), (0.50, 0.16), (0.78, 0.84), (0.64, 0.56), (0.32, 0.56)),),
        (
            (
                (0.66, 0.36),
                (0.48, 0.28),
                (0.28, 0.46),
                (0.30, 0.72),
                (0.48, 0.82),
                (0.66, 0.68),
                (0.66, 0.34),
                (0.66, 0.82),
                (0.76, 0.82),
            ),
        ),
    ),
    "B": (
        (
            (
                (0.28, 0.16),
                (0.28, 0.84),
                (0.64, 0.80),
                (0.68, 0.60),
                (0.30, 0.50),
                (0.66, 0.38),
                (0.62, 0.18),
                (0.28, 0.16),
            ),
        ),
        (
            (
                (0.30, 0.16),
                (0.30, 0.84),
                (0.54, 0.82),
                (0.70, 0.66),
                (0.66, 0.48),
                (0.46, 0.44),
                (0.30, 0.56),
            ),
        ),
        (
            (
                (0.24, 0.58),
                (0.42, 0.34),
                (0.46, 0.18),
                (0.38, 0.18),
                (0.34, 0.36),
                (0.34, 0.80),
                (0.54, 0.82),
                (0.68, 0.66),
                (0.62, 0.50),
                (0.46, 0.54),
                (0.74, 0.52),
            ),
        ),
    ),
    "D": (
        (((0.28, 0.16), (0.28, 0.84), (0.64, 0.78), (0.76, 0.50), (0.64, 0.22), (0.28, 0.16)),),
        (
            (
                (0.68, 0.48),
                (0.48, 0.44),
                (0.28, 0.58),
                (0.30, 0.76),
                (0.48, 0.84),
                (0.68, 0.70),
                (0.68, 0.16),
                (0.68, 0.84),
            ),
        ),
    ),
    "E": (
        (((0.72, 0.18), (0.28, 0.18), (0.28, 0.82), (0.72, 0.82)), ((0.28, 0.50), (0.64, 0.50))),
        (
            (
                (0.72, 0.22),
                (0.34, 0.22),
                (0.28, 0.42),
                (0.58, 0.50),
                (0.28, 0.58),
                (0.34, 0.80),
                (0.74, 0.80),
            ),
        ),
        (
            (
                (0.28, 0.54),
                (0.70, 0.50),
                (0.66, 0.32),
                (0.48, 0.24),
                (0.30, 0.38),
                (0.28, 0.64),
                (0.44, 0.82),
                (0.72, 0.76),
            ),
        ),
    ),
    "F": (
        (((0.72, 0.18), (0.28, 0.18), (0.28, 0.84)), ((0.28, 0.50), (0.64, 0.50))),
        (((0.68, 0.24), (0.56, 0.16), (0.44, 0.24), (0.44, 0.84)), ((0.28, 0.46), (0.64, 0.46))),
    ),
    "G": (
        (
            (
                (0.72, 0.26),
                (0.48, 0.16),
                (0.26, 0.36),
                (0.26, 0.66),
                (0.50, 0.84),
                (0.74, 0.72),
                (0.74, 0.52),
                (0.52, 0.52),
            ),
        ),
        (
            (
                (0.64, 0.30),
                (0.48, 0.20),
                (0.30, 0.30),
                (0.30, 0.48),
                (0.48, 0.54),
                (0.64, 0.38),
                (0.64, 0.76),
                (0.52, 0.84),
                (0.36, 0.78),
                (0.40, 0.64),
                (0.74, 0.52),
            ),
        ),
    ),
    "H": (
        (((0.34, 0.18), (0.34, 0.82)), ((0.66, 0.18), (0.66, 0.82)), ((0.34, 0.50), (0.66, 0.50))),
        (((0.20, 0.18), (0.20, 0.82)), ((0.80, 0.18), (0.80, 0.82)), ((0.20, 0.50), (0.80, 0.50))),
        (((0.26, 0.18), (0.26, 0.82)), ((0.26, 0.50), (0.74, 0.50)), ((0.74, 0.18), (0.74, 0.82))),
        (((0.26, 0.16), (0.26, 0.84), (0.26, 0.50), (0.74, 0.50), (0.74, 0.16), (0.74, 0.84)),),
        (
            (
                (0.32, 0.18),
                (0.32, 0.82),
                (0.32, 0.54),
                (0.48, 0.44),
                (0.64, 0.50),
                (0.68, 0.66),
                (0.68, 0.82),
            ),
        ),
        (
            (
                (0.24, 0.64),
                (0.36, 0.58),
                (0.48, 0.40),
                (0.54, 0.20),
                (0.48, 0.16),
                (0.42, 0.26),
                (0.42, 0.54),
                (0.42, 0.82),
                (0.48, 0.66),
                (0.58, 0.60),
                (0.66, 0.72),
                (0.76, 0.74),
            ),
        ),
        (
            (
                (0.20, 0.66),
                (0.34, 0.54),
                (0.52, 0.30),
                (0.54, 0.18),
                (0.44, 0.18),
                (0.38, 0.34),
                (0.40, 0.64),
                (0.40, 0.84),
                (0.46, 0.62),
                (0.58, 0.56),
                (0.68, 0.74),
                (0.80, 0.76),
            ),
        ),
    ),
    "I": (
        (((0.38, 0.18), (0.62, 0.18)), ((0.50, 0.18), (0.50, 0.82)), ((0.38, 0.82), (0.62, 0.82))),
        (
            ((0.50, 0.42), (0.50, 0.82)),
            ((0.48, 0.20), (0.52, 0.20), (0.52, 0.24), (0.48, 0.24), (0.48, 0.20)),
        ),
    ),
    "J": (
        (((0.34, 0.18), (0.74, 0.18)), ((0.60, 0.18), (0.60, 0.68), (0.44, 0.84), (0.28, 0.72))),
    ),
    "K": (
        (((0.28, 0.18), (0.28, 0.82)), ((0.72, 0.18), (0.28, 0.50), (0.74, 0.82))),
        (((0.30, 0.16), (0.30, 0.84), (0.30, 0.54), (0.66, 0.34), (0.40, 0.52), (0.72, 0.82)),),
    ),
    "L": (
        (
            (
                (0.26, 0.70),
                (0.44, 0.48),
                (0.56, 0.22),
                (0.48, 0.16),
                (0.40, 0.28),
                (0.40, 0.64),
                (0.44, 0.82),
                (0.64, 0.82),
                (0.76, 0.74),
            ),
        ),
    ),
    "M": (
        (
            ((0.20, 0.82), (0.20, 0.18)),
            ((0.20, 0.18), (0.50, 0.56)),
            ((0.50, 0.56), (0.80, 0.18)),
            ((0.80, 0.18), (0.80, 0.82)),
        ),
        (((0.20, 0.82), (0.20, 0.18)), ((0.20, 0.18), (0.50, 0.56), (0.80, 0.18), (0.80, 0.82))),
        (
            (
                (0.18, 0.78),
                (0.18, 0.32),
                (0.32, 0.28),
                (0.48, 0.40),
                (0.50, 0.78),
                (0.50, 0.40),
                (0.66, 0.28),
                (0.80, 0.40),
                (0.82, 0.78),
            ),
        ),
    ),
    "N": (
        (((0.24, 0.82), (0.24, 0.18)), ((0.24, 0.18), (0.76, 0.82)), ((0.76, 0.82), (0.76, 0.18))),
        (((0.28, 0.80), (0.28, 0.24), (0.28, 0.44), (0.48, 0.28), (0.68, 0.42), (0.72, 0.80)),),
    ),
    "O": (
        (
            (
                (0.50, 0.16),
                (0.24, 0.34),
                (0.24, 0.66),
                (0.50, 0.84),
                (0.76, 0.66),
                (0.76, 0.34),
                (0.50, 0.16),
            ),
        ),
    ),
    "P": ((((0.28, 0.84), (0.28, 0.16), (0.64, 0.18), (0.72, 0.34), (0.62, 0.50), (0.28, 0.50)),),),
    "Q": (
        (
            (
                (0.50, 0.16),
                (0.24, 0.34),
                (0.24, 0.66),
                (0.50, 0.82),
                (0.74, 0.66),
                (0.74, 0.34),
                (0.50, 0.16),
            ),
            ((0.54, 0.60), (0.80, 0.84)),
        ),
    ),
    "R": (
        (
            ((0.28, 0.16), (0.28, 0.84)),
            ((0.28, 0.16), (0.64, 0.18), (0.70, 0.34), (0.58, 0.50), (0.28, 0.50), (0.74, 0.84)),
        ),
        (((0.34, 0.82), (0.34, 0.24), (0.34, 0.44), (0.50, 0.26), (0.68, 0.32), (0.74, 0.42)),),
        (
            (
                (0.24, 0.74),
                (0.38, 0.46),
                (0.44, 0.26),
                (0.62, 0.28),
                (0.56, 0.56),
                (0.62, 0.78),
                (0.78, 0.72),
            ),
        ),
    ),
    "T": (
        (((0.22, 0.20), (0.78, 0.20)), ((0.50, 0.20), (0.50, 0.84))),
        (((0.46, 0.18), (0.46, 0.72), (0.56, 0.82), (0.72, 0.76)), ((0.28, 0.38), (0.68, 0.38))),
    ),
    "Y": (
        (((0.24, 0.18), (0.50, 0.50)), ((0.76, 0.18), (0.50, 0.50)), ((0.50, 0.50), (0.50, 0.84))),
    ),
    "Z": (
        (((0.22, 0.18), (0.78, 0.18), (0.22, 0.82), (0.78, 0.82)), ((0.34, 0.50), (0.66, 0.50))),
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


def _build_template_from_strokes(
    label: str,
    source_strokes: Sequence[Stroke],
    config: AppConfig,
    *,
    writer_id: str = "starter-template",
    notes: str = "Canonical geometric starter template.",
) -> CharacterSample:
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
        writer_id=writer_id,
        mechanism="starter_template",
        roi_size=(640, 480),
        strokes=tuple(strokes),
        notes=notes,
    )
    validate_sample(sample, config)
    return sample


def _paths_to_strokes(paths: tuple[tuple[tuple[float, float], ...], ...]) -> tuple[Stroke, ...]:
    return tuple(
        Stroke(
            points=tuple(
                TrajectoryPoint(x=x, y=y, t=point_index * _SAMPLE_PERIOD_S)
                for point_index, (x, y) in enumerate(path)
            )
        )
        for path in paths
    )


def _custom_strokes(label: str, stroke_count: int) -> tuple[Stroke, ...]:
    """Build explicitly defined geometry for supported custom label/count pairs."""
    paths = _CUSTOM_STROKE_PATHS.get((label, stroke_count))
    if paths is None:
        raise ValueError(
            f"No starter geometry is defined for configured label {label!r} "
            f"with {stroke_count} stroke(s)"
        )
    return _paths_to_strokes(paths)


def _fresh_template(
    label: str, source: CharacterSample | None, config: AppConfig
) -> CharacterSample:
    expected = config.characters.expected_strokes(label)
    source_strokes = (
        source.strokes if source is not None and source.num_strokes == expected else None
    )
    if source_strokes is None:
        source_strokes = _custom_strokes(label, expected)
    return _build_template_from_strokes(label, source_strokes, config)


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


def load_recognition_templates(
    config: AppConfig | None = None,
    *,
    extra_data_dir: Path | str | None = None,
    max_extra_per_label: int = 5,
) -> list[CharacterSample]:
    """Load starter templates plus multi-style handwriting variants for live recognition."""
    selected_config = load_config() if config is None else config
    templates = load_starter_templates(selected_config)
    valid_labels = set(selected_config.characters.all_labels)

    for label in selected_config.characters.all_labels:
        variants = _HANDWRITING_VARIANTS.get(label, ())
        for idx, paths in enumerate(variants, start=1):
            templates.append(
                _build_template_from_strokes(
                    label,
                    _paths_to_strokes(paths),
                    selected_config,
                    writer_id=f"variant-{idx}",
                    notes="Curated handwriting style variant.",
                )
            )

    if extra_data_dir is not None and max_extra_per_label > 0:
        extra_root = Path(extra_data_dir)
        if extra_root.is_dir():
            counts: dict[str, int] = {}
            for json_path in sorted(extra_root.rglob("*.json")):
                try:
                    sample = load_sample(json_path, config=selected_config)
                except (TrajectoryValidationError, OSError):
                    continue
                if sample.label not in valid_labels:
                    continue
                used = counts.get(sample.label, 0)
                if used >= max_extra_per_label:
                    continue
                counts[sample.label] = used + 1
                templates.append(sample)

    return templates
