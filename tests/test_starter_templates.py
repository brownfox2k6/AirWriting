"""Tests for the public starter trajectory template API."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from airwriting.config import CharacterSetConfig, load_config
from airwriting.core.trajectory import validate_sample
from airwriting.recognition.starter_templates import (
    get_reference_template,
    load_starter_templates,
)


def test_starter_templates_cover_and_match_every_configured_character() -> None:
    config = load_config()
    templates = load_starter_templates(config)
    by_label = {sample.label: sample for sample in templates}

    assert tuple(by_label) == config.characters.all_labels
    for label, sample in by_label.items():
        assert get_reference_template(label, config) == sample
        validate_sample(sample, config)
        assert sample.num_strokes == config.characters.expected_strokes(label)
        assert all(len(stroke.points) >= 4 for stroke in sample.strokes)
        assert all(
            0.15 <= point.x <= 0.85 and 0.15 <= point.y <= 0.85
            for stroke in sample.strokes
            for point in stroke.points
        )
        timestamps = [point.t for stroke in sample.strokes for point in stroke.points]
        assert all(
            next_time > time for time, next_time in zip(timestamps, timestamps[1:], strict=False)
        )


def test_reference_template_matches_requested_label_and_is_fresh() -> None:
    config = load_config()

    first = get_reference_template("E", config)
    second = get_reference_template("E", config)

    assert first.label == "E"
    assert first.num_strokes == config.characters.expected_strokes("E")
    assert first == second
    assert first is not second
    assert first.strokes is not second.strokes


def test_custom_config_controls_template_coverage_and_order() -> None:
    config = load_config()
    custom_config = replace(
        config,
        characters=CharacterSetConfig(expected_strokes_map={"C": 1, "E": 4}),
    )

    templates = load_starter_templates(custom_config)

    assert [sample.label for sample in templates] == ["C", "E"]
    assert [sample.num_strokes for sample in templates] == [1, 4]
    assert get_reference_template("E", custom_config).label == "E"


def test_custom_config_can_add_a_label_and_override_stroke_count() -> None:
    config = load_config(overrides={"characters": {"expected_strokes": {"?": 2, "A": 2}}})

    templates = load_starter_templates(config)
    by_label = {sample.label: sample for sample in templates}

    assert tuple(by_label) == config.characters.all_labels
    assert by_label["?"].num_strokes == 2
    assert by_label["A"].num_strokes == 2
    for label in ("?", "A"):
        validate_sample(by_label[label], config)


def test_custom_two_stroke_a_uses_a_semantic_crossbar() -> None:
    config = load_config(overrides={"characters": {"expected_strokes": {"A": 2}}})

    sample = get_reference_template("A", config)

    assert sample.num_strokes == 2
    crossbar = sample.strokes[1].points
    assert max(point.y for point in crossbar) - min(point.y for point in crossbar) < 1e-9
    assert crossbar[0].x < 0.5 < crossbar[-1].x


def test_unsupported_custom_geometry_fails_clearly() -> None:
    config = load_config(overrides={"characters": {"expected_strokes": {"@": 1}}})

    with pytest.raises(ValueError, match="No starter geometry"):
        load_starter_templates(config)


def test_unknown_reference_label_raises_key_error() -> None:
    with pytest.raises(KeyError, match="Unknown character label"):
        get_reference_template("?", load_config())


def test_starter_templates_are_deterministic() -> None:
    first = load_starter_templates()
    second = load_starter_templates()

    assert first == second
    assert all(left is not right for left, right in zip(first, second, strict=True))


def test_load_recognition_templates_covers_handwriting_variants_and_extra_dir(
    tmp_path: Path,
) -> None:
    from airwriting.core.trajectory import Stroke, TrajectoryPoint, save_sample
    from airwriting.recognition.factory import create_recognizer
    from airwriting.recognition.starter_templates import load_recognition_templates

    config = load_config()
    templates = load_recognition_templates(config)
    assert len(templates) > 60
    assert {s.label for s in templates} == set(config.characters.all_labels)
    for sample in templates:
        validate_sample(sample, config)

    recognizer = create_recognizer(config)

    # Real-world handwriting styles missing from single rigid prototypes:
    def _sample_from(label: str, pts_list: list[list[tuple[float, float]]]) -> object:
        from airwriting.core.trajectory import CharacterSample

        t = 0.0
        strokes = []
        for s_pts in pts_list:
            pts = []
            for x, y in s_pts:
                pts.append(TrajectoryPoint(x=x, y=y, t=t))
                t += 0.02
            strokes.append(Stroke(points=tuple(pts)))
        return CharacterSample(
            label=label,
            writer_id="user",
            mechanism="M2",
            roi_size=(640, 480),
            strokes=tuple(strokes),
        )

    # 1) Open-top 2-stroke '4'  2) Crossed '7'  3) 2-stroke 'A'  4) Single-stroke 'I'  5) Hat '1'
    natural_queries = {
        "4": [[(0.28, 0.18), (0.28, 0.56), (0.74, 0.56)], [(0.66, 0.18), (0.66, 0.84)]],
        "7": [[(0.24, 0.18), (0.76, 0.18), (0.40, 0.84)], [(0.36, 0.52), (0.66, 0.52)]],
        "A": [[(0.24, 0.82), (0.50, 0.18), (0.76, 0.82)], [(0.34, 0.57), (0.66, 0.57)]],
        "1": [[(0.38, 0.30), (0.52, 0.16), (0.52, 0.84)]],
    }
    for expected_label, raw_strokes in natural_queries.items():
        q = _sample_from(expected_label, raw_strokes)
        preds = recognizer.predict_top_k(q, k=3)  # type: ignore[arg-type]
        assert preds[0].label == expected_label, f"{expected_label} -> {preds}"

    # Optional extra_data_dir appends valid user samples and ignores corrupt JSONs
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    save_sample(
        _sample_from("Z", [[(0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)]]),  # type: ignore[arg-type]
        extra_dir / "z_custom.json",
    )
    (extra_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")
    merged = load_recognition_templates(config, extra_data_dir=extra_dir)
    assert len(merged) == len(templates) + 1


def test_lowercase_cursive_and_variant_trajectories_recognized_by_both_models() -> None:
    from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
    from airwriting.recognition.factory import create_recognizer

    def _make(label: str, strokes_pts: list[list[tuple[float, float]]]) -> CharacterSample:
        t = 0.0
        strokes = []
        for s_pts in strokes_pts:
            pts = []
            for x, y in s_pts:
                pts.append(TrajectoryPoint(x=x, y=y, t=t))
                t += 0.03
            strokes.append(Stroke(points=tuple(pts)))
            t += 0.1
        return CharacterSample(
            label=label,
            writer_id="regression",
            mechanism="M2",
            roi_size=(640, 480),
            strokes=tuple(strokes),
        )

    queries: list[tuple[str, CharacterSample]] = [
        (
            "H",
            _make(
                "H",
                [
                    [
                        (0.26, 0.65),
                        (0.34, 0.64),
                        (0.42, 0.58),
                        (0.47, 0.45),
                        (0.52, 0.30),
                        (0.54, 0.22),
                        (0.50, 0.20),
                        (0.46, 0.26),
                        (0.45, 0.42),
                        (0.45, 0.60),
                        (0.45, 0.80),
                        (0.46, 0.72),
                        (0.50, 0.64),
                        (0.56, 0.62),
                        (0.62, 0.68),
                        (0.68, 0.75),
                        (0.74, 0.74),
                    ]
                ],
            ),
        ),
        (
            "H",
            _make(
                "H",
                [
                    [
                        (0.32, 0.18),
                        (0.32, 0.82),
                        (0.32, 0.52),
                        (0.48, 0.44),
                        (0.64, 0.50),
                        (0.68, 0.82),
                    ]
                ],
            ),
        ),
        (
            "A",
            _make(
                "A",
                [
                    [
                        (0.66, 0.36),
                        (0.48, 0.28),
                        (0.28, 0.46),
                        (0.30, 0.72),
                        (0.48, 0.82),
                        (0.66, 0.68),
                        (0.66, 0.34),
                        (0.66, 0.82),
                        (0.76, 0.82),
                    ]
                ],
            ),
        ),
        (
            "D",
            _make(
                "D",
                [
                    [
                        (0.68, 0.48),
                        (0.48, 0.44),
                        (0.28, 0.58),
                        (0.30, 0.76),
                        (0.48, 0.84),
                        (0.68, 0.70),
                        (0.68, 0.16),
                        (0.68, 0.84),
                    ]
                ],
            ),
        ),
        (
            "E",
            _make(
                "E",
                [
                    [
                        (0.28, 0.54),
                        (0.70, 0.50),
                        (0.66, 0.32),
                        (0.48, 0.24),
                        (0.30, 0.38),
                        (0.28, 0.64),
                        (0.44, 0.82),
                        (0.72, 0.76),
                    ]
                ],
            ),
        ),
        (
            "R",
            _make(
                "R",
                [
                    [
                        (0.34, 0.82),
                        (0.34, 0.24),
                        (0.34, 0.44),
                        (0.50, 0.26),
                        (0.68, 0.32),
                        (0.74, 0.42),
                    ]
                ],
            ),
        ),
        (
            "T",
            _make(
                "T",
                [
                    [(0.46, 0.18), (0.46, 0.72), (0.56, 0.82), (0.72, 0.76)],
                    [(0.28, 0.38), (0.68, 0.38)],
                ],
            ),
        ),
        (
            "0",
            _make(
                "0",
                [
                    [
                        (0.50, 0.16),
                        (0.32, 0.32),
                        (0.32, 0.68),
                        (0.50, 0.84),
                        (0.68, 0.68),
                        (0.68, 0.32),
                        (0.50, 0.16),
                    ],
                    [(0.70, 0.20), (0.30, 0.80)],
                ],
            ),
        ),
        (
            "S",
            _make(
                "S",
                [
                    [
                        (pt.x, pt.y)
                        for pt in reversed(
                            get_reference_template("S", load_config()).strokes[0].points
                        )
                    ]
                ],
            ),
        ),
    ]

    for model_id in ("mobilenet_v3", "dollar_p"):
        recognizer = create_recognizer(
            load_config(overrides={"recognition": {"active_model": model_id}})
        )
        for expected, sample in queries:
            preds = recognizer.predict_top_k(sample, k=3)
            assert preds[0].label == expected, f"{model_id} expected {expected}, got {preds}"
