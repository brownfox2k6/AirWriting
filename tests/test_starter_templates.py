"""Tests for the public starter trajectory template API."""

from __future__ import annotations

from dataclasses import replace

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
