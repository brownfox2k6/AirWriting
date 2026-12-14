"""Tests for pure-Python mechanism guides, tuned config validation, and ThresholdPanel."""

from __future__ import annotations

import pytest

from airwriting.config import ConfigValidationError, load_config
from airwriting.ui.threshold_panel import (
    DemoMechanismId,
    MechanismGuide,
    build_tuned_config,
    get_mechanism_guide,
)


def test_get_mechanism_guide_exposes_distinct_vietnamese_instructions() -> None:
    guides = {mech_id: get_mechanism_guide(mech_id) for mech_id in DemoMechanismId}

    assert all(isinstance(g, MechanismGuide) for g in guides.values())
    assert len({g.title for g in guides.values()}) == 3

    m1 = guides[DemoMechanismId.M1]
    assert "0.4" in m1.pen_down or "giữ" in m1.pen_down.lower()
    assert "chờ" in m1.commit.lower() or "roi" in m1.commit.lower()

    m2 = guides[DemoMechanismId.M2]
    assert "chụm" in m2.pen_down.lower()
    assert "mở" in m2.pen_up.lower()
    assert "ngưng" in m2.commit.lower()
    assert "roi" in m2.commit.lower()

    m3 = guides[DemoMechanismId.M3]
    assert "space" in m3.pen_down.lower()
    assert "space" in m3.pen_up.lower()
    assert "enter" in m3.commit.lower()

    for mech_id, guide in guides.items():
        summary = guide.formatted_summary()
        assert mech_id.label in summary
        assert "Hạ bút" in summary
        assert "Nhấc bút" in summary
        assert "Chốt" in summary

    custom = build_tuned_config(
        load_config(),
        dwell_start_s=0.30,
        m1_commit_timeout_s=0.80,
        m2_commit_hold_s=0.40,
        m2_commit_timeout_s=1.20,
    )
    m1_custom = get_mechanism_guide(DemoMechanismId.M1, config=custom)
    assert "0.30s" in m1_custom.pen_down
    assert "0.80s" in m1_custom.commit
    m2_custom = get_mechanism_guide(DemoMechanismId.M2, config=custom)
    assert "1.20s" in m2_custom.commit

    # Single-line compact hint reflects active thresholds without newlines
    assert DemoMechanismId.M1.short_label == "M1 Giữ"
    for mech_id, guide in guides.items():
        hint = guide.compact_hint()
        assert "\n" not in hint
        assert len(hint) <= 95
        assert mech_id.short_label
    assert "0.30s" in m1_custom.compact_hint()
    assert "1.20s" in m2_custom.compact_hint()


def test_build_tuned_config_updates_only_tuned_sections_and_preserves_eval_scope() -> None:
    base = load_config()
    tuned = build_tuned_config(
        base,
        dwell_start_s=0.35,
        dwell_end_s=0.35,
        m1_commit_timeout_s=0.90,
        m2_debounce_s=0.15,
        m2_commit_hold_s=0.30,
        m2_commit_timeout_s=1.10,
        one_euro_enabled=False,
        one_euro_min_cutoff=1.5,
        one_euro_beta=0.20,
    )

    assert tuned.m1_dwell.dwell_start_s == pytest.approx(0.35)
    assert tuned.m1_dwell.dwell_end_s == pytest.approx(0.35)
    assert tuned.m1_dwell.commit_timeout_s == pytest.approx(0.90)
    assert tuned.m1_dwell.dwell_radius == pytest.approx(base.m1_dwell.dwell_radius)
    assert tuned.m2_gesture.debounce_s == pytest.approx(0.15)
    assert tuned.m2_gesture.commit_hold_s == pytest.approx(0.30)
    assert tuned.m2_gesture.commit_timeout_s == pytest.approx(1.10)
    assert tuned.one_euro.enabled is False
    assert tuned.one_euro.min_cutoff == pytest.approx(1.5)
    assert tuned.one_euro.beta == pytest.approx(0.20)
    assert tuned.characters == base.characters
    assert tuned.roi == base.roi
    assert tuned.recognition == base.recognition
    assert tuned.experiment == base.experiment


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"dwell_start_s": 0.0},
        {"dwell_end_s": -0.2},
        {"m1_commit_timeout_s": 0.0},
        {"m2_debounce_s": -0.05},
        {"m2_commit_hold_s": 0.0},
        {"m2_commit_timeout_s": 0.0},
        {"one_euro_min_cutoff": 0.0},
        {"one_euro_beta": -0.1},
    ],
)
def test_build_tuned_config_rejects_invalid_thresholds(bad_kwargs: dict[str, object]) -> None:
    base = load_config()
    with pytest.raises(ConfigValidationError):
        build_tuned_config(base, **bad_kwargs)  # type: ignore[arg-type]
