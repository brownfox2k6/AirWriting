"""Unit tests for recognizer factory ($P / MobileNetV3) and touchless Top-3 dwell logic."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest

from airwriting.config import load_config
from airwriting.ui.dwell_buttons import (
    TOP3_DWELL_Y_MAX,
    TOP3_DWELL_Y_MIN,
    OutputTextBuffer,
    Top3DwellController,
)


def test_output_text_buffer_replace_last_updates_only_trailing_character() -> None:
    buf = OutputTextBuffer()
    assert buf.replace_last("A") is False
    assert buf.text == ""

    buf.append("L")
    buf.append("0")
    assert buf.replace_last("O") is True
    assert buf.text == "LO"
    assert buf.replace_last("") is False
    assert buf.text == "LO"


def test_top3_dwell_controller_suppresses_ink_and_triggers_one_shot_candidate() -> None:
    ctrl = Top3DwellController(dwell_duration_s=0.5, cooldown_s=0.25)

    # When inactive, bottom strip does not suppress ink
    assert ctrl.is_active is False
    assert ctrl.is_point_in_button_zone((0.50, 0.92)) is False
    inactive = ctrl.update((0.50, 0.92), timestamp_s=0.0)
    assert inactive.suppress_ink is False
    assert inactive.triggered_index is None

    # Activate Top-3 candidates
    idle = ctrl.set_candidates([("0", 58.0), ("O", 27.0), ("Q", 15.0)], low_confidence=True)
    assert idle.button_state is not None
    assert len(idle.button_state.regions) == 3
    assert idle.low_confidence is True
    assert ctrl.is_point_in_button_zone((0.50, 0.50)) is False
    assert ctrl.is_point_in_button_zone((0.50, 0.92)) is True

    # Center of Top-2 card (x in [0.36, 0.64], y in [0.87, 0.98])
    mid_y = (TOP3_DWELL_Y_MIN + TOP3_DWELL_Y_MAX) / 2.0
    top2_pt = (0.50, mid_y)

    s0 = ctrl.update(top2_pt, timestamp_s=1.00)
    assert s0.suppress_ink is True
    assert s0.triggered_index is None

    s_half = ctrl.update(top2_pt, timestamp_s=1.25)
    assert s_half.button_state is not None
    assert s_half.button_state.progress == pytest.approx(0.5)
    assert s_half.triggered_index is None

    # Hold up to 2.2s -> fires Top-2 ("O") exactly ONCE (latch prevents repeats)
    triggers: list[tuple[int, str | None]] = []
    for step in range(3, 13):
        st = ctrl.update(top2_pt, timestamp_s=1.00 + step * 0.1)
        if st.triggered_index is not None:
            triggers.append((st.triggered_index, st.triggered_label))

    assert triggers == [(1, "O")]
    assert ctrl.selected_index == 1

    # Clearing disables bottom-strip ink suppression
    cleared = ctrl.clear()
    assert cleared.button_state is None
    assert cleared.suppress_ink is False
    assert ctrl.is_point_in_button_zone(top2_pt) is False


def test_create_recognizer_builds_36_char_dollar_p_from_starter_templates() -> None:
    from airwriting.recognition import DollarPRecognizer, Recognizer, create_recognizer
    from airwriting.recognition.starter_templates import get_reference_template

    config = load_config(overrides={"recognition": {"active_model": "dollar_p"}})
    recognizer = create_recognizer(config)

    assert isinstance(recognizer, Recognizer)
    assert isinstance(recognizer, DollarPRecognizer)
    assert recognizer.template_count == 36

    sample_a = get_reference_template("A", config)
    top3 = recognizer.predict_top_k(sample_a, k=3)
    assert len(top3) == 3
    assert top3[0].label == "A"
    assert top3[0].confidence > 0.0


def test_create_recognizer_loads_mobilenet_v3_checkpoint_and_errors_when_missing(
    tmp_path: Path,
) -> None:
    import torch

    from airwriting.recognition import (
        MobileNetV3Recognizer,
        Recognizer,
        RenderConfig,
        build_mobilenet_v3_small,
        create_recognizer,
    )
    from airwriting.recognition.starter_templates import get_reference_template

    cfg = load_config(overrides={"recognition": {"active_model": "mobilenet_v3"}})
    missing = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError):
        create_recognizer(cfg, checkpoint_path=missing)

    labels = cfg.characters.all_labels
    model = build_mobilenet_v3_small(labels, pretrained_backbone=False)
    ckpt_path = tmp_path / "mobilenet_v3_small.pt"
    torch.save(
        {
            "class_labels": list(labels),
            "render_config": asdict(RenderConfig(image_size=64)),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    recognizer = create_recognizer(cfg, checkpoint_path=ckpt_path)
    assert isinstance(recognizer, Recognizer)
    assert isinstance(recognizer, MobileNetV3Recognizer)
    preds = recognizer.predict_top_k(get_reference_template("2", cfg), k=3)
    assert len(preds) == 3
    assert all(p.label in labels for p in preds)
