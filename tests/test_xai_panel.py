"""Tests for lightweight XAI trajectory normalization and XAIExplainPanel."""

from __future__ import annotations

import math

import pytest
from PyQt6.QtCore import QCoreApplication
from PyQt6.QtGui import QImage

from airwriting.config import load_config
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
from airwriting.ui.visual_feedback import STROKE_COLOR_PALETTE
from airwriting.ui.xai_panel import XAIExplainPanel, normalize_strokes_aspect_preserving


def _make_sample(label: str, stroke_coords: list[list[tuple[float, float]]]) -> CharacterSample:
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
        writer_id="tester",
        mechanism="M3_spacebar",
        roi_size=(640, 480),
        strokes=tuple(strokes),
    )


def test_normalize_strokes_aspect_preserving_and_degenerate_cases() -> None:
    # Narrow rectangle ("1"-like bar): width=0.1, height=0.8 -> preserves 1:8 aspect ratio
    narrow = (
        Stroke(
            points=(
                TrajectoryPoint(0.10, 0.05, 0.0),
                TrajectoryPoint(0.20, 0.05, 0.1),
                TrajectoryPoint(0.20, 0.85, 0.2),
                TrajectoryPoint(0.10, 0.85, 0.3),
            )
        ),
    )
    norm = normalize_strokes_aspect_preserving(narrow, padding=0.14)
    xs = [pt[0] for stroke in norm for pt in stroke]
    ys = [pt[1] for stroke in norm for pt in stroke]
    assert (min(xs) + max(xs)) / 2.0 == pytest.approx(0.5, abs=1e-6)
    assert (min(ys) + max(ys)) / 2.0 == pytest.approx(0.5, abs=1e-6)
    assert max(ys) - min(ys) == pytest.approx(0.72, abs=1e-6)
    assert max(xs) - min(xs) == pytest.approx(0.72 * (0.1 / 0.8), abs=1e-6)

    # Zero-width vertical stroke and zero-length single point must not divide by zero
    zero_width = (Stroke(points=(TrajectoryPoint(0.2, 0.1, 0.0), TrajectoryPoint(0.2, 0.9, 0.1))),)
    norm_v = normalize_strokes_aspect_preserving(zero_width, padding=0.10)
    assert all(pt[0] == pytest.approx(0.5) for pt in norm_v[0])
    assert norm_v[0][0][1] == pytest.approx(0.10)
    assert norm_v[0][1][1] == pytest.approx(0.90)

    # Zero-height horizontal stroke also centers cleanly without division by zero
    zero_height = (
        Stroke(points=(TrajectoryPoint(0.1, 0.25, 0.0), TrajectoryPoint(0.9, 0.25, 0.1))),
    )
    norm_h = normalize_strokes_aspect_preserving(zero_height, padding=0.10)
    assert all(pt[1] == pytest.approx(0.5) for pt in norm_h[0])
    assert norm_h[0][0][0] == pytest.approx(0.10)
    assert norm_h[0][1][0] == pytest.approx(0.90)

    zero_length = (Stroke(points=(TrajectoryPoint(0.3, 0.7, 0.0), TrajectoryPoint(0.3, 0.7, 0.1))),)
    norm_dot = normalize_strokes_aspect_preserving(zero_length)
    assert norm_dot == (((0.5, 0.5), (0.5, 0.5)),)

    assert normalize_strokes_aspect_preserving(()) == ()

    with pytest.raises(ValueError):
        normalize_strokes_aspect_preserving(narrow, padding=0.5)
    with pytest.raises(ValueError):
        normalize_strokes_aspect_preserving(
            (Stroke(points=(TrajectoryPoint(float("nan"), 0.5, 0.0),)),)
        )
    assert math.isfinite(norm_v[0][0][0])


def test_xai_panel_covers_all_36_characters_and_switches_reference(
    qt_app: QCoreApplication,
) -> None:
    config = load_config()
    assert len(config.characters.all_labels) == 36

    panel = XAIExplainPanel(config=config)
    sample_zero = _make_sample(
        "0",
        [[(0.7, 0.25), (0.3, 0.25), (0.3, 0.75), (0.7, 0.75), (0.7, 0.25)]],
    )

    try:
        assert panel.user_sample is None
        assert panel.reference_label is None

        for label in config.characters.all_labels:
            panel.set_comparison(sample_zero, label, confidence=82.5)
            assert panel.reference_label == label
            assert panel.reference_template is not None
            assert panel.reference_template.label == label
            assert panel.user_sample == sample_zero
            assert len(panel.reference_normalized_strokes) >= 1

        # Switching Top-1 "0" -> Top-2 "O" keeps user_sample untouched and swaps template
        panel.set_comparison(sample_zero, "0", confidence=58.0)
        ref_zero = panel.reference_template
        panel.set_reference_label("O", confidence=39.0)
        assert panel.user_sample == sample_zero
        assert panel.reference_label == "O"
        assert panel.reference_template is not None
        assert panel.reference_template.label == "O"
        assert panel.reference_template != ref_zero
        assert "O" in panel.summary_text

        # Narrow templates ("1", "I", "L") preserve narrow aspect ratio after normalization
        panel.set_comparison(sample_zero, "1", confidence=90.0)
        ref_xs = [pt[0] for stroke in panel.reference_normalized_strokes for pt in stroke]
        ref_ys = [pt[1] for stroke in panel.reference_normalized_strokes for pt in stroke]
        assert (max(ref_xs) - min(ref_xs)) < (max(ref_ys) - min(ref_ys))

        with pytest.raises(KeyError):
            panel.set_reference_label("#")

        panel.clear()
        assert panel.user_sample is None
        assert panel.reference_label is None
        assert panel.reference_template is None
    finally:
        panel.close()
        qt_app.processEvents()


def _has_near_color(
    image: QImage, rgb: tuple[int, int, int], *, tolerance: int = 24, step: int = 2
) -> bool:
    tr, tg, tb = rgb
    for y in range(0, image.height(), step):
        for x in range(0, image.width(), step):
            c = image.pixelColor(x, y)
            if (
                abs(c.red() - tr) <= tolerance
                and abs(c.green() - tg) <= tolerance
                and abs(c.blue() - tb) <= tolerance
            ):
                return True
    return False


def test_xai_panel_offscreen_render_single_and_multi_stroke_and_reference_swap(
    qt_app: QCoreApplication,
) -> None:
    config = load_config()
    panel = XAIExplainPanel(config=config)
    panel.resize(260, 280)

    sample_a_3_strokes = _make_sample(
        "A",
        [
            [(0.24, 0.80), (0.50, 0.20)],
            [(0.50, 0.20), (0.76, 0.80)],
            [(0.34, 0.56), (0.66, 0.56)],
        ],
    )
    sample_zero_1_stroke = _make_sample(
        "0",
        [[(0.70, 0.25), (0.30, 0.25), (0.30, 0.75), (0.70, 0.75), (0.70, 0.25)]],
    )
    sample_degenerate = _make_sample(
        "1",
        [[(0.50, 0.50), (0.50, 0.50)]],
    )

    try:
        # Empty placeholder renders cleanly
        empty_img = panel.render_canvas_image(size=180)
        assert not empty_img.isNull()

        # 3-stroke "A" renders palette colors, start-dot marker, and translucent reference
        panel.set_comparison(sample_a_3_strokes, "A", confidence=91.0)
        # Exercise QWidget.paintEvent directly under offscreen Qt
        _ = panel.canvas.grab()
        qt_app.processEvents()
        img_a = panel.render_canvas_image(size=180)
        for stroke_idx in range(3):
            assert _has_near_color(img_a, STROKE_COLOR_PALETTE[stroke_idx]), (
                f"Expected palette color for stroke {stroke_idx + 1}"
            )
        assert _has_near_color(img_a, (255, 255, 255), tolerance=30)

        # Standalone template render verifies translucent background reference pixels
        panel.clear()
        panel.set_reference_label("0")
        img_only_ref = panel.render_canvas_image(size=180)
        assert img_only_ref != empty_img

        # Single horizontal stroke renders directional arrowhead past line body near tip
        horiz_only = _make_sample("I", [[(0.20, 0.50), (0.80, 0.50)]])
        panel.set_comparison(horiz_only, "I", confidence=80.0)
        img_arrow = panel.render_canvas_image(size=180)
        # Wings of 8.5px arrowhead (half-height ~4.25px) reach y=86..88 / 92..94 around x=142..153
        assert any(
            _has_near_color(
                img_arrow.copy(142, y_probe, 12, 3),
                STROKE_COLOR_PALETTE[0],
                tolerance=40,
                step=1,
            )
            for y_probe in (86, 92)
        )

        # 1-stroke "0" -> swap reference to "O": pixel buffer updates while user_sample stays
        panel.set_comparison(sample_zero_1_stroke, "0", confidence=58.0)
        img_ref_0 = panel.render_canvas_image(size=180)
        panel.set_reference_label("O", confidence=39.0)
        img_ref_o = panel.render_canvas_image(size=180)
        assert panel.user_sample == sample_zero_1_stroke
        assert panel.reference_label == "O"
        assert img_ref_0 != img_ref_o

        # Degenerate zero-length stroke renders without crashing
        panel.set_comparison(sample_degenerate, "1", confidence=75.0)
        img_dot = panel.render_canvas_image(size=180)
        assert _has_near_color(img_dot, STROKE_COLOR_PALETTE[0])

        # Trajectory panel starts expanded by default and tracks manual collapse/pin
        assert panel.is_expanded is True
        assert panel.is_user_pinned is False
        panel.toggle_button.click()
        assert panel.is_expanded is False
        assert panel.is_user_pinned is False
        panel.toggle_button.click()
        assert panel.is_expanded is True
        assert panel.is_user_pinned is True

        # Interactive XAI coaching guidance explains missing strokes, open loops, & personal hints
        incomplete_a = _make_sample("A", [[(0.24, 0.80), (0.50, 0.20)]])
        panel.set_comparison(
            incomplete_a,
            "A",
            confidence=42.0,
            adaptive_note="Gợi ý cá nhân: bạn hay sửa 'A' → '4' (2 lần).",
        )
        assert "Thiếu 2 nét" in panel.guidance_text
        assert "Gợi ý cá nhân" in panel.guidance_text

        open_zero = _make_sample(
            "0",
            [[(0.50, 0.20), (0.28, 0.50), (0.50, 0.80), (0.72, 0.50)]],
        )
        panel.set_comparison(open_zero, "0", confidence=52.0)
        assert "chưa khép kín" in panel.guidance_text

        panel.set_comparison(sample_a_3_strokes, "A", confidence=94.0)
        assert "Đủ 3 nét" in panel.guidance_text

        panel.clear()
        assert panel.guidance_text == ""
    finally:
        panel.close()
        qt_app.processEvents()
