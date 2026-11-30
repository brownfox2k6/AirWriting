"""Unit tests for trajectory-to-RGB rendering, safe geometric augmentation, and 36-char preview."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from airwriting.config import load_config
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint, validate_sample
from airwriting.recognition.renderer import (
    AugmentConfig,
    RenderConfig,
    augment_sample,
    build_default_36_samples,
    main,
    render_trajectory_image,
    save_preview_grid,
)


def _sample_from_strokes(
    label: str,
    raw_strokes: list[list[tuple[float, float]]],
) -> CharacterSample:
    strokes: list[Stroke] = []
    t = 0.0
    for raw in raw_strokes:
        pts: list[TrajectoryPoint] = []
        for x, y in raw:
            pts.append(TrajectoryPoint(x=x, y=y, t=round(t, 4)))
            t += 0.05
        strokes.append(Stroke(points=tuple(pts)))
        t += 0.1
    return CharacterSample(
        label=label,
        writer_id="tester",
        mechanism="M3_spacebar",
        roi_size=(128, 128),
        strokes=tuple(strokes),
    )


def test_render_trajectory_image_shape_dtype_and_temporal_color_encoding() -> None:
    sample = _sample_from_strokes("L", [[(0.2, 0.2), (0.2, 0.8), (0.8, 0.8)]])
    cfg = RenderConfig(image_size=128, padding_ratio=0.14, line_thickness=3)
    img = render_trajectory_image(sample, cfg)

    assert img.shape == (128, 128, 3)
    assert img.dtype == np.uint8
    assert np.any(img > 0)

    # Start of stroke (top-left of L) and end of stroke (bottom-right of L) must have distinct RGB
    top_left_patch = img[14:28, 14:28]
    bottom_right_patch = img[100:114, 100:114]
    top_left_fg = top_left_patch[top_left_patch.sum(axis=-1) > 0]
    bottom_right_fg = bottom_right_patch[bottom_right_patch.sum(axis=-1) > 0]
    assert len(top_left_fg) > 0
    assert len(bottom_right_fg) > 0
    assert not np.allclose(top_left_fg.mean(axis=0), bottom_right_fg.mean(axis=0), atol=15.0)


def test_render_trajectory_image_preserves_aspect_ratio_and_handles_zero_width_or_height() -> None:
    cfg = RenderConfig(image_size=128, padding_ratio=0.14, line_thickness=3)

    # Pure vertical line (bbox_width == 0): must not divide by zero or stretch horizontally
    vertical = _sample_from_strokes("1", [[(0.5, 0.1), (0.5, 0.9)]])
    img_v = render_trajectory_image(vertical, cfg)
    assert img_v.shape == (128, 128, 3)
    assert img_v.dtype == np.uint8
    ys_v, xs_v = np.nonzero(img_v.sum(axis=-1) > 0)
    assert len(xs_v) > 0
    # Horizontal extent stays narrow around center (~63.5), while vertical spans ~72% of height
    assert (xs_v.max() - xs_v.min()) < 20
    assert (ys_v.max() - ys_v.min()) > 80

    # Pure horizontal line (bbox_height == 0)
    horizontal = _sample_from_strokes("T", [[(0.1, 0.5), (0.9, 0.5)]])
    img_h = render_trajectory_image(horizontal, cfg)
    ys_h, xs_h = np.nonzero(img_h.sum(axis=-1) > 0)
    assert len(ys_h) > 0
    assert (ys_h.max() - ys_h.min()) < 20
    assert (xs_h.max() - xs_h.min()) > 80

    # Degenerate zero-size stroke (bbox_width == 0 and bbox_height == 0)
    spot = _sample_from_strokes("0", [[(0.5, 0.5), (0.5, 0.5)]])
    img_s = render_trajectory_image(spot, cfg)
    assert img_s.shape == (128, 128, 3)
    assert np.any(img_s > 0)


def test_augment_sample_is_reproducible_valid_and_never_flips_asymmetric_chars() -> None:
    cfg = AugmentConfig(
        max_rotation_deg=10.0,
        scale_range=(0.9, 1.1),
        max_shift_ratio=0.08,
        point_jitter_std=0.004,
    )
    sample_l = _sample_from_strokes("L", [[(0.25, 0.2), (0.25, 0.8), (0.75, 0.8)]])
    sample_7 = _sample_from_strokes("7", [[(0.25, 0.2), (0.75, 0.2), (0.40, 0.8)]])

    # Identical seeds produce identical augmented samples
    aug_a = augment_sample(sample_l, np.random.default_rng(1234), cfg)
    aug_b = augment_sample(sample_l, np.random.default_rng(1234), cfg)
    assert aug_a == aug_b
    validate_sample(aug_a)

    # Across 50 random seeds, neither 'L' nor '7' is ever horizontally or vertically flipped
    rng = np.random.default_rng(2026)
    for _ in range(50):
        al = augment_sample(sample_l, rng, cfg)
        validate_sample(al)
        p_top, p_corner, p_foot = al.strokes[0].points
        assert p_foot.x > p_corner.x  # Foot stays to the right of the vertical stem
        assert p_corner.y > p_top.y  # Vertical stem stays top-to-bottom

        a7 = augment_sample(sample_7, rng, cfg)
        validate_sample(a7)
        s_left, s_right, s_bottom = a7.strokes[0].points
        assert s_right.x > s_left.x  # Top bar stays left-to-right
        assert s_bottom.y > s_right.y  # Diagonal stays top-to-bottom
        assert s_bottom.x < s_right.x  # Diagonal slants down-left


def test_default_36_samples_match_config_and_save_preview_grid_png(tmp_path: Path) -> None:
    config = load_config()
    samples = build_default_36_samples()

    assert set(samples.keys()) == set(config.characters.all_labels)
    assert len(samples) == 36
    for label, sample in samples.items():
        validate_sample(sample, config=config)
        assert sample.num_strokes == config.characters.expected_strokes(label)

    output_png = tmp_path / "grid.png"
    saved_path = save_preview_grid(
        samples,
        output_png,
        render_cfg=RenderConfig(image_size=64),
        seed=7,
    )
    assert saved_path == output_png
    assert output_png.exists()

    loaded = cv2.imread(str(output_png))
    assert loaded is not None
    assert loaded.ndim == 3 and loaded.shape[2] == 3
    assert loaded.shape[0] > 0 and loaded.shape[1] > 0

    # CLI entrypoint produces a valid PNG for all 36 characters
    cli_png = tmp_path / "cli_grid.png"
    exit_code = main(["--output", str(cli_png), "--size", "48", "--seed", "99"])
    assert exit_code == 0
    assert cli_png.exists()
    assert cv2.imread(str(cli_png)) is not None


def test_config_validation_rejects_invalid_render_and_augment_params() -> None:
    with pytest.raises(ValueError):
        RenderConfig(image_size=8)
    with pytest.raises(ValueError):
        RenderConfig(padding_ratio=0.5)
    with pytest.raises(ValueError):
        AugmentConfig(scale_range=(-1.0, 1.0))
    with pytest.raises(ValueError):
        AugmentConfig(scale_range=(1.2, 0.8))
