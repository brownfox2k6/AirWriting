"""Trajectory-to-RGB renderer with temporal/stroke-order color encoding and safe augmentation.

Converts online ``CharacterSample`` trajectories into square RGB images for CNN training
(``MobileNetV3-Small``) while preserving aspect ratio, encoding stroke order & temporal
progression via color gradients, and applying orientation-preserving geometric augmentation.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from airwriting.config import load_config
from airwriting.core.trajectory import (
    CharacterSample,
    Stroke,
    TrajectoryPoint,
    load_sample,
    validate_sample,
)

# 3-stop high-contrast RGB gradient for single-stroke temporal progression (start -> mid -> end)
_SINGLE_STROKE_GRADIENT: Final[
    tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
] = (
    (40, 230, 150),  # start: emerald
    (56, 189, 248),  # middle: sky cyan
    (255, 140, 50),  # end: warm orange
)

# Per-stroke RGB gradient bands (start_rgb -> end_rgb) for multi-stroke characters (strokes 1..4+)
_MULTI_STROKE_GRADIENTS: Final[tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]] = (
    ((20, 215, 130), (115, 255, 200)),  # stroke 1: emerald -> mint
    ((45, 150, 255), (140, 220, 255)),  # stroke 2: azure -> light cyan
    ((255, 125, 35), (255, 215, 95)),  # stroke 3: orange -> gold
    ((220, 80, 245), (255, 170, 235)),  # stroke 4+: violet -> pink
)

_EPSILON: Final[float] = 1e-9


@dataclass(frozen=True)
class RenderConfig:
    """Configuration for rendering a ``CharacterSample`` into a square RGB tensor."""

    image_size: int = 128
    padding_ratio: float = 0.14
    line_thickness: int = 3
    background_rgb: tuple[int, int, int] = (0, 0, 0)

    def __post_init__(self) -> None:
        if self.image_size < 16:
            raise ValueError(f"image_size must be >= 16, got {self.image_size}")
        if not (0.0 <= self.padding_ratio < 0.5):
            raise ValueError(f"padding_ratio must be in [0.0, 0.5), got {self.padding_ratio}")
        if self.line_thickness < 1:
            raise ValueError(f"line_thickness must be >= 1, got {self.line_thickness}")
        if len(self.background_rgb) != 3 or any(
            not (0 <= int(c) <= 255) for c in self.background_rgb
        ):
            raise ValueError(
                f"background_rgb must contain 3 ints in [0, 255]: {self.background_rgb}"
            )


@dataclass(frozen=True)
class AugmentConfig:
    """Configuration for orientation-preserving geometric augmentation (never flips)."""

    max_rotation_deg: float = 10.0
    scale_range: tuple[float, float] = (0.9, 1.1)
    max_shift_ratio: float = 0.08
    point_jitter_std: float = 0.004

    def __post_init__(self) -> None:
        if self.max_rotation_deg < 0.0:
            raise ValueError(f"max_rotation_deg must be >= 0, got {self.max_rotation_deg}")
        low, high = self.scale_range
        if low <= 0.0 or low > high:
            raise ValueError(f"Invalid positive scale_range: {self.scale_range}")
        if self.max_shift_ratio < 0.0:
            raise ValueError(f"max_shift_ratio must be >= 0, got {self.max_shift_ratio}")
        if self.point_jitter_std < 0.0:
            raise ValueError(f"point_jitter_std must be >= 0, got {self.point_jitter_std}")


def _lerp_rgb(
    start_rgb: tuple[int, int, int],
    end_rgb: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    u = min(1.0, max(0.0, t))
    return (
        round(start_rgb[0] + (end_rgb[0] - start_rgb[0]) * u),
        round(start_rgb[1] + (end_rgb[1] - start_rgb[1]) * u),
        round(start_rgb[2] + (end_rgb[2] - start_rgb[2]) * u),
    )


def _segment_color_rgb(
    stroke_index: int, num_strokes: int, progress: float
) -> tuple[int, int, int]:
    """Compute RGB color encoding stroke order and normalized temporal progress ``[0, 1]``."""
    u = min(1.0, max(0.0, progress))
    if num_strokes <= 1:
        c0, c1, c2 = _SINGLE_STROKE_GRADIENT
        if u <= 0.5:
            return _lerp_rgb(c0, c1, u * 2.0)
        return _lerp_rgb(c1, c2, (u - 0.5) * 2.0)
    start_rgb, end_rgb = _MULTI_STROKE_GRADIENTS[stroke_index % len(_MULTI_STROKE_GRADIENTS)]
    return _lerp_rgb(start_rgb, end_rgb, u)


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def augment_sample(
    sample: CharacterSample,
    rng: np.random.Generator,
    cfg: AugmentConfig = AugmentConfig(),
) -> CharacterSample:
    """Apply safe, orientation-preserving geometric augmentation to a ``CharacterSample``.

    Performs small rotation, positive isotropic scaling, translation, and Gaussian point
    jitter without ever flipping horizontally or vertically. All output coordinates remain
    valid within ROI ``[0.0, 1.0]`` bounds.
    """
    all_x = [pt.x for stroke in sample.strokes for pt in stroke.points]
    all_y = [pt.y for stroke in sample.strokes for pt in stroke.points]
    cx = (min(all_x) + max(all_x)) * 0.5
    cy = (min(all_y) + max(all_y)) * 0.5

    angle_deg = float(rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg))
    angle_rad = math.radians(angle_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    scale = float(rng.uniform(cfg.scale_range[0], cfg.scale_range[1]))
    shift_x = float(rng.uniform(-cfg.max_shift_ratio, cfg.max_shift_ratio))
    shift_y = float(rng.uniform(-cfg.max_shift_ratio, cfg.max_shift_ratio))

    transformed_strokes: list[list[tuple[float, float, float]]] = []
    for stroke in sample.strokes:
        n_pts = len(stroke.points)
        jitter = (
            rng.normal(0.0, cfg.point_jitter_std, size=(n_pts, 2))
            if cfg.point_jitter_std > 0.0
            else np.zeros((n_pts, 2), dtype=np.float64)
        )
        pts: list[tuple[float, float, float]] = []
        for idx, pt in enumerate(stroke.points):
            dx = (pt.x - cx) * scale
            dy = (pt.y - cy) * scale
            rx = dx * cos_a - dy * sin_a
            ry = dx * sin_a + dy * cos_a
            nx = cx + rx + shift_x + float(jitter[idx, 0])
            ny = cy + ry + shift_y + float(jitter[idx, 1])
            pts.append((nx, ny, pt.t))
        transformed_strokes.append(pts)

    # Gently shift back inside [0, 1] when possible to preserve proportions before clamping
    tx_vals = [x for pts in transformed_strokes for x, _, _ in pts]
    ty_vals = [y for pts in transformed_strokes for _, y, _ in pts]
    min_tx, max_tx = min(tx_vals), max(tx_vals)
    min_ty, max_ty = min(ty_vals), max(ty_vals)

    fix_x = 0.0
    if max_tx - min_tx <= 1.0:
        if min_tx < 0.0:
            fix_x = -min_tx
        elif max_tx > 1.0:
            fix_x = 1.0 - max_tx

    fix_y = 0.0
    if max_ty - min_ty <= 1.0:
        if min_ty < 0.0:
            fix_y = -min_ty
        elif max_ty > 1.0:
            fix_y = 1.0 - max_ty

    new_strokes = tuple(
        Stroke(
            points=tuple(
                TrajectoryPoint(x=_clamp01(x + fix_x), y=_clamp01(y + fix_y), t=t)
                for x, y, t in pts
            )
        )
        for pts in transformed_strokes
    )
    return CharacterSample(
        label=sample.label,
        writer_id=sample.writer_id,
        mechanism=sample.mechanism,
        roi_size=sample.roi_size,
        strokes=new_strokes,
        timestamp_iso=sample.timestamp_iso,
        notes=sample.notes,
    )


def render_trajectory_image(
    sample: CharacterSample,
    cfg: RenderConfig = RenderConfig(),
) -> NDArray[np.uint8]:
    """Render a ``CharacterSample`` into an aspect-preserving ``(H, W, 3)`` RGB ``uint8`` image."""
    size = cfg.image_size
    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:, :] = cfg.background_rgb

    all_x = [pt.x for stroke in sample.strokes for pt in stroke.points]
    all_y = [pt.y for stroke in sample.strokes for pt in stroke.points]
    if not all_x:
        return canvas

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    bbox_w = max_x - min_x
    bbox_h = max_y - min_y
    max_dim = max(bbox_w, bbox_h)

    center_x = (min_x + max_x) * 0.5
    center_y = (min_y + max_y) * 0.5
    canvas_center = (size - 1) * 0.5
    usable = max(1.0, (size - 1) * (1.0 - 2.0 * cfg.padding_ratio))

    if max_dim <= _EPSILON:
        start_color = _segment_color_rgb(0, len(sample.strokes), 0.0)
        cx_i = round(canvas_center)
        cv2.circle(
            canvas,
            (cx_i, cx_i),
            max(2, cfg.line_thickness),
            start_color,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        return canvas

    scale = usable / max_dim
    num_strokes = len(sample.strokes)
    start_marker_radius = max(2, cfg.line_thickness // 2 + 1)

    for stroke_idx, stroke in enumerate(sample.strokes):
        pts = stroke.points
        if len(pts) < 2:
            continue

        mapped = [
            (
                (pt.x - center_x) * scale + canvas_center,
                (pt.y - center_y) * scale + canvas_center,
            )
            for pt in pts
        ]

        # Compute cumulative arc lengths so color progression matches stroke distance smoothly
        seg_lengths = [
            math.hypot(mapped[i + 1][0] - mapped[i][0], mapped[i + 1][1] - mapped[i][1])
            for i in range(len(mapped) - 1)
        ]
        total_len = sum(seg_lengths)
        cum_len = 0.0

        for seg_idx, seg_len in enumerate(seg_lengths):
            x0, y0 = mapped[seg_idx]
            x1, y1 = mapped[seg_idx + 1]
            u0 = (cum_len / total_len) if total_len > _EPSILON else (seg_idx / len(seg_lengths))
            u1 = (
                ((cum_len + seg_len) / total_len)
                if total_len > _EPSILON
                else ((seg_idx + 1) / len(seg_lengths))
            )
            cum_len += seg_len

            steps = max(1, min(16, int(math.ceil(seg_len / 4.0))))
            for step in range(steps):
                a = step / steps
                b = (step + 1) / steps
                px0 = round(x0 + (x1 - x0) * a)
                py0 = round(y0 + (y1 - y0) * a)
                px1 = round(x0 + (x1 - x0) * b)
                py1 = round(y0 + (y1 - y0) * b)
                u_mid = u0 + (u1 - u0) * ((a + b) * 0.5)
                color = _segment_color_rgb(stroke_idx, num_strokes, u_mid)
                cv2.line(
                    canvas,
                    (px0, py0),
                    (px1, py1),
                    color,
                    thickness=cfg.line_thickness,
                    lineType=cv2.LINE_AA,
                )

        # Subtle highlighted dot at each stroke's starting point
        sx, sy = round(mapped[0][0]), round(mapped[0][1])
        base_start = _segment_color_rgb(stroke_idx, num_strokes, 0.0)
        highlight = _lerp_rgb(base_start, (255, 255, 255), 0.45)
        cv2.circle(
            canvas,
            (sx, sy),
            start_marker_radius,
            highlight,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

    return canvas


def _arc_points(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    start_deg: float,
    end_deg: float,
    steps: int = 14,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        rad = math.radians(start_deg + (end_deg - start_deg) * (i / steps))
        pts.append((cx + rx * math.cos(rad), cy + ry * math.sin(rad)))
    return pts


def _make_prototype_sample(
    label: str,
    raw_strokes: Sequence[Sequence[tuple[float, float]]],
) -> CharacterSample:
    strokes: list[Stroke] = []
    t = 0.0
    for raw_stroke in raw_strokes:
        pts: list[TrajectoryPoint] = []
        for x, y in raw_stroke:
            pts.append(TrajectoryPoint(x=_clamp01(x), y=_clamp01(y), t=round(t, 4)))
            t += 0.04
        strokes.append(Stroke(points=tuple(pts)))
        t += 0.12
    sample = CharacterSample(
        label=label,
        writer_id="prototype",
        mechanism="synthetic_renderer",
        roi_size=(128, 128),
        strokes=tuple(strokes),
    )
    validate_sample(sample)
    return sample


def build_default_36_samples() -> dict[str, CharacterSample]:
    """Build canonical, validated trajectory prototypes for all 36 characters (0-9, A-Z).

    Stroke counts match ``config/default_config.json`` so the preview CLI works out of the box.
    """
    specs: dict[str, list[list[tuple[float, float]]]] = {
        "0": [_arc_points(0.5, 0.5, 0.22, 0.34, -90, 270, 20)],
        "1": [[(0.50, 0.16), (0.50, 0.84)]],
        "2": [_arc_points(0.50, 0.32, 0.22, 0.16, 200, 385, 10) + [(0.28, 0.84), (0.74, 0.84)]],
        "3": [
            _arc_points(0.48, 0.33, 0.22, 0.16, 210, 450, 10)
            + _arc_points(0.48, 0.67, 0.23, 0.17, 270, 510, 10)
        ],
        "4": [
            [(0.60, 0.16), (0.24, 0.62), (0.78, 0.62)],
            [(0.62, 0.16), (0.62, 0.84)],
        ],
        "5": [
            [(0.32, 0.16), (0.28, 0.48)] + _arc_points(0.48, 0.66, 0.24, 0.18, 225, 510, 12),
            [(0.32, 0.16), (0.74, 0.16)],
        ],
        "6": [
            _arc_points(0.52, 0.44, 0.24, 0.28, -40, -200, 10)
            + _arc_points(0.50, 0.66, 0.22, 0.18, 180, 540, 14)
        ],
        "7": [[(0.24, 0.18), (0.76, 0.18), (0.40, 0.84)]],
        "8": [
            _arc_points(0.50, 0.33, 0.19, 0.16, -90, 90, 10)
            + _arc_points(0.50, 0.67, 0.22, 0.17, -90, 270, 14)
            + _arc_points(0.50, 0.33, 0.19, 0.16, 90, 270, 10)
        ],
        "9": [_arc_points(0.50, 0.34, 0.21, 0.18, 0, -360, 16) + [(0.71, 0.34), (0.52, 0.84)]],
        "A": [
            [(0.50, 0.16), (0.22, 0.84)],
            [(0.50, 0.16), (0.78, 0.84)],
            [(0.32, 0.58), (0.68, 0.58)],
        ],
        "B": [
            [(0.28, 0.16), (0.28, 0.84)],
            [(0.28, 0.16)]
            + _arc_points(0.48, 0.33, 0.22, 0.17, -90, 90, 8)
            + [(0.28, 0.50)]
            + _arc_points(0.50, 0.67, 0.24, 0.17, -90, 90, 8)
            + [(0.28, 0.84)],
        ],
        "C": [_arc_points(0.54, 0.50, 0.26, 0.34, -45, -315, 16)],
        "D": [
            [(0.28, 0.16), (0.28, 0.84)],
            [(0.28, 0.16)] + _arc_points(0.42, 0.50, 0.32, 0.34, -90, 90, 14) + [(0.28, 0.84)],
        ],
        "E": [
            [(0.28, 0.16), (0.28, 0.84)],
            [(0.28, 0.16), (0.74, 0.16)],
            [(0.28, 0.50), (0.66, 0.50)],
            [(0.28, 0.84), (0.74, 0.84)],
        ],
        "F": [
            [(0.28, 0.16), (0.28, 0.84)],
            [(0.28, 0.16), (0.74, 0.16)],
            [(0.28, 0.50), (0.66, 0.50)],
        ],
        "G": [
            _arc_points(0.52, 0.50, 0.26, 0.34, -40, -355, 18) + [(0.78, 0.52), (0.54, 0.52)],
        ],
        "H": [
            [(0.26, 0.16), (0.26, 0.84)],
            [(0.74, 0.16), (0.74, 0.84)],
            [(0.26, 0.50), (0.74, 0.50)],
        ],
        "I": [
            [(0.34, 0.16), (0.66, 0.16)],
            [(0.50, 0.16), (0.50, 0.84)],
            [(0.34, 0.84), (0.66, 0.84)],
        ],
        "J": [[(0.64, 0.16), (0.64, 0.64)] + _arc_points(0.46, 0.64, 0.18, 0.20, 0, 165, 10)],
        "K": [
            [(0.28, 0.16), (0.28, 0.84)],
            [(0.72, 0.16), (0.28, 0.52)],
            [(0.40, 0.44), (0.74, 0.84)],
        ],
        "L": [[(0.28, 0.16), (0.28, 0.84), (0.74, 0.84)]],
        "M": [[(0.20, 0.84), (0.20, 0.16), (0.50, 0.56), (0.80, 0.16), (0.80, 0.84)]],
        "N": [[(0.24, 0.84), (0.24, 0.16), (0.76, 0.84), (0.76, 0.16)]],
        "O": [_arc_points(0.50, 0.50, 0.28, 0.34, -90, 270, 20)],
        "P": [
            [(0.28, 0.16), (0.28, 0.84)],
            [(0.28, 0.16)] + _arc_points(0.48, 0.34, 0.24, 0.18, -90, 90, 10) + [(0.28, 0.52)],
        ],
        "Q": [
            _arc_points(0.48, 0.48, 0.26, 0.32, -90, 270, 20),
            [(0.56, 0.62), (0.80, 0.86)],
        ],
        "R": [
            [(0.28, 0.16), (0.28, 0.84)],
            [(0.28, 0.16)] + _arc_points(0.48, 0.34, 0.24, 0.18, -90, 90, 10) + [(0.28, 0.52)],
            [(0.46, 0.52), (0.76, 0.84)],
        ],
        "S": [
            _arc_points(0.50, 0.33, 0.22, 0.16, -25, -265, 10)
            + _arc_points(0.50, 0.67, 0.22, 0.17, -90, 155, 10)
        ],
        "T": [
            [(0.22, 0.16), (0.78, 0.16)],
            [(0.50, 0.16), (0.50, 0.84)],
        ],
        "U": [
            [(0.24, 0.16), (0.24, 0.60)]
            + _arc_points(0.50, 0.60, 0.26, 0.24, 180, 0, 12)
            + [(0.76, 0.16)]
        ],
        "V": [[(0.22, 0.16), (0.50, 0.84), (0.78, 0.16)]],
        "W": [[(0.16, 0.16), (0.32, 0.84), (0.50, 0.44), (0.68, 0.84), (0.84, 0.16)]],
        "X": [
            [(0.22, 0.16), (0.78, 0.84)],
            [(0.78, 0.16), (0.22, 0.84)],
        ],
        "Y": [
            [(0.22, 0.16), (0.50, 0.50), (0.50, 0.84)],
            [(0.78, 0.16), (0.50, 0.50)],
        ],
        "Z": [[(0.22, 0.18), (0.78, 0.18), (0.22, 0.82), (0.78, 0.82)]],
    }
    return {label: _make_prototype_sample(label, strokes) for label, strokes in specs.items()}


def save_preview_grid(
    samples_by_label: Mapping[str, CharacterSample],
    output_path: Path | str,
    *,
    render_cfg: RenderConfig = RenderConfig(),
    augment_cfg: AugmentConfig | None = AugmentConfig(),
    seed: int = 42,
    columns: int = 6,
    include_augmented: bool = True,
) -> Path:
    """Render a labeled preview grid (original + optional augmented) and save as PNG."""
    if not samples_by_label:
        raise ValueError("samples_by_label must not be empty")
    if columns < 1:
        raise ValueError(f"columns must be >= 1, got {columns}")

    canonical_order = list(load_config().characters.all_labels)
    ordered_labels = [lbl for lbl in canonical_order if lbl in samples_by_label]
    ordered_labels.extend(sorted(lbl for lbl in samples_by_label if lbl not in ordered_labels))

    tile = render_cfg.image_size
    show_aug = include_augmented and augment_cfg is not None
    gap = 4
    header_h = 22
    cell_w = tile * 2 + gap if show_aug else tile
    cell_h = tile + header_h
    pad = 8

    rows = math.ceil(len(ordered_labels) / columns)
    grid_w = columns * cell_w + (columns + 1) * pad
    grid_h = rows * cell_h + (rows + 1) * pad

    grid = np.full((grid_h, grid_w, 3), (24, 28, 36), dtype=np.uint8)
    rng = np.random.default_rng(seed)

    for idx, label in enumerate(ordered_labels):
        row = idx // columns
        col = idx % columns
        x0 = pad + col * (cell_w + pad)
        y0 = pad + row * (cell_h + pad)

        sample = samples_by_label[label]
        orig_img = render_trajectory_image(sample, render_cfg)
        grid[y0 + header_h : y0 + header_h + tile, x0 : x0 + tile] = orig_img

        if show_aug and augment_cfg is not None:
            aug_sample = augment_sample(sample, rng, augment_cfg)
            aug_img = render_trajectory_image(aug_sample, render_cfg)
            ax0 = x0 + tile + gap
            grid[y0 + header_h : y0 + header_h + tile, ax0 : ax0 + tile] = aug_img

        header_text = f"{label} (orig | aug)" if show_aug else label
        cv2.putText(
            grid,
            header_text,
            (x0 + 4, y0 + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (225, 232, 240),
            1,
            cv2.LINE_AA,
        )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(destination), bgr):
        raise OSError(f"Failed to write preview grid image to {destination}")
    return destination


def _load_samples_from_dir(data_dir: Path) -> dict[str, CharacterSample]:
    samples: dict[str, CharacterSample] = {}
    for json_path in sorted(data_dir.rglob("*.json")):
        try:
            sample = load_sample(json_path)
        except Exception:
            continue
        if sample.label not in samples:
            samples[sample.label] = sample
    return samples


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: ``python -m airwriting.recognition.renderer``."""
    parser = argparse.ArgumentParser(
        description="Render 36-character trajectory preview grid (original + augmented).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("preview_36_chars.png"),
        help="Destination PNG path for the preview grid.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=128,
        help="Square tile resolution per rendered trajectory (default: 128).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible augmentation.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional directory of saved CharacterSample JSON files (falls back to built-in 36).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    samples = build_default_36_samples()
    if args.data_dir is not None and args.data_dir.exists():
        loaded = _load_samples_from_dir(args.data_dir)
        samples.update(loaded)

    saved = save_preview_grid(
        samples,
        args.output,
        render_cfg=RenderConfig(image_size=args.size),
        seed=args.seed,
    )
    print(f"Saved 36-character preview grid to {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
