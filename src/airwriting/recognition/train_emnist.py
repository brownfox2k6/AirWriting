"""Pretrained MobileNetV3-Small fine-tuning on EMNIST (0-9, A-Z) + AirWriting trajectories."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import EMNIST

from airwriting.config import AppConfig, load_config
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
from airwriting.recognition.mobilenet import build_mobilenet_v3_small
from airwriting.recognition.renderer import (
    _MULTI_STROKE_GRADIENTS,
    _SINGLE_STROKE_GRADIENT,
    AugmentConfig,
    RenderConfig,
    _lerp_rgb,
    augment_sample,
    render_trajectory_image,
)
from airwriting.recognition.starter_templates import load_recognition_templates

DEFAULT_EMNIST_CACHE_DIR: Final[Path] = Path.home() / ".cache" / "airwriting" / "emnist"
DEFAULT_OUTPUT_CHECKPOINT: Final[Path] = Path("models") / "mobilenet_v3_small.pt"
_IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
_IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)
_THICKNESS_CHOICES: Final[tuple[int, ...]] = (2, 3, 3, 4, 5)

# Safe EMNIST byclass lowercase (36..61) -> uppercase (10..35) mappings.
# Excludes digit-colliding lowercase classes: g(42)->9, i(44)->1, l(47)->1/I, o(50)->0, q(52)->9.
_DISTINCT_LOWERCASE_TO_UPPER: Final[dict[int, int]] = {
    36: 10,  # a -> A
    37: 11,  # b -> B
    39: 13,  # d -> D
    40: 14,  # e -> E
    41: 15,  # f -> F
    43: 17,  # h -> H
    48: 22,  # m -> M
    49: 23,  # n -> N
    53: 27,  # r -> R
    55: 29,  # t -> T
}
_SIMILAR_LOWERCASE_TO_UPPER: Final[dict[int, int]] = {
    38: 12,  # c -> C
    45: 19,  # j -> J
    46: 20,  # k -> K
    51: 25,  # p -> P
    54: 28,  # s -> S
    56: 30,  # u -> U
    57: 31,  # v -> V
    58: 32,  # w -> W
    59: 33,  # x -> X
    60: 34,  # y -> Y
    61: 35,  # z -> Z
}
_UPPER_TO_LOWER_RATIO: Final[dict[int, tuple[int, float]]] = {
    **{upper: (lower, 0.50) for lower, upper in _DISTINCT_LOWERCASE_TO_UPPER.items()},
    **{upper: (lower, 0.30) for lower, upper in _SIMILAR_LOWERCASE_TO_UPPER.items()},
}
_ALL_MAPPED_LOWERCASE: Final[dict[int, int]] = {
    **_DISTINCT_LOWERCASE_TO_UPPER,
    **_SIMILAR_LOWERCASE_TO_UPPER,
}


def _select_device(requested: str | None = None) -> torch.device:
    if requested is not None:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _render_emnist_glyph_like_trajectory(
    raw_28x28: NDArray[np.uint8],
    rng: np.random.Generator,
    render_cfg: RenderConfig,
    *,
    augment: bool,
) -> NDArray[np.uint8]:
    """Convert a raw EMNIST glyph into a 128x128 RGB trajectory-style stroke image."""
    # EMNIST raw images are transposed relative to upright orientation.
    upright = np.ascontiguousarray(raw_28x28.T, dtype=np.uint8)
    size = render_cfg.image_size

    # Crop tight bounding box and normalize into padded square keeping aspect ratio.
    ys, xs = np.nonzero(upright > 32)
    if len(xs) == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cropped = upright[y0:y1, x0:x1]

    up_scale = 5
    big = cv2.resize(
        cropped,
        (max(8, cropped.shape[1] * up_scale), max(8, cropped.shape[0] * up_scale)),
        interpolation=cv2.INTER_CUBIC,
    )
    _, binary = cv2.threshold(big, 96, 255, cv2.THRESH_BINARY)

    # Erode toward stroke centerline (~3-5 px target width inside 128x128 canvas).
    erode_iters = int(rng.integers(1, 5)) if augment else 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thinned = binary
    for iters in range(erode_iters, 0, -1):
        candidate = cv2.erode(binary, kernel, iterations=iters)
        if int(np.count_nonzero(candidate)) >= 16:
            thinned = candidate
            break

    bh, bw = thinned.shape[:2]
    span = float(max(bw, bh))
    usable = (1.0 - 2.0 * render_cfg.padding_ratio) * size
    scale_factor = usable / max(1.0, span)
    if augment:
        scale_x = scale_factor * float(rng.uniform(0.85, 1.16))
        scale_y = scale_factor * float(rng.uniform(0.85, 1.16))
    else:
        scale_x = scale_factor
        scale_y = scale_factor

    target_w = max(2, min(size - 4, round(bw * scale_x)))
    target_h = max(2, min(size - 4, round(bh * scale_y)))
    resized = cv2.resize(thinned, (target_w, target_h), interpolation=cv2.INTER_AREA)

    mask = np.zeros((size, size), dtype=np.uint8)
    dx = round((rng.uniform(-0.06, 0.06) if augment else 0.0) * size)
    dy = round((rng.uniform(-0.06, 0.06) if augment else 0.0) * size)
    ox = min(size - target_w, max(0, (size - target_w) // 2 + dx))
    oy = min(size - target_h, max(0, (size - target_h) // 2 + dy))
    mask[oy : oy + target_h, ox : ox + target_w] = resized

    if augment:
        angle = float(rng.uniform(-12.0, 12.0))
        shear = float(rng.uniform(-0.18, 0.18))
        center = size * 0.5
        rot_m = cv2.getRotationMatrix2D((center, center), angle, 1.0)
        rot_3x3 = np.vstack([rot_m, np.array([0.0, 0.0, 1.0], dtype=np.float64)])
        shear_3x3 = np.array(
            [[1.0, shear, -shear * center], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        affine_m = (rot_3x3 @ shear_3x3)[:2, :]
        mask = np.asarray(
            cv2.warpAffine(
                mask,
                affine_m,
                (size, size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ),
            dtype=np.uint8,
        )

    # Slight anti-aliased smoothing + gentle thickness variation matching cv2.LINE_AA.
    mask_f = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0.55)
    mask_f = np.clip(mask_f * 1.35, 0.0, 1.0)

    # Colorize using renderer.py gradients so single- and multi-stroke colors match live ROI.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(1.0, float(size - 1))
    mode = float(rng.random()) if augment else 0.25
    color_field = np.zeros((size, size, 3), dtype=np.float32)

    if mode < 0.60:
        theta = float(rng.uniform(0.0, 2.0 * math.pi)) if augment else math.pi * 0.35
        proj = np.cos(theta) * (xx - 0.5) + np.sin(theta) * (yy - 0.5) + 0.5
        u_map = np.clip(proj, 0.0, 1.0)
        c0, c1, c2 = _SINGLE_STROKE_GRADIENT
        low = u_map <= 0.5
        t_low = np.clip(u_map * 2.0, 0.0, 1.0)[..., None]
        t_high = np.clip((u_map - 0.5) * 2.0, 0.0, 1.0)[..., None]
        c0_a = np.array(c0, dtype=np.float32)
        c1_a = np.array(c1, dtype=np.float32)
        c2_a = np.array(c2, dtype=np.float32)
        color_field = np.where(
            low[..., None],
            c0_a + (c1_a - c0_a) * t_low,
            c1_a + (c2_a - c1_a) * t_high,
        )
    else:
        num_bands = int(rng.integers(2, 5)) if augment else 2
        axis = yy if (rng.random() < 0.5) else xx
        band_idx = np.clip((axis * num_bands).astype(np.int32), 0, num_bands - 1)
        for b in range(num_bands):
            s_rgb, e_rgb = _MULTI_STROKE_GRADIENTS[b % len(_MULTI_STROKE_GRADIENTS)]
            mid_rgb = _lerp_rgb(s_rgb, e_rgb, 0.5)
            color_field[band_idx == b] = np.array(mid_rgb, dtype=np.float32)

    rgb = np.clip(color_field * mask_f[..., None], 0.0, 255.0).astype(np.uint8)
    return rgb


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _augment_trajectory_for_training(
    sample: CharacterSample,
    rng: np.random.Generator,
    aug_cfg: AugmentConfig,
) -> CharacterSample:
    """Apply air-writing geometric, slant, stroke-direction, and micro-hook augmentations."""
    base = augment_sample(sample, rng, aug_cfg)
    all_x = [pt.x for stroke in base.strokes for pt in stroke.points]
    all_y = [pt.y for stroke in base.strokes for pt in stroke.points]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    span = max(max_x - min_x, max_y - min_y, 0.2)

    stretch_x = float(rng.uniform(0.80, 1.24))
    stretch_y = float(rng.uniform(0.80, 1.24))
    shear = float(rng.uniform(-0.25, 0.25))

    raw_strokes: list[list[tuple[float, float]]] = []
    for stroke in base.strokes:
        pts: list[tuple[float, float]] = []
        for pt in stroke.points:
            nx = cx + (pt.x - cx) * stretch_x + shear * (pt.y - cy)
            ny = cy + (pt.y - cy) * stretch_y
            pts.append((nx, ny))
        raw_strokes.append(pts)

    # Optionally reverse stroke order and/or stroke direction so CNN does not rely on color order
    if float(rng.random()) < 0.35:
        if len(raw_strokes) > 1 and float(rng.random()) < 0.60:
            raw_strokes.reverse()
        flipped_any = False
        for idx, pts in enumerate(raw_strokes):
            if float(rng.random()) < 0.55:
                raw_strokes[idx] = list(reversed(pts))
                flipped_any = True
        if not flipped_any:
            raw_strokes[0] = list(reversed(raw_strokes[0]))

    # Optionally add short pen-down / pen-up lead-in/lead-out air-writing micro-hooks
    if float(rng.random()) < 0.35:
        hook_len = span * float(rng.uniform(0.03, 0.055))
        if float(rng.random()) < 0.70 and len(raw_strokes[0]) >= 2:
            p0, p1 = raw_strokes[0][0], raw_strokes[0][1]
            base_angle = math.atan2(p0[1] - p1[1], p0[0] - p1[0]) + float(rng.uniform(-0.9, 0.9))
            raw_strokes[0].insert(
                0,
                (p0[0] + hook_len * math.cos(base_angle), p0[1] + hook_len * math.sin(base_angle)),
            )
        if float(rng.random()) < 0.55 and len(raw_strokes[-1]) >= 2:
            p_last, p_prev = raw_strokes[-1][-1], raw_strokes[-1][-2]
            end_angle = math.atan2(p_last[1] - p_prev[1], p_last[0] - p_prev[0]) + float(
                rng.uniform(-0.9, 0.9)
            )
            raw_strokes[-1].append(
                (
                    p_last[0] + hook_len * math.cos(end_angle),
                    p_last[1] + hook_len * math.sin(end_angle),
                )
            )

    tx_vals = [x for pts in raw_strokes for x, _ in pts]
    ty_vals = [y for pts in raw_strokes for _, y in pts]
    min_tx, max_tx = min(tx_vals), max(tx_vals)
    min_ty, max_ty = min(ty_vals), max(ty_vals)
    fix_x = (
        -min_tx
        if (max_tx - min_tx <= 1.0 and min_tx < 0.0)
        else (1.0 - max_tx if (max_tx - min_tx <= 1.0 and max_tx > 1.0) else 0.0)
    )
    fix_y = (
        -min_ty
        if (max_ty - min_ty <= 1.0 and min_ty < 0.0)
        else (1.0 - max_ty if (max_ty - min_ty <= 1.0 and max_ty > 1.0) else 0.0)
    )

    t = 0.0
    final_strokes: list[Stroke] = []
    for pts in raw_strokes:
        stroke_pts: list[TrajectoryPoint] = []
        for x, y in pts:
            stroke_pts.append(
                TrajectoryPoint(x=_clamp01(x + fix_x), y=_clamp01(y + fix_y), t=round(t, 4))
            )
            t += 0.03
        final_strokes.append(Stroke(points=tuple(stroke_pts)))
        t += 0.10

    return CharacterSample(
        label=base.label,
        writer_id=base.writer_id,
        mechanism=base.mechanism,
        roi_size=base.roi_size,
        strokes=tuple(final_strokes),
        timestamp_iso=base.timestamp_iso,
        notes=base.notes,
    )


class MixedHandwritingDataset(Dataset[tuple[Tensor, int]]):
    """Dataset mixing real EMNIST (0-9, A-Z + safe a-z) glyphs with augmented trajectory renders."""

    def __init__(
        self,
        emnist_images: NDArray[np.uint8],
        emnist_targets: NDArray[np.int64],
        trajectory_samples: Sequence[CharacterSample],
        class_labels: Sequence[str],
        *,
        traj_repeats: int,
        render_cfg: RenderConfig,
        augment: bool,
        seed: int = 42,
    ) -> None:
        self._emnist_images = emnist_images
        self._emnist_targets = emnist_targets
        self._traj_samples = list(trajectory_samples)
        self._traj_repeats = traj_repeats
        self._label_to_idx = {lbl: idx for idx, lbl in enumerate(class_labels)}
        self._render_cfg = render_cfg
        self._augment = augment
        self._seed = seed
        self._epoch = 0
        self._aug_cfg = AugmentConfig(
            max_rotation_deg=13.0,
            scale_range=(0.82, 1.14),
            max_shift_ratio=0.08,
            point_jitter_std=0.005,
        )
        self._mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        return len(self._emnist_images) + len(self._traj_samples) * self._traj_repeats

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        rng = np.random.default_rng((self._seed, self._epoch, index))
        emnist_count = len(self._emnist_images)
        if index < emnist_count:
            rgb = _render_emnist_glyph_like_trajectory(
                self._emnist_images[index],
                rng,
                self._render_cfg,
                augment=self._augment,
            )
            label_idx = int(self._emnist_targets[index])
        else:
            sample = self._traj_samples[(index - emnist_count) % len(self._traj_samples)]
            if self._augment:
                chosen = _augment_trajectory_for_training(sample, rng, self._aug_cfg)
                thickness = int(rng.choice(_THICKNESS_CHOICES))
                render_cfg = replace(self._render_cfg, line_thickness=thickness)
            else:
                chosen = sample
                render_cfg = self._render_cfg
            rgb = render_trajectory_image(chosen, render_cfg)
            label_idx = self._label_to_idx[chosen.label]

        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
        return (tensor - self._mean) / self._std, label_idx


def _extract_emnist_arrays(dataset: Any) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    data_raw = dataset.data.numpy() if hasattr(dataset.data, "numpy") else np.asarray(dataset.data)
    targets_raw = (
        dataset.targets.numpy()
        if hasattr(dataset.targets, "numpy")
        else np.asarray(dataset.targets)
    )
    return np.asarray(data_raw, dtype=np.uint8), np.asarray(targets_raw, dtype=np.int64)


def _sample_balanced_emnist(
    dataset: Any,
    max_per_class: int,
    seed: int,
    *,
    include_lowercase: bool = True,
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    data_np, targets_np = _extract_emnist_arrays(dataset)
    rng = np.random.default_rng(seed)

    chosen_imgs: list[NDArray[np.uint8]] = []
    chosen_targets: list[NDArray[np.int64]] = []
    for cls_idx in range(36):
        upper_indices = np.flatnonzero(targets_np == cls_idx)
        rng.shuffle(upper_indices)

        if include_lowercase and cls_idx in _UPPER_TO_LOWER_RATIO:
            lower_cls, lower_frac = _UPPER_TO_LOWER_RATIO[cls_idx]
            lower_indices = np.flatnonzero(targets_np == lower_cls)
            rng.shuffle(lower_indices)
            lower_count = min(len(lower_indices), round(max_per_class * lower_frac))
            upper_count = min(len(upper_indices), max_per_class - lower_count)
            # Top up if one pool has fewer items than requested
            if upper_count + lower_count < max_per_class:
                needed = max_per_class - upper_count - lower_count
                extra_lower = min(len(lower_indices) - lower_count, needed)
                lower_count += max(0, extra_lower)
                needed = max_per_class - upper_count - lower_count
                extra_upper = min(len(upper_indices) - upper_count, needed)
                upper_count += max(0, extra_upper)
            selected = np.concatenate((upper_indices[:upper_count], lower_indices[:lower_count]))
            chosen_imgs.append(data_np[selected])
            chosen_targets.append(np.full(len(selected), cls_idx, dtype=np.int64))
        else:
            selected = upper_indices[:max_per_class]
            chosen_imgs.append(data_np[selected])
            chosen_targets.append(np.full(len(selected), cls_idx, dtype=np.int64))

    return np.concatenate(chosen_imgs, axis=0), np.concatenate(chosen_targets, axis=0)


def _sample_lowercase_emnist(
    dataset: Any,
    max_per_class: int,
    seed: int,
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Sample mapped EMNIST lowercase (a-z excluding digit collisions) with uppercase targets."""
    data_np, targets_np = _extract_emnist_arrays(dataset)
    rng = np.random.default_rng(seed)

    chosen_imgs: list[NDArray[np.uint8]] = []
    chosen_targets: list[NDArray[np.int64]] = []
    for lower_cls, upper_cls in sorted(_ALL_MAPPED_LOWERCASE.items()):
        indices = np.flatnonzero(targets_np == lower_cls)
        rng.shuffle(indices)
        selected = indices[:max_per_class]
        if len(selected) == 0:
            continue
        chosen_imgs.append(data_np[selected])
        chosen_targets.append(np.full(len(selected), upper_cls, dtype=np.int64))

    if not chosen_imgs:
        return np.empty((0, 28, 28), dtype=np.uint8), np.empty((0,), dtype=np.int64)
    return np.concatenate(chosen_imgs, axis=0), np.concatenate(chosen_targets, axis=0)


@torch.inference_mode()
def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, int]],
    device: torch.device,
    num_classes: int,
) -> tuple[float, float, float]:
    model.eval()
    correct = 0
    top3_correct = 0
    total = 0
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        preds = logits.argmax(dim=1)
        _, top3 = torch.topk(logits, min(3, num_classes), dim=1)
        top3_correct += int(top3.eq(targets.unsqueeze(1)).any(dim=1).sum().item())
        correct += int((preds == targets).sum().item())
        total += int(targets.size(0))
        for p, t in zip(preds.tolist(), targets.tolist(), strict=True):
            if p == t:
                tp[t] += 1
            else:
                fp[p] += 1
                fn[t] += 1
    present_f1s = [
        2 * a / (2 * a + b + c) if (2 * a + b + c) > 0 else 0.0
        for a, b, c in zip(tp, fp, fn, strict=True)
        if (a + c) > 0
    ]
    macro_f1 = sum(present_f1s) / max(1, len(present_f1s))
    return correct / max(1, total), macro_f1, top3_correct / max(1, total)


def train_emnist_mobilenet(
    output_checkpoint: Path | str = DEFAULT_OUTPUT_CHECKPOINT,
    *,
    emnist_cache_dir: Path | str = DEFAULT_EMNIST_CACHE_DIR,
    epochs: int = 8,
    batch_size: int = 128,
    learning_rate: float = 1.5e-3,
    train_per_class: int = 1000,
    val_per_class: int = 200,
    num_workers: int = 4,
    seed: int = 42,
    device_name: str | None = None,
    config: AppConfig | None = None,
) -> Path:
    """Fine-tune MobileNetV3-Small on EMNIST (0-9, A-Z, safe a-z) + AirWriting trajectories."""
    cfg = load_config() if config is None else config
    class_labels = cfg.characters.all_labels
    render_cfg = RenderConfig(image_size=128, padding_ratio=0.14, line_thickness=3)
    device = _select_device(device_name)

    cache_path = Path(emnist_cache_dir)
    emnist_train_raw = EMNIST(root=str(cache_path), split="byclass", train=True, download=True)
    emnist_val_raw = EMNIST(root=str(cache_path), split="byclass", train=False, download=True)

    train_imgs, train_targets = _sample_balanced_emnist(
        emnist_train_raw, train_per_class, seed, include_lowercase=True
    )
    upper_val_imgs, upper_val_targets = _sample_balanced_emnist(
        emnist_val_raw, val_per_class, seed + 1, include_lowercase=False
    )
    lower_val_imgs, lower_val_targets = _sample_lowercase_emnist(
        emnist_val_raw, val_per_class, seed + 2
    )

    templates = load_recognition_templates(cfg)
    train_ds = MixedHandwritingDataset(
        train_imgs,
        train_targets,
        templates,
        class_labels,
        traj_repeats=max(1, round((300 * 36) / len(templates))),
        render_cfg=render_cfg,
        augment=True,
        seed=seed,
    )
    emnist_upper_val_ds = MixedHandwritingDataset(
        upper_val_imgs,
        upper_val_targets,
        [],
        class_labels,
        traj_repeats=0,
        render_cfg=render_cfg,
        augment=False,
        seed=seed + 10,
    )
    emnist_lower_val_ds = MixedHandwritingDataset(
        lower_val_imgs,
        lower_val_targets,
        [],
        class_labels,
        traj_repeats=0,
        render_cfg=render_cfg,
        augment=False,
        seed=seed + 15,
    )
    traj_val_ds = MixedHandwritingDataset(
        np.empty((0, 28, 28), dtype=np.uint8),
        np.empty((0,), dtype=np.int64),
        templates,
        class_labels,
        traj_repeats=6,
        render_cfg=render_cfg,
        augment=True,
        seed=seed + 20,
    )

    gen = torch.Generator().manual_seed(seed)
    worker_count = max(0, int(num_workers))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=worker_count,
    )
    emnist_upper_val_loader = DataLoader(
        emnist_upper_val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=worker_count,
    )
    emnist_lower_val_loader = DataLoader(
        emnist_lower_val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=worker_count,
    )
    traj_val_loader = DataLoader(
        traj_val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=worker_count,
    )

    torch.manual_seed(seed)
    model = build_mobilenet_v3_small(class_labels, pretrained_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    destination = Path(output_checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_ds.set_epoch(epoch - 1)
        model.train()
        running_loss = 0.0
        seen = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * int(targets.size(0))
            seen += int(targets.size(0))
        scheduler.step()

        u_acc, u_f1, u_top3 = _evaluate_loader(
            model, emnist_upper_val_loader, device, len(class_labels)
        )
        l_acc, l_f1, l_top3 = _evaluate_loader(
            model, emnist_lower_val_loader, device, len(class_labels)
        )
        t_acc, t_f1, t_top3 = _evaluate_loader(model, traj_val_loader, device, len(class_labels))
        combined_score = 0.40 * u_f1 + 0.30 * l_f1 + 0.30 * t_f1
        elapsed = time.perf_counter() - t0
        print(
            f"[Epoch {epoch}/{epochs}] ({elapsed:.1f}s, {device}) "
            f"loss={running_loss / max(1, seen):.4f} | "
            f"Upper top1={u_acc * 100:.2f}% top3={u_top3 * 100:.2f}% | "
            f"Lower top1={l_acc * 100:.2f}% top3={l_top3 * 100:.2f}% | "
            f"Traj top1={t_acc * 100:.2f}% top3={t_top3 * 100:.2f}%",
            flush=True,
        )

        if combined_score > best_score:
            best_score = combined_score
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model_state_dict": cpu_state,
                    "class_labels": list(class_labels),
                    "render_config": asdict(render_cfg),
                    "val_macro_f1": float(combined_score),
                    "val_top1_acc": float(0.40 * u_acc + 0.30 * l_acc + 0.30 * t_acc),
                    "val_top3_acc": float(0.40 * u_top3 + 0.30 * l_top3 + 0.30 * t_top3),
                    "emnist_val_top1": float(u_acc),
                    "emnist_lower_val_top1": float(l_acc),
                    "traj_val_top1": float(t_acc),
                },
                destination,
            )

    summary_path = destination.with_suffix(".metrics.json")
    summary_path.write_text(
        json.dumps(
            {
                "checkpoint": str(destination),
                "device": str(device),
                "epochs": epochs,
                "best_combined_f1": best_score,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune pretrained MobileNetV3-Small on EMNIST + AirWriting trajectories."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_OUTPUT_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--val-per-class", type=int, default=200)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)
    saved = train_emnist_mobilenet(
        args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        num_workers=args.num_workers,
        device_name=args.device,
        seed=args.seed,
    )
    print(f"Saved pretrained EMNIST+trajectory checkpoint: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
