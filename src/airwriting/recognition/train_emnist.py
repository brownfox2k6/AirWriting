"""Pretrained MobileNetV3-Small fine-tuning on EMNIST (0-9, A-Z) + AirWriting trajectories."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import EMNIST

from airwriting.config import AppConfig, load_config
from airwriting.core.trajectory import CharacterSample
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
    erode_iters = int(rng.integers(1, 3)) if augment else 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thinned = cv2.erode(binary, kernel, iterations=erode_iters)
    if int(np.count_nonzero(thinned)) < 16:
        thinned = binary

    bh, bw = thinned.shape[:2]
    span = float(max(bw, bh))
    usable = (1.0 - 2.0 * render_cfg.padding_ratio) * size
    scale_factor = usable / max(1.0, span)
    if augment:
        scale_factor *= float(rng.uniform(0.86, 1.12))

    target_w = max(2, min(size - 4, round(bw * scale_factor)))
    target_h = max(2, min(size - 4, round(bh * scale_factor)))
    resized = cv2.resize(thinned, (target_w, target_h), interpolation=cv2.INTER_AREA)

    mask = np.zeros((size, size), dtype=np.uint8)
    dx = round((rng.uniform(-0.06, 0.06) if augment else 0.0) * size)
    dy = round((rng.uniform(-0.06, 0.06) if augment else 0.0) * size)
    ox = min(size - target_w, max(0, (size - target_w) // 2 + dx))
    oy = min(size - target_h, max(0, (size - target_h) // 2 + dy))
    mask[oy : oy + target_h, ox : ox + target_w] = resized

    if augment:
        angle = float(rng.uniform(-11.0, 11.0))
        rot_m = cv2.getRotationMatrix2D((size * 0.5, size * 0.5), angle, 1.0)
        mask = np.asarray(
            cv2.warpAffine(
                mask,
                rot_m,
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


class MixedHandwritingDataset(Dataset[tuple[Tensor, int]]):
    """Dataset mixing real EMNIST (0-9, A-Z) glyphs with augmented trajectory renders."""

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
            chosen = augment_sample(sample, rng, self._aug_cfg) if self._augment else sample
            rgb = render_trajectory_image(chosen, self._render_cfg)
            label_idx = self._label_to_idx[chosen.label]

        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
        return (tensor - self._mean) / self._std, label_idx


def _sample_balanced_emnist(
    dataset: EMNIST,
    max_per_class: int,
    seed: int,
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    data_np = dataset.data.numpy()
    targets_np = dataset.targets.numpy()
    rng = np.random.default_rng(seed)

    chosen_imgs: list[NDArray[np.uint8]] = []
    chosen_targets: list[NDArray[np.int64]] = []
    for cls_idx in range(36):
        indices = np.flatnonzero(targets_np == cls_idx)
        rng.shuffle(indices)
        selected = indices[:max_per_class]
        chosen_imgs.append(data_np[selected])
        chosen_targets.append(targets_np[selected].astype(np.int64))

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
    f1s = [
        2 * a / (2 * a + b + c) if (2 * a + b + c) > 0 else 0.0
        for a, b, c in zip(tp, fp, fn, strict=True)
    ]
    return correct / max(1, total), sum(f1s) / num_classes, top3_correct / max(1, total)


def train_emnist_mobilenet(
    output_checkpoint: Path | str = DEFAULT_OUTPUT_CHECKPOINT,
    *,
    emnist_cache_dir: Path | str = DEFAULT_EMNIST_CACHE_DIR,
    epochs: int = 8,
    batch_size: int = 128,
    learning_rate: float = 1.5e-3,
    train_per_class: int = 900,
    val_per_class: int = 150,
    seed: int = 42,
    device_name: str | None = None,
    config: AppConfig | None = None,
) -> Path:
    """Fine-tune pretrained MobileNetV3-Small on EMNIST (0-9, A-Z) + AirWriting trajectories."""
    cfg = load_config() if config is None else config
    class_labels = cfg.characters.all_labels
    render_cfg = RenderConfig(image_size=128, padding_ratio=0.14, line_thickness=3)
    device = _select_device(device_name)

    cache_path = Path(emnist_cache_dir)
    emnist_train_raw = EMNIST(root=str(cache_path), split="byclass", train=True, download=True)
    emnist_val_raw = EMNIST(root=str(cache_path), split="byclass", train=False, download=True)

    train_imgs, train_targets = _sample_balanced_emnist(emnist_train_raw, train_per_class, seed)
    val_imgs, val_targets = _sample_balanced_emnist(emnist_val_raw, val_per_class, seed + 1)

    templates = load_recognition_templates(cfg)
    train_ds = MixedHandwritingDataset(
        train_imgs,
        train_targets,
        templates,
        class_labels,
        traj_repeats=max(1, round((220 * 36) / len(templates))),
        render_cfg=render_cfg,
        augment=True,
        seed=seed,
    )
    emnist_val_ds = MixedHandwritingDataset(
        val_imgs,
        val_targets,
        [],
        class_labels,
        traj_repeats=0,
        render_cfg=render_cfg,
        augment=False,
        seed=seed + 10,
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
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    emnist_val_loader = DataLoader(emnist_val_ds, batch_size=batch_size, shuffle=False)
    traj_val_loader = DataLoader(traj_val_ds, batch_size=batch_size, shuffle=False)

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

        e_acc, e_f1, e_top3 = _evaluate_loader(model, emnist_val_loader, device, len(class_labels))
        t_acc, t_f1, t_top3 = _evaluate_loader(model, traj_val_loader, device, len(class_labels))
        combined_score = 0.5 * e_f1 + 0.5 * t_f1
        elapsed = time.perf_counter() - t0
        print(
            f"[Epoch {epoch}/{epochs}] ({elapsed:.1f}s, {device}) "
            f"loss={running_loss / max(1, seen):.4f} | "
            f"EMNIST top1={e_acc * 100:.2f}% top3={e_top3 * 100:.2f}% | "
            f"Traj top1={t_acc * 100:.2f}% top3={t_top3 * 100:.2f}%"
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
                    "val_top1_acc": float(0.5 * e_acc + 0.5 * t_acc),
                    "val_top3_acc": float(0.5 * e_top3 + 0.5 * t_top3),
                    "emnist_val_top1": float(e_acc),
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
    parser.add_argument("--train-per-class", type=int, default=900)
    parser.add_argument("--val-per-class", type=int, default=150)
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
        device_name=args.device,
        seed=args.seed,
    )
    print(f"Saved pretrained EMNIST+trajectory checkpoint: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
