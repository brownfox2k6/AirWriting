"""Training data pipeline and CLI for MobileNetV3-Small recognition."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from airwriting.config import AppConfig, load_config
from airwriting.core.trajectory import load_sample
from airwriting.recognition.dataset import DatasetEntry, DatasetSplit, load_split_manifest
from airwriting.recognition.mobilenet import (
    _image_tensor,
    _validate_class_labels,
    build_mobilenet_v3_small,
)
from airwriting.recognition.renderer import AugmentConfig, RenderConfig, augment_sample

_DEFAULT_RENDER_CONFIG = RenderConfig()
_DEFAULT_AUGMENT_CONFIG = AugmentConfig()


class TrajectoryDataset(Dataset[tuple[Tensor, Tensor]]):
    """Load trajectory entries and render normalized tensors, augmenting only when enabled."""

    def __init__(
        self,
        entries: Sequence[DatasetEntry],
        class_labels: Sequence[str],
        *,
        augment: bool,
        render_config: RenderConfig = _DEFAULT_RENDER_CONFIG,
        augment_config: AugmentConfig = _DEFAULT_AUGMENT_CONFIG,
        seed: int = 42,
        config: AppConfig | None = None,
    ) -> None:
        self._entries = tuple(entries)
        self._labels = _validate_class_labels(class_labels)
        self._label_indices = {label: index for index, label in enumerate(self._labels)}
        self._augment = augment
        self._render_config = render_config
        self._augment_config = augment_config
        self._seed = seed
        self._config = config
        self._epoch = 0
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if any(entry.label not in self._label_indices for entry in self._entries):
            raise ValueError("Every dataset entry label must be present in class_labels")

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        entry = self._entries[index]
        if entry.dataset_root is None:
            raise ValueError(f"Dataset entry has no dataset_root: {entry.path}")
        sample = load_sample(entry.dataset_root / entry.path, config=self._config)
        if sample.writer_id != entry.writer_id or sample.label != entry.label:
            raise ValueError(f"Dataset metadata does not match sample file: {entry.path}")
        if self._augment:
            rng = np.random.default_rng(np.random.SeedSequence([self._seed, self._epoch, index]))
            sample = augment_sample(sample, rng, self._augment_config)
        label_index = torch.tensor(self._label_indices[entry.label], dtype=torch.long)
        return _image_tensor(sample, self._render_config), label_index

    def set_epoch(self, epoch: int) -> None:
        """Change the deterministic augmentation stream for the next training epoch."""
        self._epoch = epoch


@dataclass(frozen=True)
class EpochMetrics:
    """Loss and classification metrics for one pass over a dataset split."""

    loss: float
    accuracy: float
    macro_f1: float
    top3_accuracy: float


@dataclass(frozen=True)
class TrainingResult:
    """Best validation checkpoint and deterministic training history."""

    checkpoint_path: Path
    history_path: Path
    class_labels: tuple[str, ...]
    best_epoch: int
    best_metrics: EpochMetrics
    history: tuple[dict[str, float | int], ...]


def _class_labels(
    split: DatasetSplit,
    requested: Sequence[str] | None,
    config: AppConfig | None,
) -> tuple[str, ...]:
    entries = (*split.train, *split.val, *split.test)
    present = {entry.label for entry in entries}
    if requested is None:
        configured = (config or load_config()).characters.all_labels
        requested = (
            *[label for label in configured if label in present],
            *sorted(present - set(configured)),
        )
    labels = _validate_class_labels(requested)
    unknown = present - set(labels)
    if unknown:
        raise ValueError(f"class_labels omit dataset labels: {sorted(unknown)}")
    train_labels = {entry.label for entry in split.train}
    untrained = set(labels) - train_labels
    if untrained:
        raise ValueError(f"class labels have no training samples: {sorted(untrained)}")
    return labels


def _validate_device(device: str | torch.device) -> torch.device:
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if selected.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    if selected.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be cpu, cuda, or mps")
    return selected


def _metrics(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> EpochMetrics:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    top3_correct = 0
    true_positive = [0] * num_classes
    false_positive = [0] * num_classes
    false_negative = [0] * num_classes
    with torch.inference_mode():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            total_loss += float(criterion(logits, targets).item()) * len(targets)
            predictions = logits.argmax(dim=1)
            correct += int((predictions == targets).sum().item())
            top_indices = logits.topk(min(3, num_classes), dim=1).indices
            top3_correct += int((top_indices == targets[:, None]).any(dim=1).sum().item())
            for target, prediction in zip(targets.tolist(), predictions.tolist(), strict=True):
                if target == prediction:
                    true_positive[target] += 1
                else:
                    false_positive[prediction] += 1
                    false_negative[target] += 1
            total += len(targets)
    if total == 0:
        raise ValueError("Cannot calculate metrics for an empty dataset")
    f1_scores = [
        2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        for tp, fp, fn in zip(true_positive, false_positive, false_negative, strict=True)
    ]
    return EpochMetrics(
        loss=total_loss / total,
        accuracy=correct / total,
        macro_f1=sum(f1_scores) / num_classes,
        top3_accuracy=top3_correct / total,
    )


def _train_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> EpochMetrics:
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0
    top3_correct = 0
    true_positive = [0] * num_classes
    false_positive = [0] * num_classes
    false_negative = [0] * num_classes
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(targets)
        predictions = logits.argmax(dim=1)
        correct += int((predictions == targets).sum().item())
        top_indices = logits.topk(min(3, num_classes), dim=1).indices
        top3_correct += int((top_indices == targets[:, None]).any(dim=1).sum().item())
        for target, prediction in zip(targets.tolist(), predictions.tolist(), strict=True):
            if target == prediction:
                true_positive[target] += 1
            else:
                false_positive[prediction] += 1
                false_negative[target] += 1
        total += len(targets)
    if total == 0:
        raise ValueError("Cannot train on an empty dataset")
    f1_scores = [
        2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        for tp, fp, fn in zip(true_positive, false_positive, false_negative, strict=True)
    ]
    return EpochMetrics(
        total_loss / total,
        correct / total,
        sum(f1_scores) / num_classes,
        top3_correct / total,
    )


def train_mobilenet(
    split: DatasetSplit,
    checkpoint_path: Path | str,
    *,
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    class_labels: Sequence[str] | None = None,
    render_config: RenderConfig = _DEFAULT_RENDER_CONFIG,
    augment_config: AugmentConfig = _DEFAULT_AUGMENT_CONFIG,
    pretrained_backbone: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 42,
    history_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> TrainingResult:
    """Train using Train and Val only, saving the checkpoint with highest Val macro-F1."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be finite and positive")
    if not split.train or not split.val or not split.test:
        raise ValueError("Train, Val, and Test splits must all contain samples")
    writer_sets = {
        "Train": {entry.writer_id for entry in split.train},
        "Val": {entry.writer_id for entry in split.val},
        "Test": {entry.writer_id for entry in split.test},
    }
    split_names = tuple(writer_sets)
    for index, first_name in enumerate(split_names):
        for second_name in split_names[index + 1 :]:
            if writer_sets[first_name] & writer_sets[second_name]:
                raise ValueError(
                    f"writer leakage detected between {first_name} and {second_name} splits"
                )
    labels = _class_labels(split, class_labels, config)
    target_device = _validate_device(device)
    torch.manual_seed(seed)
    train_data = TrajectoryDataset(
        split.train,
        labels,
        augment=True,
        render_config=render_config,
        augment_config=augment_config,
        seed=seed,
        config=config,
    )
    val_data = TrajectoryDataset(
        split.val,
        labels,
        augment=False,
        render_config=render_config,
        seed=seed,
        config=config,
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    model = build_mobilenet_v3_small(labels, pretrained_backbone=pretrained_backbone).to(
        target_device
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    destination = Path(checkpoint_path)
    history_destination = Path(history_path) if history_path else destination.with_suffix(".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    history_destination.parent.mkdir(parents=True, exist_ok=True)

    best_epoch = 0
    best_metrics: EpochMetrics | None = None
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        train_data.set_epoch(epoch - 1)
        train_metrics = _train_epoch(
            model, train_loader, optimizer, criterion, target_device, len(labels)
        )
        val_metrics = _metrics(model, val_loader, criterion, target_device, len(labels))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics.loss,
                "train_accuracy": train_metrics.accuracy,
                "train_macro_f1": train_metrics.macro_f1,
                "train_top3_accuracy": train_metrics.top3_accuracy,
                "val_loss": val_metrics.loss,
                "val_accuracy": val_metrics.accuracy,
                "val_macro_f1": val_metrics.macro_f1,
                "val_top3_accuracy": val_metrics.top3_accuracy,
            }
        )
        if best_metrics is None or val_metrics.macro_f1 > best_metrics.macro_f1:
            best_epoch, best_metrics = epoch, val_metrics
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_labels": list(labels),
                    "render_config": asdict(render_config),
                    "val_macro_f1": val_metrics.macro_f1,
                    "val_top1_acc": val_metrics.accuracy,
                    "val_top3_acc": val_metrics.top3_accuracy,
                },
                destination,
            )

    assert best_metrics is not None
    history_destination.write_text(
        json.dumps({"class_labels": list(labels), "history": history}, indent=2) + "\n",
        encoding="utf-8",
    )
    return TrainingResult(
        checkpoint_path=destination,
        history_path=history_destination,
        class_labels=labels,
        best_epoch=best_epoch,
        best_metrics=best_metrics,
        history=tuple(history),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Train from a #16 split manifest: ``python -m airwriting.recognition.train_mobilenet``."""
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Small on AirWriting data.")
    parser.add_argument("--manifest", type=Path, required=True, help="Dataset split manifest")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Output checkpoint path")
    parser.add_argument("--history", type=Path, help="Training history JSON output path")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument(
        "--no-pretrained-backbone",
        action="store_true",
        help="Initialize without downloading ImageNet weights",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        split = load_split_manifest(args.manifest)
        result = train_mobilenet(
            split,
            args.checkpoint,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            config=load_config(),
            pretrained_backbone=not args.no_pretrained_backbone,
            device=args.device,
            seed=args.seed,
            history_path=args.history,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Training error: {exc}\n")
    print(f"Best epoch: {result.best_epoch}")
    print(f"Val loss: {result.best_metrics.loss:.6f}")
    print(f"Val accuracy: {result.best_metrics.accuracy:.6f}")
    print(f"Val macro-F1: {result.best_metrics.macro_f1:.6f}")
    print(f"Val top-3 accuracy: {result.best_metrics.top3_accuracy:.6f}")
    print(f"Checkpoint: {result.checkpoint_path}")
    print(f"History: {result.history_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
