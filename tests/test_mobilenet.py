"""Tests for MobileNetV3 training and inference contracts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from airwriting.config import load_config
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint, save_sample
from airwriting.recognition import MobileNetV3Recognizer as ExportedMobileNetV3Recognizer
from airwriting.recognition.base import Recognizer
from airwriting.recognition.dataset import (
    DatasetEntry,
    create_writer_independent_split,
    save_split_manifest,
)
from airwriting.recognition.mobilenet import build_mobilenet_v3_small
from airwriting.recognition.renderer import AugmentConfig, RenderConfig, render_trajectory_image
from airwriting.recognition.train_mobilenet import TrajectoryDataset, train_mobilenet
from airwriting.recognition.train_mobilenet import main as train_main


def _sample(label: str, writer_id: str) -> CharacterSample:
    return CharacterSample(
        label=label,
        writer_id=writer_id,
        mechanism="M3_spacebar",
        roi_size=(640, 480),
        strokes=(
            Stroke(
                points=(
                    TrajectoryPoint(0.2, 0.2, 0.0),
                    TrajectoryPoint(0.5, 0.7, 0.2),
                    TrajectoryPoint(0.8, 0.25, 0.4),
                )
            ),
        ),
    )


def _entry(tmp_path, sample: CharacterSample) -> DatasetEntry:
    root = tmp_path / "dataset"
    path = Path(sample.writer_id) / f"{sample.label}.json"
    save_sample(sample, root / path, load_config())
    return DatasetEntry(path, sample.writer_id, sample.label, sample.num_strokes, root)


def test_model_output_width_tracks_ordered_class_labels() -> None:
    model = build_mobilenet_v3_small(("A", "0", "Z"), pretrained_backbone=False)

    assert model(torch.zeros((2, 3, 64, 64))).shape == (2, 3)


def test_model_rejects_empty_or_repeated_class_labels() -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_mobilenet_v3_small((), pretrained_backbone=False)
    with pytest.raises(ValueError, match="unique"):
        build_mobilenet_v3_small(("A", "A"), pretrained_backbone=False)


def test_trajectory_dataset_returns_imagenet_normalized_chw_rgb_tensor(tmp_path) -> None:
    entry = _entry(tmp_path, _sample("0", "W01"))
    render_config = RenderConfig(image_size=32)
    dataset = TrajectoryDataset((entry,), ("0",), augment=False, render_config=render_config)

    image, label_index = dataset[0]
    rendered = render_trajectory_image(_sample("0", "W01"), render_config)
    expected = torch.from_numpy(rendered.copy()).permute(2, 0, 1).float() / 255.0
    expected = (expected - torch.tensor((0.485, 0.456, 0.406))[:, None, None]) / torch.tensor(
        (0.229, 0.224, 0.225)
    )[:, None, None]

    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    assert torch.equal(image, expected)
    assert label_index == 0


def test_trajectory_dataset_augments_only_when_enabled_and_repeats_by_seed(tmp_path) -> None:
    entry = _entry(tmp_path, _sample("0", "W01"))
    config = AugmentConfig(
        max_rotation_deg=35.0,
        scale_range=(1.0, 1.0),
        max_shift_ratio=0.0,
        point_jitter_std=0.0,
    )
    train_a = TrajectoryDataset((entry,), ("0",), augment=True, augment_config=config, seed=17)
    train_b = TrajectoryDataset((entry,), ("0",), augment=True, augment_config=config, seed=17)
    val = TrajectoryDataset((entry,), ("0",), augment=False, augment_config=config, seed=17)
    plain = TrajectoryDataset((entry,), ("0",), augment=False, seed=17)

    train_image, _ = train_a[0]
    same_seed_image, _ = train_b[0]
    val_image, _ = val[0]
    plain_image, _ = plain[0]

    assert torch.equal(train_image, same_seed_image)
    assert not torch.equal(train_image, plain_image)
    assert torch.equal(val_image, plain_image)
    train_a.set_epoch(1)
    assert not torch.equal(train_a[0][0], train_image)


def test_training_cli_saves_checkpoint_history_and_cpu_recognizer(tmp_path, capsys) -> None:
    entries = [
        _entry(tmp_path, _sample(label, f"W{writer:02d}"))
        for writer in range(3)
        for label in ("0", "1", "2", "3")
    ]
    split = create_writer_independent_split(entries, seed=9)
    split = replace(
        split,
        test=tuple(
            replace(entry, path=Path("unused-test-data") / entry.path) for entry in split.test
        ),
    )
    manifest = tmp_path / "split.json"
    checkpoint = tmp_path / "model.pt"
    history_path = tmp_path / "history.json"
    save_split_manifest(split, manifest)

    result = train_main(
        [
            "--manifest",
            str(manifest),
            "--checkpoint",
            str(checkpoint),
            "--history",
            str(history_path),
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--seed",
            "9",
            "--no-pretrained-backbone",
        ]
    )

    assert result == 0
    assert "Val macro-F1:" in capsys.readouterr().out
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["class_labels"] == ["0", "1", "2", "3"]
    assert 0.0 <= saved["val_macro_f1"] <= 1.0
    assert 0.0 <= saved["val_top1_acc"] <= 1.0
    assert 0.0 <= saved["val_top3_acc"] <= 1.0
    history = json.loads(history_path.read_text(encoding="utf-8"))["history"]
    assert len(history) == 2
    assert {
        "train_loss",
        "train_accuracy",
        "train_macro_f1",
        "val_loss",
        "val_accuracy",
        "val_macro_f1",
        "val_top3_accuracy",
    } <= set(history[0])
    assert saved["val_macro_f1"] == pytest.approx(max(epoch["val_macro_f1"] for epoch in history))

    from airwriting.recognition.mobilenet import MobileNetV3Recognizer

    assert ExportedMobileNetV3Recognizer is MobileNetV3Recognizer
    recognizer = MobileNetV3Recognizer(str(checkpoint))
    sample = _sample("0", "query")
    assert isinstance(recognizer, Recognizer)
    assert recognizer.class_labels == tuple(saved["class_labels"])
    assert next(recognizer.model.parameters()).device.type == "cpu"
    assert not recognizer.model.training
    predictions = recognizer.predict_top_k(sample, k=3)
    confidences = [prediction.confidence for prediction in predictions]
    assert confidences == sorted(confidences, reverse=True)
    assert len(predictions) == 3
    assert len({prediction.label for prediction in predictions}) == 3
    assert all(0.0 <= prediction.confidence <= 100.0 for prediction in predictions)
    assert 0.0 < sum(prediction.confidence for prediction in predictions) <= 100.0


def test_training_module_cli_exposes_arguments() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "airwriting.recognition.train_mobilenet", "--help"],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path.cwd() / "src")},
    )

    assert completed.returncode == 0, completed.stderr
    assert "--manifest" in completed.stdout
    assert "--checkpoint" in completed.stdout
    assert "--no-pretrained-backbone" in completed.stdout


def test_training_rejects_writer_leakage_in_direct_dataset_split(tmp_path) -> None:
    entries = [_entry(tmp_path, _sample("0", f"W{writer:02d}")) for writer in range(3)]
    split = create_writer_independent_split(entries, seed=9)
    leaking_val_entry = replace(split.val[0], writer_id=split.train[0].writer_id)
    leaking_split = replace(split, val=(leaking_val_entry, *split.val[1:]))

    with pytest.raises(ValueError, match="writer leakage"):
        train_mobilenet(
            leaking_split,
            tmp_path / "model.pt",
            pretrained_backbone=False,
        )


def test_render_emnist_glyph_like_trajectory_is_deterministic_and_colored() -> None:
    import numpy as np

    from airwriting.recognition.train_emnist import _render_emnist_glyph_like_trajectory

    glyph = np.zeros((28, 28), dtype=np.uint8)
    glyph[6:22, 6:10] = 255
    glyph[12:16, 6:22] = 255
    glyph[6:22, 18:22] = 255

    render_cfg = RenderConfig()
    img_a = _render_emnist_glyph_like_trajectory(
        glyph, np.random.default_rng(123), render_cfg, augment=True
    )
    img_b = _render_emnist_glyph_like_trajectory(
        glyph, np.random.default_rng(123), render_cfg, augment=True
    )

    assert img_a.shape == (128, 128, 3)
    assert img_a.dtype == np.uint8
    assert np.array_equal(img_a, img_b)
    assert int(img_a.max()) > 128


def test_default_mobilenet_checkpoint_path_is_cwd_independent_and_restores_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from airwriting.recognition.factory import DEFAULT_MOBILENET_CHECKPOINT, create_recognizer

    assert DEFAULT_MOBILENET_CHECKPOINT.is_absolute()
    assert DEFAULT_MOBILENET_CHECKPOINT.exists()

    prev_threads = torch.get_num_threads()
    monkeypatch.chdir(tmp_path)
    recognizer = create_recognizer(load_config())
    preds = recognizer.predict_top_k(_sample("0", "cwd_test"), k=3)
    assert len(preds) == 3
    assert torch.get_num_threads() == prev_threads


def test_augment_trajectory_for_training_is_deterministic_and_valid() -> None:
    import numpy as np

    from airwriting.core.trajectory import validate_sample
    from airwriting.recognition.train_emnist import _augment_trajectory_for_training

    sample = _sample("H", "W01")
    cfg = AugmentConfig()
    out_a = _augment_trajectory_for_training(sample, np.random.default_rng(77), cfg)
    out_b = _augment_trajectory_for_training(sample, np.random.default_rng(77), cfg)

    assert out_a == out_b
    validate_sample(out_a)
    for stroke in out_a.strokes:
        for pt in stroke.points:
            assert 0.0 <= pt.x <= 1.0
            assert 0.0 <= pt.y <= 1.0


def test_sample_balanced_emnist_includes_mapped_lowercase_with_balanced_counts() -> None:
    import numpy as np

    from airwriting.recognition.train_emnist import (
        _DISTINCT_LOWERCASE_TO_UPPER,
        _sample_balanced_emnist,
        _sample_lowercase_emnist,
    )

    # Create synthetic dataset with 62 EMNIST classes (20 samples per class)
    per_cls = 20
    imgs = np.zeros((62 * per_cls, 28, 28), dtype=np.uint8)
    targets = np.repeat(np.arange(62, dtype=np.int64), per_cls)
    for cls_idx in range(62):
        imgs[cls_idx * per_cls : (cls_idx + 1) * per_cls] = cls_idx

    class _FakeEMNIST:
        def __init__(self, data, targets) -> None:
            self.data = data
            self.targets = targets

    fake = _FakeEMNIST(imgs, targets)
    sampled_imgs, sampled_targets = _sample_balanced_emnist(
        fake, max_per_class=10, seed=42, include_lowercase=True
    )
    assert len(sampled_imgs) == 36 * 10
    for cls_idx in range(36):
        assert int((sampled_targets == cls_idx).sum()) == 10

    # Verify 'H' (index 17) received 50% uppercase (pixel value 17) and 50% lowercase 'h' (43)
    h_imgs = sampled_imgs[sampled_targets == 17]
    h_vals = set(int(img[0, 0]) for img in h_imgs)
    assert h_vals == {17, 43}

    # Verify excluded digit-colliding lowercase classes (g=42, i=44, l=47, o=50, q=52) are absent
    all_pixel_vals = set(int(img[0, 0]) for img in sampled_imgs)
    assert all_pixel_vals.isdisjoint({42, 44, 47, 50, 52})

    # Verify _sample_lowercase_emnist extracts all 21 mapped lowercase classes mapped to 10..35
    lower_imgs, lower_targets = _sample_lowercase_emnist(fake, max_per_class=5, seed=42)
    assert len(lower_imgs) == 21 * 5
    assert set(lower_targets.tolist()) == set(_DISTINCT_LOWERCASE_TO_UPPER.values()) | {
        12,
        19,
        20,
        25,
        28,
        30,
        31,
        32,
        33,
        34,
        35,
    }
