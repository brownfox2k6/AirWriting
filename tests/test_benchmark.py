"""Behavioral tests for fair, manifest-based recognizer benchmarking."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from airwriting.config import load_config
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint, save_sample
from airwriting.recognition import benchmark
from airwriting.recognition.base import Prediction
from airwriting.recognition.benchmark import (
    render_benchmark_markdown,
    run_benchmark,
    save_benchmark_json,
    save_benchmark_markdown,
)
from airwriting.recognition.dataset import DatasetEntry, DatasetSplit, save_split_manifest


def _sample(label: str, writer_id: str) -> CharacterSample:
    config = load_config()
    strokes: list[Stroke] = []
    timestamp = 0.0
    for stroke_index in range(config.characters.expected_strokes(label)):
        strokes.append(
            Stroke(
                points=(
                    TrajectoryPoint(0.2, 0.2 + stroke_index * 0.1, timestamp),
                    TrajectoryPoint(0.8, 0.8 - stroke_index * 0.1, timestamp + 0.1),
                )
            )
        )
        timestamp += 0.2
    return CharacterSample(
        label=label,
        writer_id=writer_id,
        mechanism="M3_spacebar",
        roi_size=(640, 480),
        strokes=tuple(strokes),
    )


def _manifest(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    groups: dict[str, list[DatasetEntry]] = {"train": [], "val": [], "test": []}
    for split_name, writer_id, labels in (
        ("train", "TRAIN", ("2",)),
        ("val", "VAL", ("A",)),
        ("test", "TEST", ("2", "A", "0")),
    ):
        for label in labels:
            relative = Path(writer_id) / f"{label}.json"
            save_sample(_sample(label, writer_id), root / relative)
            groups[split_name].append(
                DatasetEntry(
                    path=relative,
                    writer_id=writer_id,
                    label=label,
                    num_strokes=len(_sample(label, writer_id).strokes),
                    dataset_root=root,
                )
            )
    split = DatasetSplit(
        train=tuple(groups["train"]),
        val=tuple(groups["val"]),
        test=tuple(groups["test"]),
        seed=19,
        val_ratio=0.2,
        test_ratio=0.2,
    )
    path = tmp_path / "split.json"
    save_split_manifest(split, path)
    return path


class _StubRecognizer:
    def __init__(self) -> None:
        self.test_writers: list[str] = []
        self.warmup_writers: list[str] = []

    def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
        if sample.writer_id == "TEST":
            self.test_writers.append(sample.writer_id)
        else:
            self.warmup_writers.append(sample.writer_id)
        ranked = {
            "2": ("0", "A", "2"),
            "A": ("B", "A", "0"),
            "0": ("0", "A", "B"),
        }[sample.label]
        return [
            Prediction(label=label, confidence=90.0 - index)
            for index, label in enumerate(ranked[:k])
        ]


def test_run_benchmark_scores_same_test_samples_and_exposes_subset_misses(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    dollar_p = _StubRecognizer()
    mobilenet = _StubRecognizer()

    result = run_benchmark(
        manifest,
        config=load_config(),
        recognizers={"dollar_p": dollar_p, "mobilenet_v3": mobilenet},
        warmup_runs=1,
    )

    for recognizer in (dollar_p, mobilenet):
        assert recognizer.test_writers == ["TEST", "TEST", "TEST"]
        assert recognizer.warmup_writers == ["TRAIN"]
    model = result.models["dollar_p"]
    assert model.full.sample_count == 3
    assert model.full.top1_accuracy == 1 / 3
    assert model.full.top3_accuracy == 1.0
    assert model.full.macro_precision == pytest.approx(0.5 / 36)
    assert model.full.macro_recall == pytest.approx(1 / 36)
    assert model.full.macro_f1 == pytest.approx((2 / 3) / 36)
    assert len(model.full.confusion.true_labels) == 36
    assert len(model.full.confusion.predicted_labels) == 36
    assert len(model.full.confusion.counts) == 36
    assert sum(map(sum, model.full.confusion.counts)) == 3
    assert model.subset.sample_count == 2
    assert model.subset.top1_accuracy == 0.0
    assert model.subset.top3_accuracy == 1.0
    assert len(model.subset.confusion.true_labels) == 16
    assert len(model.subset.confusion.predicted_labels) == 36
    assert sum(map(sum, model.subset.confusion.counts)) == 2
    assert model.subset.confusion_pairs[0].true_label == "2"
    assert model.subset.confusion_pairs[0].predicted_label == "0"
    assert model.full.macro_f1 < 1.0  # Unsupported configured classes are not perfect scores.
    assert model.full.latency.mean_ms > 0.0
    assert model.full.latency.p95_ms > 0.0
    assert model.full.latency.measured_samples == 3


def test_benchmark_reports_are_machine_readable_and_deterministically_ordered(
    tmp_path: Path,
) -> None:
    result = run_benchmark(
        _manifest(tmp_path),
        config=load_config(),
        recognizers={"dollar_p": _StubRecognizer(), "mobilenet_v3": _StubRecognizer()},
    )

    json_path = save_benchmark_json(result, tmp_path / "reports" / "benchmark.json")
    markdown_path = save_benchmark_markdown(result, tmp_path / "reports" / "benchmark.md")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")

    assert data["schema_version"] == 1
    assert data["manifest"]["sha256"] == result.manifest.sha256
    assert data["model_ids"] == ["dollar_p", "mobilenet_v3"]
    assert data["models"]["dollar_p"]["full"]["confusion"]["counts"] == [
        list(row) for row in result.models["dollar_p"].full.confusion.counts
    ]
    assert data["models"]["dollar_p"]["subset"]["confusion"]["predicted_labels"] == list(
        result.class_labels
    )
    assert data["models"]["dollar_p"]["subset"]["confusion_pairs"][0]["predicted_label"] == "0"
    assert render_benchmark_markdown(result) == markdown
    assert "Predictions outside that subset count as errors" in markdown
    assert "Missing-support labels (scored as zero" in markdown


def test_factory_builds_models_independently_and_uses_train_plus_val_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    checkpoint = tmp_path / "trained.pt"
    checkpoint.write_bytes(b"synthetic checkpoint identity")
    calls: list[tuple[str, tuple[str, ...] | None]] = []

    def fake_factory(config, *, checkpoint_path=None, templates=None):
        model_id = config.recognition.active_model
        labels = None if templates is None else tuple(sample.writer_id for sample in templates)
        calls.append((model_id, labels))
        if model_id == "dollar_p":
            assert labels == ("TRAIN", "VAL")
        else:
            assert checkpoint_path == checkpoint
        return _StubRecognizer()

    monkeypatch.setattr(benchmark, "create_recognizer", fake_factory)
    result = run_benchmark(
        manifest,
        config=load_config(),
        mobilenet_checkpoint_path=checkpoint,
        dollar_p_template_source="train_val",
        warmup_runs=0,
    )

    assert calls == [("dollar_p", ("TRAIN", "VAL")), ("mobilenet_v3", None)]
    assert result.dollar_p_template_source == "train_val"
    assert result.dollar_p_template_count == 2
    assert result.models["mobilenet_v3"].checkpoint is not None
    assert result.models["mobilenet_v3"].checkpoint.sha256


def test_benchmark_rejects_empty_or_invalid_evaluation_inputs(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    recognizers = {"dollar_p": _StubRecognizer(), "mobilenet_v3": _StubRecognizer()}

    with pytest.raises(ValueError, match="No Test samples match"):
        run_benchmark(
            manifest,
            config=replace(
                load_config(),
                experiment=replace(load_config().experiment, evaluation_characters=("X",)),
            ),
            recognizers=recognizers,
        )

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid split manifest JSON"):
        run_benchmark(malformed, recognizers=recognizers)


def test_benchmark_rejects_prediction_labels_outside_configured_classes(tmp_path: Path) -> None:
    class InvalidRecognizer:
        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            return [Prediction("?", 90.0)]

    with pytest.raises(ValueError, match="outside configured classes"):
        run_benchmark(
            _manifest(tmp_path),
            recognizers={"dollar_p": InvalidRecognizer(), "mobilenet_v3": _StubRecognizer()},
            warmup_runs=0,
        )


def test_benchmark_rejects_manifest_stroke_count_mismatch(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["splits"]["test"]["entries"][0]["num_strokes"] += 1
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="stroke count does not match"):
        run_benchmark(
            manifest_path,
            recognizers={"dollar_p": _StubRecognizer(), "mobilenet_v3": _StubRecognizer()},
        )
