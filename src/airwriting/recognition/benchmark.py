"""Fair, manifest-based evaluation of the configured $P and MobileNet recognizers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

from airwriting.config import AppConfig, load_config
from airwriting.core.trajectory import CharacterSample, load_sample
from airwriting.recognition.base import Prediction, Recognizer
from airwriting.recognition.dataset import DatasetEntry, DatasetSplit, load_split_manifest
from airwriting.recognition.factory import DEFAULT_MOBILENET_CHECKPOINT, create_recognizer

MODEL_IDS = ("dollar_p", "mobilenet_v3")
DEFAULT_WARMUP_RUNS = 1
DEFAULT_CONFUSION_PAIR_LIMIT = 10
_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ClassMetrics:
    label: str
    support: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class ConfusionPair:
    true_label: str
    predicted_label: str
    count: int


@dataclass(frozen=True)
class ConfusionMatrix:
    """Counts indexed as ``counts[true_labels][predicted_labels]``."""

    true_labels: tuple[str, ...]
    predicted_labels: tuple[str, ...]
    counts: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class LatencySummary:
    mean_ms: float
    p95_ms: float
    measured_samples: int
    warmup_runs: int
    warmup_source: str
    p95_method: str = "linear interpolation at rank (n - 1) * 0.95"


@dataclass(frozen=True)
class MetricReport:
    sample_count: int
    top1_accuracy: float
    top3_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    class_metrics: tuple[ClassMetrics, ...]
    missing_support_labels: tuple[str, ...]
    confusion: ConfusionMatrix
    confusion_pairs: tuple[ConfusionPair, ...]
    latency: LatencySummary


@dataclass(frozen=True)
class CheckpointIdentity:
    path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class ModelBenchmark:
    model_id: str
    checkpoint: CheckpointIdentity | None
    full: MetricReport
    subset: MetricReport


@dataclass(frozen=True)
class ManifestIdentity:
    file_name: str
    sha256: str
    schema_version: int
    seed: int
    train_samples: int
    val_samples: int
    test_samples: int


@dataclass(frozen=True)
class BenchmarkResult:
    schema_version: int
    manifest: ManifestIdentity
    model_ids: tuple[str, ...]
    class_labels: tuple[str, ...]
    evaluation_characters: tuple[str, ...]
    evaluation_config: dict[str, object]
    dollar_p_template_source: str | None
    dollar_p_template_count: int | None
    models: dict[str, ModelBenchmark]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_entry(entry: DatasetEntry, config: AppConfig) -> CharacterSample:
    if entry.dataset_root is None:
        raise ValueError(f"Dataset entry has no dataset_root: {entry.path}")
    root = entry.dataset_root.resolve()
    sample_path = (root / entry.path).resolve()
    if not sample_path.is_relative_to(root):
        raise ValueError(f"Dataset entry escapes dataset_root: {entry.path}")
    sample = load_sample(sample_path, config=config)
    if sample.writer_id != entry.writer_id or sample.label != entry.label:
        raise ValueError(f"Dataset metadata does not match sample file: {entry.path}")
    if sample.num_strokes != entry.num_strokes:
        raise ValueError(f"Dataset stroke count does not match sample file: {entry.path}")
    if sample.label not in config.characters.all_labels:
        raise ValueError(f"Sample label is not configured: {sample.label!r}")
    return sample


def _build_recognizers(
    split: DatasetSplit,
    config: AppConfig,
    checkpoint_path: Path | str | None,
    template_source: Literal["train", "train_val"],
) -> tuple[dict[str, Recognizer], int]:
    template_entries: Sequence[DatasetEntry]
    if template_source == "train":
        template_entries = split.train
    elif template_source == "train_val":
        template_entries = (*split.train, *split.val)
    else:
        raise ValueError("dollar_p_template_source must be 'train' or 'train_val'")
    test_paths = {entry.path.as_posix() for entry in split.test}
    if any(entry.path.as_posix() in test_paths for entry in template_entries):
        raise ValueError("DollarP templates must not include Test entries")
    templates = [_load_entry(entry, config) for entry in template_entries]
    dollar_config = replace(
        config,
        recognition=replace(config.recognition, active_model="dollar_p"),
    )
    mobilenet_config = replace(
        config,
        recognition=replace(config.recognition, active_model="mobilenet_v3"),
    )
    return (
        {
            "dollar_p": create_recognizer(dollar_config, templates=templates),
            "mobilenet_v3": create_recognizer(
                mobilenet_config,
                checkpoint_path=(
                    checkpoint_path if checkpoint_path is not None else DEFAULT_MOBILENET_CHECKPOINT
                ),
            ),
        },
        len(templates),
    )


def _validate_predictions(
    predictions: list[Prediction], class_labels: tuple[str, ...], sample: CharacterSample
) -> tuple[str, ...]:
    if not predictions:
        raise ValueError(f"Recognizer returned no predictions for sample {sample.writer_id!r}")
    if any(not isinstance(prediction, Prediction) for prediction in predictions):
        raise TypeError("Recognizer must return Prediction objects")
    labels = tuple(prediction.label for prediction in predictions)
    if len(labels) > 3:
        raise ValueError("Recognizer returned more than three predictions for k=3")
    if len(labels) != len(set(labels)):
        raise ValueError("Recognizer returned duplicate labels")
    confidences = [prediction.confidence for prediction in predictions]
    if confidences != sorted(confidences, reverse=True):
        raise ValueError("Recognizer predictions must be sorted by descending confidence")
    unknown = set(labels) - set(class_labels)
    if unknown:
        raise ValueError(
            f"Recognizer returned labels outside configured classes: {sorted(unknown)}"
        )
    return labels


def _percentile_95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot compute latency for an empty evaluation")
    rank = (len(ordered) - 1) * 0.95
    lower = math.floor(rank)
    upper = math.ceil(rank)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _metric_report(
    *,
    class_labels: tuple[str, ...],
    evaluation_labels: tuple[str, ...],
    samples: Sequence[CharacterSample],
    predictions: Sequence[tuple[str, ...]],
    latencies_ms: Sequence[float],
    warmup_runs: int,
    warmup_source: str,
    confusion_pair_limit: int,
) -> MetricReport:
    selected = [
        index for index, sample in enumerate(samples) if sample.label in set(evaluation_labels)
    ]
    if not selected:
        raise ValueError("No Test samples match the configured evaluation characters")
    labels = evaluation_labels
    label_index = {label: index for index, label in enumerate(class_labels)}
    predicted_indices = {label: index for index, label in enumerate(class_labels)}
    matrix = [[0 for _ in class_labels] for _ in labels]
    top1_correct = 0
    top3_correct = 0
    for result_index in selected:
        sample = samples[result_index]
        ranked = predictions[result_index]
        predicted = ranked[0]
        matrix[labels.index(sample.label)][predicted_indices[predicted]] += 1
        top1_correct += predicted == sample.label
        top3_correct += sample.label in ranked[:3]

    class_metrics: list[ClassMetrics] = []
    missing_support: list[str] = []
    f1_scores: list[float] = []
    precision_scores: list[float] = []
    recall_scores: list[float] = []
    row_index = {label: index for index, label in enumerate(labels)}
    for label in labels:
        row = matrix[row_index[label]]
        support = sum(row)
        column = sum(matrix[row_idx][label_index[label]] for row_idx in range(len(labels)))
        true_positive = matrix[row_index[label]][label_index[label]]
        precision = true_positive / column if column else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        if support == 0:
            missing_support.append(label)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)
        class_metrics.append(ClassMetrics(label, support, precision, recall, f1))

    pairs = [
        ConfusionPair(true_label, predicted_label, matrix[row][column])
        for row, true_label in enumerate(labels)
        for column, predicted_label in enumerate(class_labels)
        if true_label != predicted_label and matrix[row][column] > 0
    ]
    pairs.sort(
        key=lambda pair: (
            -pair.count,
            row_index[pair.true_label],
            predicted_indices[pair.predicted_label],
        )
    )
    selected_latencies = [latencies_ms[index] for index in selected]
    matrix_result = ConfusionMatrix(
        true_labels=labels,
        predicted_labels=class_labels,
        counts=tuple(tuple(row) for row in matrix),
    )
    return MetricReport(
        sample_count=len(selected),
        top1_accuracy=top1_correct / len(selected),
        top3_accuracy=top3_correct / len(selected),
        macro_precision=statistics.fmean(precision_scores),
        macro_recall=statistics.fmean(recall_scores),
        macro_f1=statistics.fmean(f1_scores),
        class_metrics=tuple(class_metrics),
        missing_support_labels=tuple(missing_support),
        confusion=matrix_result,
        confusion_pairs=tuple(pairs[:confusion_pair_limit]),
        latency=LatencySummary(
            mean_ms=statistics.fmean(selected_latencies),
            p95_ms=_percentile_95(selected_latencies),
            measured_samples=len(selected_latencies),
            warmup_runs=warmup_runs,
            warmup_source=warmup_source,
        ),
    )


def _benchmark_model(
    *,
    model_id: str,
    recognizer: Recognizer,
    warmup_sample: CharacterSample,
    warmup_source: str,
    warmup_runs: int,
    samples: tuple[CharacterSample, ...],
    class_labels: tuple[str, ...],
    evaluation_labels: tuple[str, ...],
    confusion_pair_limit: int,
) -> ModelBenchmark:
    for _ in range(warmup_runs):
        _validate_predictions(
            recognizer.predict_top_k(warmup_sample, k=3), class_labels, warmup_sample
        )

    predictions: list[tuple[str, ...]] = []
    latencies_ms: list[float] = []
    for sample in samples:
        start_ns = time.perf_counter_ns()
        ranked = recognizer.predict_top_k(sample, k=3)
        elapsed_ns = time.perf_counter_ns() - start_ns
        predictions.append(_validate_predictions(ranked, class_labels, sample))
        latencies_ms.append(max(elapsed_ns, 1) / 1_000_000.0)

    full = _metric_report(
        class_labels=class_labels,
        evaluation_labels=class_labels,
        samples=samples,
        predictions=predictions,
        latencies_ms=latencies_ms,
        warmup_runs=warmup_runs,
        warmup_source=warmup_source,
        confusion_pair_limit=confusion_pair_limit,
    )
    subset = _metric_report(
        class_labels=class_labels,
        evaluation_labels=evaluation_labels,
        samples=samples,
        predictions=predictions,
        latencies_ms=latencies_ms,
        warmup_runs=warmup_runs,
        warmup_source=warmup_source,
        confusion_pair_limit=confusion_pair_limit,
    )
    return ModelBenchmark(model_id, None, full, subset)


def run_benchmark(
    manifest_path: Path | str,
    *,
    config: AppConfig | None = None,
    recognizers: Mapping[str, Recognizer] | None = None,
    mobilenet_checkpoint_path: Path | str | None = None,
    dollar_p_template_source: Literal["train", "train_val"] = "train",
    warmup_runs: int = DEFAULT_WARMUP_RUNS,
    confusion_pair_limit: int = DEFAULT_CONFUSION_PAIR_LIMIT,
) -> BenchmarkResult:
    """Benchmark both recognizers on each manifest Test entry exactly once.

    Warm-up calls reuse the first Train sample and are excluded from metrics and timing. The
    per-sample timer surrounds ``predict_top_k`` only; manifest/sample loading and report output
    are outside the timed region. A Test sample is never used to construct a DollarP template.
    """
    if isinstance(warmup_runs, bool) or not isinstance(warmup_runs, int) or warmup_runs < 0:
        raise ValueError("warmup_runs must be a non-negative integer")
    if (
        isinstance(confusion_pair_limit, bool)
        or not isinstance(confusion_pair_limit, int)
        or confusion_pair_limit < 0
    ):
        raise ValueError("confusion_pair_limit must be a non-negative integer")
    selected_config = config if config is not None else load_config()
    manifest_file = Path(manifest_path)
    split = load_split_manifest(manifest_file)
    manifest_hash = _sha256_file(manifest_file)
    class_labels = selected_config.characters.all_labels
    evaluation_labels = selected_config.experiment.evaluation_characters
    if not split.test:
        raise ValueError("The Test split must contain at least one sample")
    for entry in split.test:
        if entry.label not in class_labels:
            raise ValueError(f"Test sample label is not configured: {entry.label!r}")

    samples = tuple(_load_entry(entry, selected_config) for entry in split.test)
    if recognizers is None:
        model_map, template_count = _build_recognizers(
            split, selected_config, mobilenet_checkpoint_path, dollar_p_template_source
        )
        template_source: str | None = dollar_p_template_source
    else:
        if set(recognizers) != set(MODEL_IDS):
            raise ValueError(f"recognizers must contain exactly {MODEL_IDS}")
        model_map = dict(recognizers)
        template_count = None
        template_source = None

    if set(model_map) != set(MODEL_IDS):
        raise ValueError(f"benchmark requires exactly these model identifiers: {MODEL_IDS}")
    if mobilenet_checkpoint_path is not None:
        checkpoint_file = Path(mobilenet_checkpoint_path).resolve()
        checkpoint_identity = CheckpointIdentity(
            path=str(checkpoint_file),
            sha256=_sha256_file(checkpoint_file),
            size_bytes=checkpoint_file.stat().st_size,
        )
    elif recognizers is None:
        checkpoint_file = DEFAULT_MOBILENET_CHECKPOINT.resolve()
        checkpoint_identity = CheckpointIdentity(
            path=str(checkpoint_file),
            sha256=_sha256_file(checkpoint_file),
            size_bytes=checkpoint_file.stat().st_size,
        )
    else:
        checkpoint_identity = None

    warmup_sample = _load_entry(split.train[0], selected_config)
    warmup_source = split.train[0].path.as_posix()
    model_results: dict[str, ModelBenchmark] = {}
    for model_id in MODEL_IDS:
        model_results[model_id] = _benchmark_model(
            model_id=model_id,
            recognizer=model_map[model_id],
            warmup_sample=warmup_sample,
            warmup_source=warmup_source,
            warmup_runs=warmup_runs,
            samples=samples,
            class_labels=class_labels,
            evaluation_labels=evaluation_labels,
            confusion_pair_limit=confusion_pair_limit,
        )
        model_results[model_id] = replace(
            model_results[model_id],
            checkpoint=checkpoint_identity if model_id == "mobilenet_v3" else None,
        )

    return BenchmarkResult(
        schema_version=_SCHEMA_VERSION,
        manifest=ManifestIdentity(
            file_name=manifest_file.name,
            sha256=manifest_hash,
            schema_version=2,
            seed=split.seed,
            train_samples=len(split.train),
            val_samples=len(split.val),
            test_samples=len(split.test),
        ),
        model_ids=MODEL_IDS,
        class_labels=class_labels,
        evaluation_characters=evaluation_labels,
        evaluation_config={
            "full_class_count": len(class_labels),
            "subset_class_count": len(evaluation_labels),
            "top_k": 3,
            "latency_device": "cpu",
            "latency_scope": "Recognizer.predict_top_k; excludes loading and report I/O",
            "subset_out_of_subset_predictions": "count as incorrect; retained in confusion columns",
            "macro_zero_division": 0.0,
            "macro_includes_all_configured_labels": True,
            "warmup_policy": "repeat first Train sample; exclude calls from scores and latency",
            "p95_method": "linear interpolation at rank (n - 1) * 0.95",
        },
        dollar_p_template_source=template_source,
        dollar_p_template_count=template_count,
        models=model_results,
    )


def benchmark_to_dict(result: BenchmarkResult) -> dict[str, object]:
    """Convert a result into the versioned, JSON-compatible report schema."""
    return asdict(result)


def save_benchmark_json(result: BenchmarkResult, path: Path | str) -> Path:
    """Write the complete machine-readable report, including labeled confusion matrices."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(benchmark_to_dict(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def render_benchmark_markdown(result: BenchmarkResult) -> str:
    """Render a compact human-readable comparison with full and subset confusion pairs."""
    lines = [
        "# Recognition Benchmark",
        "",
        f"- Schema version: `{result.schema_version}`",
        f"- Manifest: `{result.manifest.file_name}` (SHA-256 `{result.manifest.sha256}`)",
        f"- Split seed: `{result.manifest.seed}`",
        f"- DollarP templates: `{result.dollar_p_template_source or 'injected recognizer'}`",
        "",
        (
            "| Model | Scope | Samples | Top-1 | Top-3 | Macro Precision | Macro Recall | "
            "Macro-F1 | Mean ms | P95 ms |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in result.model_ids:
        model = result.models[model_id]
        for scope, metrics in (("All classes", model.full), ("Evaluation subset", model.subset)):
            lines.append(
                f"| {model_id} | {scope} | {metrics.sample_count} | "
                f"{metrics.top1_accuracy * 100:.2f}% | {metrics.top3_accuracy * 100:.2f}% | "
                f"{metrics.macro_precision * 100:.2f}% | {metrics.macro_recall * 100:.2f}% | "
                f"{metrics.macro_f1 * 100:.2f}% | {metrics.latency.mean_ms:.3f} | "
                f"{metrics.latency.p95_ms:.3f} |"
            )
    for model_id in result.model_ids:
        model = result.models[model_id]
        lines.extend(("", f"## {model_id} confusion pairs", "", "### All classes", ""))
        if model.full.confusion_pairs:
            lines.extend(
                f"- {pair.true_label} → {pair.predicted_label}: {pair.count}"
                for pair in model.full.confusion_pairs
            )
        else:
            lines.append("- No misclassifications")
        lines.extend(("", "### Evaluation subset", ""))
        if model.subset.confusion_pairs:
            lines.extend(
                f"- {pair.true_label} → {pair.predicted_label}: {pair.count}"
                for pair in model.subset.confusion_pairs
            )
        else:
            lines.append("- No misclassifications")
        lines.extend(
            (
                "",
                f"Missing-support labels (scored as zero in macro metrics): "
                f"{', '.join(model.full.missing_support_labels) or 'none'}.",
            )
        )
    lines.extend(
        (
            "",
            "Subset scores include only samples whose true label is in the configured subset. "
            "Predictions outside that subset count as errors and remain visible as columns in "
            "the subset confusion matrix.",
            "",
        )
    )
    return "\n".join(lines)


def save_benchmark_markdown(result: BenchmarkResult, path: Path | str) -> Path:
    """Write the human-readable comparison report."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_benchmark_markdown(result), encoding="utf-8")
    return destination


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare $P and MobileNetV3 on a split manifest.")
    parser.add_argument("--manifest", type=Path, required=True, help="Dataset split manifest")
    parser.add_argument(
        "--mobilenet-checkpoint",
        type=Path,
        default=DEFAULT_MOBILENET_CHECKPOINT,
        help="Trained MobileNetV3 checkpoint",
    )
    parser.add_argument(
        "--dollar-p-template-source",
        choices=("train", "train_val"),
        default="train",
        help="Split entries used as $P templates; Test is never used",
    )
    parser.add_argument("--json-output", type=Path, default=Path("benchmark.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("benchmark.md"))
    parser.add_argument("--warmup-runs", type=int, default=DEFAULT_WARMUP_RUNS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = run_benchmark(
            args.manifest,
            mobilenet_checkpoint_path=args.mobilenet_checkpoint,
            dollar_p_template_source=args.dollar_p_template_source,
            warmup_runs=args.warmup_runs,
        )
        save_benchmark_json(result, args.json_output)
        save_benchmark_markdown(result, args.markdown_output)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 2
    print(f"JSON report: {args.json_output}")
    print(f"Markdown report: {args.markdown_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
