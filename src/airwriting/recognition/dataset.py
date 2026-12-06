"""Dataset validation, writer-independent splitting, and manifest helpers."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from airwriting.config import AppConfig
from airwriting.core.trajectory import TrajectoryValidationError, load_sample, validate_sample


@dataclass(frozen=True)
class DatasetEntry:
    """A validated sample's relative path and metadata needed by dataset pipelines."""

    path: Path
    writer_id: str
    label: str
    num_strokes: int
    dataset_root: Path | None = None


@dataclass(frozen=True)
class InvalidDatasetFile:
    """A dataset file that could not be loaded or validated."""

    path: Path
    reason: str


class DatasetManifestError(ValueError):
    """Raised when a split manifest is malformed or internally inconsistent."""


@dataclass(frozen=True)
class ClassStatistics:
    """Sample and stroke-count distribution for one configured character label."""

    sample_count: int
    stroke_distribution: dict[int, int]


@dataclass(frozen=True)
class DatasetScanReport:
    """Deterministically ordered results from scanning a dataset directory."""

    data_dir: Path
    valid_entries: tuple[DatasetEntry, ...]
    invalid_files: tuple[InvalidDatasetFile, ...]
    class_statistics: dict[str, ClassStatistics]
    missing_classes: tuple[str, ...]

    @property
    def sample_count(self) -> int:
        """Number of valid samples discovered."""
        return len(self.valid_entries)


@dataclass(frozen=True)
class DatasetSplit:
    """Writer-independent, ordered Train/Val/Test assignment and its parameters."""

    train: tuple[DatasetEntry, ...]
    val: tuple[DatasetEntry, ...]
    test: tuple[DatasetEntry, ...]
    seed: int
    val_ratio: float
    test_ratio: float
    imbalance_warnings: tuple[str, ...] = ()


def _split_score(
    counts: dict[str, dict[str, int]],
    total_counts: dict[str, int],
    sizes: dict[str, int],
    total_samples: int,
    ratios: dict[str, float],
) -> float:
    score = 0.0
    for split_name, ratio in ratios.items():
        target_size = total_samples * ratio
        score += ((sizes[split_name] - target_size) / max(target_size, 1.0)) ** 2
        for label, total in total_counts.items():
            target = total * ratio
            score += ((counts[split_name].get(label, 0) - target) / max(target, 1.0)) ** 2
    return score


def _validate_split_ratios(val_ratio: object, test_ratio: object) -> tuple[float, float]:
    """Validate and normalize validation/test ratios shared by split and manifest APIs."""
    for name, ratio in (("val_ratio", val_ratio), ("test_ratio", test_ratio)):
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(ratio)
            or not 0.0 < ratio < 1.0
        ):
            raise ValueError(f"{name} must be finite and between 0 and 1")
    normalized_val = float(cast(int | float, val_ratio))
    normalized_test = float(cast(int | float, test_ratio))
    if normalized_val + normalized_test >= 1.0:
        raise ValueError("val_ratio + test_ratio must be less than 1")
    return normalized_val, normalized_test


def _find_imbalance_warnings(
    groups: dict[str, tuple[DatasetEntry, ...]], ratios: dict[str, float]
) -> tuple[str, ...]:
    total_samples = sum(len(entries) for entries in groups.values())
    total_class_counts: dict[str, int] = {}
    for entries in groups.values():
        for entry in entries:
            total_class_counts[entry.label] = total_class_counts.get(entry.label, 0) + 1
    warnings: list[str] = []
    for split_name, ratio in ratios.items():
        actual_samples = len(groups[split_name])
        expected_samples = total_samples * ratio
        if expected_samples and abs(actual_samples - expected_samples) / expected_samples > 0.25:
            warnings.append(
                f"{split_name} has {actual_samples} samples (target {expected_samples:.1f}); "
                "writer-level grouping causes a deviation greater than 25%"
            )
        split_class_counts: dict[str, int] = {}
        for entry in groups[split_name]:
            split_class_counts[entry.label] = split_class_counts.get(entry.label, 0) + 1
        for label, total_count in sorted(total_class_counts.items()):
            actual = split_class_counts.get(label, 0)
            expected = total_count * ratio
            if total_count >= 3 and actual == 0:
                warnings.append(
                    f"{split_name} has no samples for class {label!r} although the dataset has "
                    f"{total_count}"
                )
            elif abs(actual - expected) > max(1.0, expected * 0.25):
                warnings.append(
                    f"{split_name} has {actual} samples for class {label!r} (target {expected:.1f})"
                )
    return tuple(warnings)


def create_writer_independent_split(
    samples: Sequence[DatasetEntry],
    *,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> DatasetSplit:
    """Assign whole writers to splits, greedily balancing sample and label counts."""
    val_ratio, test_ratio = _validate_split_ratios(val_ratio, test_ratio)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    writers: dict[str, list[DatasetEntry]] = {}
    for entry in samples:
        if not isinstance(entry, DatasetEntry):
            raise TypeError("samples must contain DatasetEntry values")
        if not entry.writer_id.strip() or not entry.label:
            raise ValueError("DatasetEntry writer_id and label must be non-empty")
        writers.setdefault(entry.writer_id, []).append(entry)
    if len(writers) < 3:
        raise ValueError("at least 3 distinct writers are required to create three splits")

    split_names = ("train", "val", "test")
    ratios = {"train": 1.0 - val_ratio - test_ratio, "val": val_ratio, "test": test_ratio}
    total_counts: dict[str, int] = {}
    for entries in writers.values():
        for entry in entries:
            total_counts[entry.label] = total_counts.get(entry.label, 0) + 1
    total_samples = len(samples)
    rng = random.Random(seed)
    writer_names = sorted(writers)
    best_assignment: dict[str, list[str]] | None = None
    best_score = math.inf

    # Restart deterministic greedy placement with seeded tie order to reduce local imbalance.
    for _ in range(64):
        tie_order = writer_names.copy()
        rng.shuffle(tie_order)
        tie_rank = {writer: index for index, writer in enumerate(tie_order)}
        ordered_writers = sorted(
            writer_names,
            key=lambda writer: (-len(writers[writer]), tie_rank[writer]),
        )
        assignment: dict[str, list[str]] = {name: [] for name in split_names}
        split_counts: dict[str, dict[str, int]] = {name: {} for name in split_names}
        split_sizes = {name: 0 for name in split_names}
        for index, writer in enumerate(ordered_writers):
            remaining_after = len(ordered_writers) - index - 1
            empty = [name for name in split_names if not assignment[name]]
            candidates = empty if remaining_after == len(empty) - 1 else list(split_names)
            candidate_scores: list[tuple[float, str]] = []
            for split_name in candidates:
                split_sizes[split_name] += len(writers[writer])
                for entry in writers[writer]:
                    split_counts[split_name][entry.label] = (
                        split_counts[split_name].get(entry.label, 0) + 1
                    )
                score = _split_score(split_counts, total_counts, split_sizes, total_samples, ratios)
                candidate_scores.append((score, split_name))
                split_sizes[split_name] -= len(writers[writer])
                for entry in writers[writer]:
                    split_counts[split_name][entry.label] -= 1
            _, chosen = min(candidate_scores)
            assignment[chosen].append(writer)
            split_sizes[chosen] += len(writers[writer])
            for entry in writers[writer]:
                split_counts[chosen][entry.label] = split_counts[chosen].get(entry.label, 0) + 1
        score = _split_score(split_counts, total_counts, split_sizes, total_samples, ratios)
        if score < best_score:
            best_assignment, best_score = assignment, score

    assert best_assignment is not None
    groups = {
        split_name: tuple(
            entry
            for writer in best_assignment[split_name]
            for entry in sorted(writers[writer], key=lambda item: str(item.path))
        )
        for split_name in split_names
    }
    warnings = _find_imbalance_warnings(groups, ratios)
    return DatasetSplit(
        train=groups["train"],
        val=groups["val"],
        test=groups["test"],
        seed=seed,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        imbalance_warnings=warnings,
    )


def _entry_to_manifest(entry: DatasetEntry) -> dict[str, Any]:
    path = Path(entry.path)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise DatasetManifestError(
            f"Manifest sample path must be relative and stay within root: {path}"
        )
    if (
        not isinstance(entry.writer_id, str)
        or not entry.writer_id.strip()
        or not isinstance(entry.label, str)
        or not entry.label
    ):
        raise DatasetManifestError("Manifest entry writer_id and label must be non-empty")
    if (
        isinstance(entry.num_strokes, bool)
        or not isinstance(entry.num_strokes, int)
        or entry.num_strokes < 1
    ):
        raise DatasetManifestError("Manifest entry num_strokes must be a positive integer")
    return {
        "path": path.as_posix(),
        "writer_id": entry.writer_id,
        "label": entry.label,
        "num_strokes": entry.num_strokes,
    }


def _split_metadata(entries: tuple[DatasetEntry, ...]) -> dict[str, Any]:
    class_counts: dict[str, int] = {}
    for entry in entries:
        class_counts[entry.label] = class_counts.get(entry.label, 0) + 1
    return {
        "sample_count": len(entries),
        "writer_ids": sorted({entry.writer_id for entry in entries}),
        "class_counts": dict(sorted(class_counts.items())),
        "entries": [_entry_to_manifest(entry) for entry in entries],
    }


def save_split_manifest(split: DatasetSplit, path: Path | str) -> None:
    """Write a deterministic UTF-8 JSON manifest with relative sample paths."""
    if not isinstance(split, DatasetSplit):
        raise TypeError("split must be a DatasetSplit")
    groups = {"train": split.train, "val": split.val, "test": split.test}
    writer_sets = [{entry.writer_id for entry in entries} for entries in groups.values()]
    if any(writer_sets[i] & writer_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise DatasetManifestError("writer leakage detected between dataset splits")
    if any(not entries for entries in groups.values()):
        raise DatasetManifestError("Each dataset split must contain at least one sample")
    all_entries = tuple(entry for entries in groups.values() for entry in entries)
    paths = [Path(entry.path).as_posix() for entry in all_entries]
    if len(paths) != len(set(paths)):
        raise DatasetManifestError("duplicate sample path in dataset splits")
    roots = {
        entry.dataset_root.resolve() for entry in all_entries if entry.dataset_root is not None
    }
    if any(entry.dataset_root is None for entry in all_entries) or len(roots) != 1:
        raise DatasetManifestError("all manifest entries must share a dataset_root")
    if isinstance(split.seed, bool) or not isinstance(split.seed, int):
        raise DatasetManifestError("Manifest seed must be an integer")
    try:
        val_ratio, test_ratio = _validate_split_ratios(split.val_ratio, split.test_ratio)
    except ValueError as exc:
        raise DatasetManifestError(str(exc)) from exc
    ratios = {
        "train": 1.0 - val_ratio - test_ratio,
        "val": val_ratio,
        "test": test_ratio,
    }
    warnings = _find_imbalance_warnings(groups, ratios)
    destination = Path(path)
    payload = {
        "schema_version": 2,
        "dataset_root": os.path.relpath(next(iter(roots)), destination.parent.resolve()),
        "seed": split.seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "imbalance_warnings": list(warnings),
        "splits": {
            "train": _split_metadata(split.train),
            "val": _split_metadata(split.val),
            "test": _split_metadata(split.test),
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _require_mapping_keys(value: Any, keys: set[str], context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise DatasetManifestError(f"Invalid {context} structure; expected fields: {sorted(keys)}")
    return value


def _positive_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise DatasetManifestError(f"{context} must be a positive integer")
    return value


def _parse_split(
    raw: Any, split_name: str, dataset_root: Path
) -> tuple[tuple[DatasetEntry, ...], set[str]]:
    data = _require_mapping_keys(
        raw, {"sample_count", "writer_ids", "class_counts", "entries"}, f"{split_name} split"
    )
    if isinstance(data["sample_count"], bool) or not isinstance(data["sample_count"], int):
        raise DatasetManifestError(f"{split_name}.sample_count must be a non-negative integer")
    if data["sample_count"] < 0 or not isinstance(data["entries"], list):
        raise DatasetManifestError(f"Invalid {split_name} sample count or entries")
    entries: list[DatasetEntry] = []
    for index, raw_entry in enumerate(data["entries"]):
        entry_data = _require_mapping_keys(
            raw_entry, {"path", "writer_id", "label", "num_strokes"}, f"{split_name} entry {index}"
        )
        raw_path = entry_data["path"]
        if not isinstance(raw_path, str) or not raw_path or "\\" in raw_path:
            raise DatasetManifestError(f"Invalid relative path in {split_name} entry {index}")
        sample_path = Path(raw_path)
        if not sample_path.parts or sample_path.is_absolute() or ".." in sample_path.parts:
            raise DatasetManifestError(f"Manifest path escapes dataset root: {raw_path}")
        writer_id, label = entry_data["writer_id"], entry_data["label"]
        if (
            not isinstance(writer_id, str)
            or not writer_id.strip()
            or not isinstance(label, str)
            or not label
        ):
            raise DatasetManifestError(f"Invalid writer_id or label in {split_name} entry {index}")
        entries.append(
            DatasetEntry(
                path=sample_path,
                writer_id=writer_id,
                label=label,
                num_strokes=_positive_int(entry_data["num_strokes"], f"{split_name}.num_strokes"),
                dataset_root=dataset_root,
            )
        )
    if data["sample_count"] != len(entries):
        raise DatasetManifestError(f"{split_name}.sample_count does not match its entries")
    actual_writers = {entry.writer_id for entry in entries}
    raw_writers = data["writer_ids"]
    if not isinstance(raw_writers, list) or any(
        not isinstance(writer, str) for writer in raw_writers
    ):
        raise DatasetManifestError(f"{split_name}.writer_ids must be an array of strings")
    if raw_writers != sorted(actual_writers):
        raise DatasetManifestError(f"{split_name}.writer_ids does not match its entries")
    actual_classes: dict[str, int] = {}
    for entry in entries:
        actual_classes[entry.label] = actual_classes.get(entry.label, 0) + 1
    raw_classes = data["class_counts"]
    if not isinstance(raw_classes, Mapping) or any(
        not isinstance(label, str)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
        for label, count in raw_classes.items()
    ):
        raise DatasetManifestError(
            f"{split_name}.class_counts must map labels to positive integers"
        )
    if dict(raw_classes) != dict(sorted(actual_classes.items())):
        raise DatasetManifestError(f"{split_name}.class_counts does not match its entries")
    return tuple(entries), actual_writers


def load_split_manifest(path: Path | str) -> DatasetSplit:
    """Load and validate a split manifest, retaining sample paths as relative paths."""
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DatasetManifestError(f"Invalid split manifest JSON: {source}") from exc
    data = _require_mapping_keys(
        raw,
        {
            "schema_version",
            "dataset_root",
            "seed",
            "val_ratio",
            "test_ratio",
            "imbalance_warnings",
            "splits",
        },
        "manifest",
    )
    if (
        isinstance(data["schema_version"], bool)
        or not isinstance(data["schema_version"], int)
        or data["schema_version"] != 2
    ):
        raise DatasetManifestError("Unsupported split manifest schema_version")
    seed = data["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise DatasetManifestError("Manifest seed must be an integer")
    val_ratio, test_ratio = data["val_ratio"], data["test_ratio"]
    try:
        val_ratio, test_ratio = _validate_split_ratios(val_ratio, test_ratio)
    except ValueError as exc:
        raise DatasetManifestError(f"Invalid split ratios: {exc}") from exc
    raw_root = data["dataset_root"]
    if not isinstance(raw_root, str) or not raw_root:
        raise DatasetManifestError("dataset_root must be a non-empty relative path")
    root_reference = Path(raw_root)
    if root_reference.is_absolute():
        raise DatasetManifestError("dataset_root must be relative to the manifest")
    dataset_root = (source.parent / root_reference).resolve()
    splits = _require_mapping_keys(data["splits"], {"train", "val", "test"}, "splits")
    parsed = {
        name: _parse_split(splits[name], name, dataset_root) for name in ("train", "val", "test")
    }
    writer_sets = [parsed[name][1] for name in ("train", "val", "test")]
    if any(writer_sets[i] & writer_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise DatasetManifestError("writer leakage detected between dataset splits")
    if any(not parsed[name][0] for name in ("train", "val", "test")):
        raise DatasetManifestError("Each dataset split must contain at least one sample")
    groups = {name: parsed[name][0] for name in ("train", "val", "test")}
    sample_paths = [entry.path.as_posix() for entries in groups.values() for entry in entries]
    if len(sample_paths) != len(set(sample_paths)):
        raise DatasetManifestError("duplicate sample path in dataset splits")
    ratios = {
        "train": 1.0 - float(val_ratio) - float(test_ratio),
        "val": float(val_ratio),
        "test": float(test_ratio),
    }
    expected_warnings = list(_find_imbalance_warnings(groups, ratios))
    if data["imbalance_warnings"] != expected_warnings:
        raise DatasetManifestError("imbalance_warnings does not match the split contents")
    return DatasetSplit(
        train=parsed["train"][0],
        val=parsed["val"][0],
        test=parsed["test"][0],
        seed=seed,
        val_ratio=float(val_ratio),
        test_ratio=float(test_ratio),
        imbalance_warnings=tuple(expected_warnings),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Validate a dataset and optionally write its deterministic split manifest."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate AirWriting trajectory JSON files and create writer-independent splits."
        )
    )
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Root directory of collected JSON samples"
    )
    parser.add_argument("--manifest", type=Path, help="Output path for the split manifest JSON")
    parser.add_argument(
        "--val-ratio", type=float, default=0.2, help="Validation sample ratio (default: 0.2)"
    )
    parser.add_argument(
        "--test-ratio", type=float, default=0.2, help="Test sample ratio (default: 0.2)"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Deterministic split seed (default: 42)"
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate and report the dataset without creating a split manifest",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not args.validate_only and args.manifest is None:
        parser.error("--manifest is required unless --validate-only is used")

    from airwriting.config import load_config

    try:
        report = scan_and_validate_dataset(args.data_dir, load_config())
    except OSError as exc:
        parser.exit(2, f"Dataset error: {exc}\n")
    print(f"Valid samples: {report.sample_count}")
    print(f"Invalid files: {len(report.invalid_files)}")
    for invalid in report.invalid_files:
        print(f"INVALID {invalid.path}: {invalid.reason}")
    print("Class statistics (samples; stroke count distribution):")
    for label, statistics in report.class_statistics.items():
        distribution = (
            ", ".join(
                f"{stroke_count}:{count}"
                for stroke_count, count in statistics.stroke_distribution.items()
            )
            or "none"
        )
        print(f"  {label}: {statistics.sample_count}; {distribution}")
    print("Missing classes: " + (", ".join(report.missing_classes) or "none"))
    if args.validate_only:
        return 1 if report.invalid_files else 0

    try:
        assert args.manifest is not None
        if args.manifest.resolve().is_relative_to(args.data_dir.resolve()):
            raise ValueError("manifest output must be outside the input dataset directory")
        split = create_writer_independent_split(
            report.valid_entries,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        save_split_manifest(split, args.manifest)
    except (ValueError, OSError) as exc:
        print(f"Split error: {exc}")
        return 2
    for name, entries in (("Train", split.train), ("Val", split.val), ("Test", split.test)):
        writers = sorted({entry.writer_id for entry in entries})
        print(f"{name}: {len(entries)} samples from {len(writers)} writers")
    for warning in split.imbalance_warnings:
        print(f"WARNING: {warning}")
    print(f"Manifest: {args.manifest}")
    return 1 if report.invalid_files else 0


def scan_and_validate_dataset(data_dir: Path, config: AppConfig) -> DatasetScanReport:
    """Recursively load JSON samples and report invalid files without stopping the scan."""
    root = Path(data_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist or is not a directory: {root}")

    valid_entries: list[DatasetEntry] = []
    invalid_files: list[InvalidDatasetFile] = []
    counts = {label: 0 for label in config.characters.all_labels}
    stroke_counts: dict[str, dict[int, int]] = {label: {} for label in counts}

    for path in sorted(root.rglob("*.json")):
        relative_path = path.relative_to(root)
        try:
            sample = load_sample(path, config=config)
            validate_sample(sample, config=config)
        except (TrajectoryValidationError, OSError) as exc:
            invalid_files.append(InvalidDatasetFile(relative_path, str(exc)))
            continue

        valid_entries.append(
            DatasetEntry(
                path=relative_path,
                writer_id=sample.writer_id,
                label=sample.label,
                num_strokes=sample.num_strokes,
                dataset_root=root.resolve(),
            )
        )
        counts[sample.label] += 1
        distribution = stroke_counts[sample.label]
        distribution[sample.num_strokes] = distribution.get(sample.num_strokes, 0) + 1

    statistics = {
        label: ClassStatistics(
            sample_count=counts[label],
            stroke_distribution=dict(sorted(stroke_counts[label].items())),
        )
        for label in config.characters.all_labels
    }
    return DatasetScanReport(
        data_dir=root,
        valid_entries=tuple(valid_entries),
        invalid_files=tuple(invalid_files),
        class_statistics=statistics,
        missing_classes=tuple(
            label for label in config.characters.all_labels if counts[label] == 0
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
