"""Tests for dataset validation, writer-independent splits, and manifests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from airwriting.config import AppConfig, CharacterSetConfig, load_config
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint, save_sample
from airwriting.recognition.dataset import (
    DatasetEntry,
    create_writer_independent_split,
    load_split_manifest,
    main,
    save_split_manifest,
    scan_and_validate_dataset,
)


def _small_config() -> AppConfig:
    base = load_config()
    labels = {"0": 1, "A": 2, "B": 1}
    return replace(
        base,
        characters=CharacterSetConfig(expected_strokes_map=labels),
        experiment=replace(base.experiment, evaluation_characters=("0", "A")),
    )


def _sample(label: str = "0", writer_id: str = "W01", strokes: int = 1) -> CharacterSample:
    return CharacterSample(
        label=label,
        writer_id=writer_id,
        mechanism="M3_spacebar",
        roi_size=(640, 480),
        strokes=tuple(
            Stroke(
                points=(
                    TrajectoryPoint(x=0.2, y=0.2, t=float(index)),
                    TrajectoryPoint(x=0.8, y=0.8, t=float(index) + 0.2),
                )
            )
            for index in range(strokes)
        ),
    )


def test_scan_collects_valid_invalid_and_zero_sample_classes(tmp_path: Path) -> None:
    config = _small_config()
    data_dir = tmp_path / "data"
    save_sample(_sample("0", "W01"), data_dir / "W01" / "W01_0_01.json", config)
    save_sample(_sample("A", "W02", strokes=2), data_dir / "W02" / "W02_A_01.json", config)
    (data_dir / "broken.json").write_text("{not json", encoding="utf-8")
    bad_sample = _sample("0", "W03")
    bad_payload = json.loads(
        json.dumps(
            {
                "label": bad_sample.label,
                "writer_id": bad_sample.writer_id,
                "mechanism": bad_sample.mechanism,
                "roi_size": list(bad_sample.roi_size),
                "strokes": [
                    {"points": [{"x": 2.0, "y": 0.2, "t": 0}, {"x": 0.3, "y": 0.3, "t": 1}]}
                ],
                "timestamp_iso": "",
                "notes": "",
            }
        )
    )
    (data_dir / "bad-coordinate.json").write_text(json.dumps(bad_payload), encoding="utf-8")

    report = scan_and_validate_dataset(data_dir, config)

    assert report.sample_count == 2
    assert len(report.valid_entries) == 2
    assert {item.path for item in report.invalid_files} == {
        Path("broken.json"),
        Path("bad-coordinate.json"),
    }
    assert all(item.reason for item in report.invalid_files)
    assert report.class_statistics["0"].sample_count == 1
    assert report.class_statistics["0"].stroke_distribution == {1: 1}
    assert report.class_statistics["A"].sample_count == 1
    assert report.class_statistics["A"].stroke_distribution == {2: 1}
    assert report.class_statistics["B"].sample_count == 0
    assert report.class_statistics["B"].stroke_distribution == {}
    assert report.missing_classes == ("B",)


def _entries_by_writer(writer_count: int = 6) -> list[DatasetEntry]:
    dataset_root = Path("/dataset")
    return [
        DatasetEntry(
            path=Path(f"{writer}/{label}/{index}.json"),
            writer_id=writer,
            label=label,
            num_strokes=1,
            dataset_root=dataset_root,
        )
        for index, writer in enumerate(f"W{n:02d}" for n in range(writer_count))
        for label in ("0", "A", "B")
    ]


def test_writer_split_is_disjoint_deterministic_and_records_seed() -> None:
    entries = _entries_by_writer()

    first = create_writer_independent_split(entries, seed=73)
    second = create_writer_independent_split(entries, seed=73)

    train_writers = {entry.writer_id for entry in first.train}
    val_writers = {entry.writer_id for entry in first.val}
    test_writers = {entry.writer_id for entry in first.test}
    assert train_writers.isdisjoint(val_writers)
    assert train_writers.isdisjoint(test_writers)
    assert val_writers.isdisjoint(test_writers)
    assert train_writers | val_writers | test_writers == {entry.writer_id for entry in entries}
    assert first == second
    assert first.seed == 73


def test_writer_split_requires_three_distinct_writers() -> None:
    with pytest.raises(ValueError, match="at least 3 distinct writers"):
        create_writer_independent_split(_entries_by_writer(2))


def test_writer_split_reports_unavoidable_sample_imbalance() -> None:
    entries = [
        DatasetEntry(Path(f"W{writer}/sample-{index}.json"), f"W{writer}", "0", 1)
        for writer, count in ((1, 10), (2, 1), (3, 1))
        for index in range(count)
    ]

    split = create_writer_independent_split(entries)

    assert split.imbalance_warnings
    assert any("writer-level grouping" in warning for warning in split.imbalance_warnings)


@pytest.mark.parametrize(
    ("val_ratio", "test_ratio"),
    [(0.0, 0.2), (0.2, 0.0), (0.8, 0.2), (float("nan"), 0.2)],
)
def test_writer_split_rejects_invalid_ratios(val_ratio: float, test_ratio: float) -> None:
    with pytest.raises(ValueError):
        create_writer_independent_split(
            _entries_by_writer(), val_ratio=val_ratio, test_ratio=test_ratio
        )


def test_manifest_round_trip_keeps_relative_paths_and_split_metadata(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    split = create_writer_independent_split(
        [replace(entry, dataset_root=dataset_root) for entry in _entries_by_writer()], seed=19
    )
    manifest_path = tmp_path / "manifests" / "split.json"

    save_split_manifest(split, manifest_path)
    loaded = load_split_manifest(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert loaded == split
    assert loaded.seed == 19
    assert all(
        not entry.path.is_absolute()
        for group in (loaded.train, loaded.val, loaded.test)
        for entry in group
    )
    assert manifest["splits"]["train"]["sample_count"] == len(loaded.train)
    assert set(manifest["splits"]) == {"train", "val", "test"}
    assert loaded.train[0].dataset_root == dataset_root.resolve()
    assert manifest["dataset_root"] == "../dataset"


def test_manifest_rejects_duplicate_sample_path_across_splits(tmp_path: Path) -> None:
    split = create_writer_independent_split(_entries_by_writer())
    duplicated = replace(split.test[0], path=split.train[0].path)
    invalid_split = replace(split, test=(duplicated, *split.test[1:]))

    with pytest.raises(ValueError, match="duplicate sample path"):
        save_split_manifest(invalid_split, tmp_path / "split.json")


def test_manifest_loader_rejects_duplicate_sample_path_across_splits(tmp_path: Path) -> None:
    manifest_path = tmp_path / "split.json"
    save_split_manifest(create_writer_independent_split(_entries_by_writer()), manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["splits"]["test"]["entries"][0]["path"] = manifest["splits"]["train"]["entries"][0][
        "path"
    ]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate sample path"):
        load_split_manifest(manifest_path)


def test_manifest_paths_resolve_from_manifest_location(tmp_path: Path) -> None:
    data_dir = tmp_path / "dataset"
    for index in range(3):
        sample_path = data_dir / f"W{index:02d}" / "sample.json"
        save_sample(_sample("0", f"W{index:02d}"), sample_path, _small_config())
    report = scan_and_validate_dataset(data_dir, _small_config())
    split = create_writer_independent_split(report.valid_entries)
    manifest_path = tmp_path / "manifests" / "split.json"

    save_split_manifest(split, manifest_path)
    loaded = load_split_manifest(manifest_path)

    assert all(
        (entry.dataset_root / entry.path).is_file()
        for group in (loaded.train, loaded.val, loaded.test)
        for entry in group
        if entry.dataset_root is not None
    )


def test_manifest_loader_rejects_writer_leakage_and_bad_structure(tmp_path: Path) -> None:
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_root": "..",
                "seed": 42,
                "val_ratio": 0.2,
                "test_ratio": 0.2,
                "imbalance_warnings": [],
                "splits": {
                    name: {
                        "sample_count": 1,
                        "writer_ids": ["W01"],
                        "class_counts": {"0": 1},
                        "entries": [
                            {
                                "path": f"{name}/sample.json",
                                "writer_id": "W01",
                                "label": "0",
                                "num_strokes": 1,
                            }
                        ],
                    }
                    for name in ("train", "val", "test")
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="writer leakage"):
        load_split_manifest(manifest_path)


def test_manifest_loader_rejects_boolean_class_counts(tmp_path: Path) -> None:
    manifest_path = tmp_path / "split.json"
    save_split_manifest(create_writer_independent_split(_entries_by_writer()), manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    first_label = next(iter(manifest["splits"]["train"]["class_counts"]))
    manifest["splits"]["train"]["class_counts"][first_label] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="positive integers"):
        load_split_manifest(manifest_path)


def test_module_cli_validates_splits_and_writes_manifest(tmp_path: Path) -> None:
    data_dir = tmp_path / "dataset"
    for index in range(3):
        save_sample(
            _sample("0", f"W{index:02d}"),
            data_dir / f"W{index:02d}" / "sample.json",
            _small_config(),
        )
    (data_dir / "corrupt.json").write_text("not json", encoding="utf-8")
    manifest_path = tmp_path / "output" / "split.json"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "airwriting.recognition.dataset",
            "--data-dir",
            str(data_dir),
            "--manifest",
            str(manifest_path),
            "--val-ratio",
            "0.2",
            "--test-ratio",
            "0.2",
            "--seed",
            "4",
        ],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path.cwd() / "src")},
    )

    assert completed.returncode == 1, completed.stderr
    assert "Valid samples: 3" in completed.stdout
    assert "Invalid files: 1" in completed.stdout
    assert "INVALID corrupt.json:" in completed.stdout
    assert "Missing classes:" in completed.stdout
    assert manifest_path.exists()
    assert load_split_manifest(manifest_path).seed == 4


def test_cli_rejects_manifest_output_inside_input_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "dataset"
    for index in range(3):
        save_sample(
            _sample("0", f"W{index:02d}"),
            data_dir / f"W{index:02d}" / "sample.json",
            _small_config(),
        )
    manifest_path = data_dir / "manifest.json"

    result = main(["--data-dir", str(data_dir), "--manifest", str(manifest_path)])

    assert result == 2
    assert "must be outside the input dataset" in capsys.readouterr().out
    assert not manifest_path.exists()
