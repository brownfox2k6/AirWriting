"""Pure-Python TDD tests for Data Collector session planning, resume, break prompt, and saving."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from airwriting.config import AppConfig, CharacterSetConfig, load_config
from airwriting.core.collector import DataCollectionSession
from airwriting.core.trajectory import (
    CharacterSample,
    Stroke,
    TrajectoryPoint,
    load_sample,
    save_sample,
    validate_sample,
)


def _sample(
    *,
    label: str = "0",
    writer_id: str = "live",
    mechanism: str = "M3_spacebar",
    num_strokes: int = 1,
) -> CharacterSample:
    strokes = tuple(
        Stroke(
            points=(
                TrajectoryPoint(x=0.2, y=0.2 + idx * 0.2, t=idx * 0.5),
                TrajectoryPoint(x=0.8, y=0.2 + idx * 0.2, t=idx * 0.5 + 0.3),
            )
        )
        for idx in range(num_strokes)
    )
    return CharacterSample(
        label=label,
        writer_id=writer_id,
        mechanism=mechanism,
        roi_size=(640, 480),
        strokes=strokes,
    )


def _small_config() -> AppConfig:
    base = load_config()
    return replace(
        base,
        characters=CharacterSetConfig(expected_strokes_map={"2": 1, "C": 1, "4": 2, "A": 3}),
        experiment=replace(base.experiment, evaluation_characters=("2", "C", "4", "A")),
    )


def test_collector_module_is_pure_python_without_pyqt6() -> None:
    assert "airwriting.core.collector" in sys.modules
    mod = sys.modules["airwriting.core.collector"]
    assert not any(getattr(val, "__module__", "").startswith("PyQt6") for val in vars(mod).values())


def test_session_builds_108_tasks_from_default_36_character_config(tmp_path: Path) -> None:
    config = load_config()
    session = DataCollectionSession(writer_id="W01", output_dir=tmp_path, config=config)

    assert len(config.characters.all_labels) == 36
    assert session.total_tasks == 108
    assert session.break_after_count == 54
    assert session.completed_count == 0
    assert session.is_complete is False
    assert session.should_prompt_break is False

    first = session.current_task
    assert first is not None
    assert first.label == config.characters.all_labels[0]
    assert first.sample_index == 1
    assert first.samples_per_char == 3
    assert first.global_index == 1
    assert first.stage == 1
    assert first.expected_strokes == config.characters.expected_strokes(first.label)
    assert first.stroke_hint


def test_session_resumes_from_disk_without_overwriting_existing_samples(tmp_path: Path) -> None:
    config = load_config()
    initial = DataCollectionSession(writer_id="W01", output_dir=tmp_path, config=config)

    # Pre-populate the first 20 JSON files on disk
    prepopulated_paths: list[Path] = []
    for task in initial.tasks[:20]:
        path = initial.task_file_path(task)
        save_sample(
            _sample(label=task.label, writer_id="W01"),
            path,
            config=config,
        )
        prepopulated_paths.append(path)

    original_contents = [p.read_text(encoding="utf-8") for p in prepopulated_paths]

    resumed = DataCollectionSession(writer_id="W01", output_dir=tmp_path, config=config)
    assert resumed.completed_count == 20
    assert resumed.current_task is not None
    assert resumed.current_task.global_index == 21
    assert resumed.should_prompt_break is False

    # Saving item #21 writes only the 21st file and leaves the first 20 untouched
    saved_21 = resumed.save_current_sample(_sample(mechanism="M3_spacebar"))
    assert saved_21.exists()
    assert resumed.completed_count == 21
    assert [p.read_text(encoding="utf-8") for p in prepopulated_paths] == original_contents


def test_session_resumes_at_55_after_stage_1_closed_and_triggers_live_break_prompt(
    tmp_path: Path,
) -> None:
    # 1. Resume after 54/108 saved on disk -> jumps straight to 55/108 (stage 2)
    full_cfg = load_config()
    full_session = DataCollectionSession(
        writer_id="W02", output_dir=tmp_path / "full", config=full_cfg
    )
    for task in full_session.tasks[:54]:
        save_sample(
            _sample(label=task.label, writer_id="W02"),
            full_session.task_file_path(task),
            config=full_cfg,
        )

    resumed_stage_2 = DataCollectionSession(
        writer_id="W02", output_dir=tmp_path / "full", config=full_cfg
    )
    assert resumed_stage_2.completed_count == 54
    assert resumed_stage_2.current_task is not None
    assert resumed_stage_2.current_task.global_index == 55
    assert resumed_stage_2.current_task.stage == 2
    assert resumed_stage_2.should_prompt_break is False

    # 2. Live completion of stage 1 (6/12 on 4-char config) triggers rest prompt
    small_cfg = _small_config()
    live = DataCollectionSession(
        writer_id="W03", output_dir=tmp_path / "small", config=small_cfg, samples_per_char=3
    )
    assert live.total_tasks == 12
    assert live.break_after_count == 6

    for idx in range(6):
        live.save_current_sample(_sample(num_strokes=1))
        if idx < 5:
            assert live.should_prompt_break is False
    assert live.completed_count == 6
    assert live.should_prompt_break is True

    live.acknowledge_break()
    assert live.should_prompt_break is False
    assert live.current_task is not None
    assert live.current_task.global_index == 7
    assert live.current_task.stage == 2


def test_save_current_sample_round_trips_allows_natural_stroke_count_and_no_pii(
    tmp_path: Path,
) -> None:
    small_cfg = _small_config()
    session = DataCollectionSession(
        writer_id="W04", output_dir=tmp_path, config=small_cfg, samples_per_char=1
    )
    # Advance to 'A' (expected_strokes=3), save a natural 2-stroke sample -> MUST succeed
    for _ in range(3):
        session.save_current_sample(_sample(num_strokes=1))

    assert session.current_task is not None
    assert session.current_task.label == "A"
    assert session.current_task.expected_strokes == 3

    saved_path = session.save_current_sample(
        _sample(label="0", writer_id="live", mechanism="M2_gesture", num_strokes=2),
        roi_size=(800, 600),
    )

    loaded = load_sample(saved_path, config=small_cfg)
    validate_sample(loaded, config=small_cfg)
    assert loaded.label == "A"
    assert loaded.writer_id == "W04"
    assert loaded.mechanism == "M2_gesture"
    assert loaded.roi_size == (800, 600)
    assert loaded.num_strokes == 2
    assert loaded.timestamp_iso != ""

    raw = json.loads(saved_path.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {
        "label",
        "writer_id",
        "mechanism",
        "roi_size",
        "strokes",
        "timestamp_iso",
        "notes",
    }
    assert session.is_complete is True
    assert session.current_task is None


@pytest.mark.parametrize("bad_id", ["", "   ", "../W01", "W 01", "user@example.com"])
def test_session_rejects_unsafe_or_empty_writer_id(tmp_path: Path, bad_id: str) -> None:
    with pytest.raises(ValueError):
        DataCollectionSession(writer_id=bad_id, output_dir=tmp_path, config=_small_config())
