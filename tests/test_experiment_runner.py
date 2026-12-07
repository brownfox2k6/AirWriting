"""Pure-Python tests for the scheduled experiment session."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from airwriting.config import load_config
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
from airwriting.experiment.runner_session import RunnerSession, RunnerState
from airwriting.experiment.telemetry import TELEMETRY_CSV_COLUMNS, TelemetryCsvWriter
from airwriting.recognition.base import Prediction


def _sample(label: str = "0") -> CharacterSample:
    return CharacterSample(
        label=label,
        writer_id="live",
        mechanism="M3_spacebar",
        roi_size=(640, 480),
        strokes=(
            Stroke(
                points=(
                    TrajectoryPoint(0.3, 0.3, 0.0),
                    TrajectoryPoint(0.6, 0.6, 0.2),
                )
            ),
        ),
    )


@dataclass
class QueuedRecognizer:
    predictions: list[str]

    def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
        del sample, k
        return [Prediction(self.predictions.pop(0), 91.0)]


class TargetRecognizer:
    def __init__(self) -> None:
        self.session: RunnerSession | None = None
        self.predictions: list[str] = []

    def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
        del sample, k
        assert self.session is not None
        label = self.predictions.pop(0) if self.predictions else self.session.view.target_char
        return [Prediction(label, 95.0)]


def _session(
    tmp_path: Path,
    recognizer: TargetRecognizer,
    *,
    warmup: bool = False,
) -> RunnerSession:
    official = TelemetryCsvWriter(tmp_path / "official.csv")
    warmup_writer = TelemetryCsvWriter(tmp_path / "warmup.csv") if warmup else None
    session = RunnerSession(
        load_config(),
        recognizer=recognizer,
        official_writer=official,
        warmup_writer=warmup_writer,
    )
    recognizer.session = session
    return session


def _begin_first_formal_target(session: RunnerSession) -> None:
    session.start("P00", timestamp_s=0.0)
    session.begin_block(timestamp_s=0.0)
    for index in range(4):
        session.on_committed_sample(_sample(), timestamp_s=float(index + 1))
    assert session.view.state is RunnerState.FORMAL_CODES


def test_start_uses_generated_schedule_and_runs_warmup_before_formal(tmp_path: Path) -> None:
    session = _session(tmp_path, TargetRecognizer())

    view = session.start("P00", timestamp_s=1.0)

    assert view.state is RunnerState.PRE_BLOCK
    assert view.mechanism == session.schedule.mechanism_order[0]
    warmup = session.schedule.blocks[0].warmup_chars
    view = session.begin_block(timestamp_s=2.0)
    assert view.state is RunnerState.WARM_UP
    assert view.target_char == warmup[0]
    session.close()


def test_wrong_then_rewrite_then_correct_records_one_final_trial(tmp_path: Path) -> None:
    recognizer = TargetRecognizer()
    session = _session(tmp_path, recognizer)
    _begin_first_formal_target(session)
    target = session.view.target_char
    wrong = next(label for label in load_config().characters.all_labels if label != target)
    recognizer.predictions = [wrong, target]

    first = session.on_committed_sample(_sample(), timestamp_s=6.0)
    assert first.state is RunnerState.FORMAL_CODES
    assert first.target_char == target
    assert first.attempt_no == 1

    second = session.rewrite_current(timestamp_s=7.0)
    assert second.attempt_no == 2
    next_view = session.on_committed_sample(_sample(), timestamp_s=9.0)
    assert next_view.target_char != target

    session.close()
    with (tmp_path / "official.csv").open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 1
    assert rows[0]["attempt_no"] == "2"
    assert rows[0]["rewrite_count"] == "1"
    assert rows[0]["task_time_s"] == "5.0"
    assert rows[0]["success_stroke_time_s"] == "2.0"


def test_maximum_wrong_attempts_finalize_one_failed_trial(tmp_path: Path) -> None:
    recognizer = TargetRecognizer()
    session = _session(tmp_path, recognizer)
    _begin_first_formal_target(session)
    target = session.view.target_char
    wrong = next(label for label in load_config().characters.all_labels if label != target)
    recognizer.predictions = [wrong, wrong, wrong]

    session.on_committed_sample(_sample(), timestamp_s=6.0)
    session.rewrite_current(timestamp_s=7.0)
    session.on_committed_sample(_sample(), timestamp_s=8.0)
    session.rewrite_current(timestamp_s=9.0)
    failed = session.on_committed_sample(_sample(), timestamp_s=10.0)

    assert failed.target_char != target
    session.close()
    with (tmp_path / "official.csv").open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 1
    assert rows[0]["task_completed"] == "False"
    assert rows[0]["attempt_no"] == "3"
    assert rows[0]["rewrite_count"] == "2"


def test_correct_first_attempt_writes_exactly_one_row(tmp_path: Path) -> None:
    recognizer = TargetRecognizer()
    session = _session(tmp_path, recognizer)
    _begin_first_formal_target(session)
    target = session.view.target_char

    next_view = session.on_committed_sample(_sample(), timestamp_s=6.0)
    assert next_view.target_char != target
    session.close()

    with (tmp_path / "official.csv").open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 1
    assert rows[0]["is_correct"] == "True"
    assert rows[0]["task_completed"] == "True"
    assert rows[0]["attempt_no"] == "1"


def test_backspace_undo_keeps_attempt_number_and_increments_rewrite_only_on_r(
    tmp_path: Path,
) -> None:
    recognizer = TargetRecognizer()
    session = _session(tmp_path, recognizer)
    _begin_first_formal_target(session)

    session.record_backspace(removed=True, active_stroke=None, timestamp_s=5.0)
    assert session.view.attempt_no == 1
    assert session.view.rewrite_count == 0

    session.rewrite_current(timestamp_s=6.0)
    assert session.view.attempt_no == 2
    assert session.view.rewrite_count == 1
    session.close()


def test_r_rewrite_cancels_active_stroke_and_preserves_attempt_timing(tmp_path: Path) -> None:
    recognizer = TargetRecognizer()
    session = _session(tmp_path, recognizer)
    _begin_first_formal_target(session)
    active_stroke = Stroke(
        points=(TrajectoryPoint(0.4, 0.4, 5.1), TrajectoryPoint(0.405, 0.4, 5.2))
    )

    session.rewrite_current(active_stroke=active_stroke, timestamp_s=5.3)
    session.on_committed_sample(_sample(), timestamp_s=6.3)
    session.close()

    with (tmp_path / "official.csv").open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 1
    assert rows[0]["attempt_no"] == "2"
    assert rows[0]["rewrite_count"] == "1"
    assert rows[0]["auto_false_start"] == "1"
    assert rows[0]["task_time_s"] == "2.3"
    assert rows[0]["success_stroke_time_s"] == "1.0"


def test_full_participant_session_writes_exactly_48_official_rows_and_isolates_warmup(
    tmp_path: Path,
) -> None:
    recognizer = TargetRecognizer()
    session = _session(tmp_path, recognizer, warmup=True)
    session.start("P01", timestamp_s=0.0)
    now = 0.0

    while session.view.state is not RunnerState.FINISHED:
        if session.view.state is RunnerState.PRE_BLOCK:
            session.begin_block(timestamp_s=now)
        elif session.view.state is RunnerState.REST_NEXT_BLOCK:
            now += load_config().experiment.rest_duration_s
            session.tick(timestamp_s=now)
        else:
            session.on_committed_sample(_sample(), timestamp_s=now + 1.0)
            now += 1.0

    with (tmp_path / "official.csv").open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 48
    assert tuple(rows[0]) == TELEMETRY_CSV_COLUMNS
    assert len({(row["mechanism"], row["code_index"], row["char_target"]) for row in rows}) == 48

    with (tmp_path / "warmup.csv").open(encoding="utf-8", newline="") as csv_file:
        warmup_rows = list(csv.DictReader(csv_file))
    assert len(warmup_rows) == 12
    assert {row["mechanism"] for row in warmup_rows} == {"M1", "M2", "M3"}
