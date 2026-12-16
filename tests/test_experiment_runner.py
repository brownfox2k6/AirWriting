"""Pure-Python tests for the scheduled experiment session."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from airwriting.config import load_config
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
from airwriting.experiment.runner_session import (
    DEFAULT_RUNNER_MECHANISMS,
    RunnerSession,
    RunnerState,
)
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
    mechanisms: Sequence[str] | None = DEFAULT_RUNNER_MECHANISMS,
) -> RunnerSession:
    official = TelemetryCsvWriter(tmp_path / "official.csv")
    warmup_writer = TelemetryCsvWriter(tmp_path / "warmup.csv") if warmup else None
    session = RunnerSession(
        load_config(),
        recognizer=recognizer,
        official_writer=official,
        warmup_writer=warmup_writer,
        mechanisms=mechanisms,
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


def test_default_runner_session_runs_m2_only_16_official_rows_and_4_warmup(
    tmp_path: Path,
) -> None:
    recognizer = TargetRecognizer()
    session = _session(tmp_path, recognizer, warmup=True)
    assert session.mechanisms == ("M2",)
    assert session.view.mechanism == "M2"
    session.start("P01", timestamp_s=0.0)
    now = 0.0

    while session.view.state is not RunnerState.FINISHED:
        if session.view.state is RunnerState.PRE_BLOCK:
            session.begin_block(timestamp_s=now)
        else:
            session.on_committed_sample(_sample(), timestamp_s=now + 1.0)
            now += 1.0

    with (tmp_path / "official.csv").open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 16
    assert tuple(rows[0]) == TELEMETRY_CSV_COLUMNS
    assert {row["mechanism"] for row in rows} == {"M2"}
    assert len({(row["code_index"], row["char_target"]) for row in rows}) == 16

    with (tmp_path / "warmup.csv").open(encoding="utf-8", newline="") as csv_file:
        warmup_rows = list(csv.DictReader(csv_file))
    assert len(warmup_rows) == 4
    assert {row["mechanism"] for row in warmup_rows} == {"M2"}


def test_full_participant_session_writes_exactly_48_official_rows_and_isolates_warmup(
    tmp_path: Path,
) -> None:
    recognizer = TargetRecognizer()
    session = _session(tmp_path, recognizer, warmup=True, mechanisms=None)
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


def test_facilitator_hotkeys_f1_f2_f3_record_on_active_trial_without_changing_attempts(
    tmp_path: Path,
) -> None:
    recognizer = TargetRecognizer()
    session = _session(tmp_path, recognizer)
    _begin_first_formal_target(session)
    target = session.view.target_char

    # Press F1 twice, F2 once, F3 twice during the active formal trial.
    assert session.record_observer_flag("false_start") is True
    assert session.record_observer_flag("false_start") is True
    assert session.record_observer_flag("false_end") is True
    assert session.record_facilitator_note("lighting flicker") is True
    assert session.record_facilitator_note() is True

    assert session.view.attempt_no == 1
    assert session.view.rewrite_count == 0
    assert session.view.obs_false_start == 2
    assert session.view.obs_false_end == 1
    assert session.view.obs_note_count == 2

    session.on_committed_sample(_sample(), timestamp_s=6.0)
    # Counters reset cleanly on the next trial.
    assert session.view.obs_false_start == 0
    assert session.view.obs_false_end == 0
    assert session.view.obs_note_count == 0

    session.close()
    with (tmp_path / "official.csv").open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 1
    assert rows[0]["char_target"] == target
    assert rows[0]["obs_false_start"] == "2"
    assert rows[0]["obs_false_end"] == "1"
    assert "lighting flicker" in rows[0]["notes"]
    assert "technical_incident" in rows[0]["notes"]


def test_full_p00_pilot_with_questionnaires_rest_countdown_and_skip_writes_three_clean_csvs(
    tmp_path: Path,
) -> None:
    from airwriting.experiment.questionnaires import (
        read_block_questionnaires,
        read_session_summaries,
    )

    config = load_config(overrides={"experiment": {"rest_duration_s": 120.0}})
    official_path = tmp_path / "official.csv"
    block_q_path = tmp_path / "block_questionnaires.csv"
    session_s_path = tmp_path / "session_summary.csv"

    recognizer = TargetRecognizer()
    session = RunnerSession(
        config,
        recognizer=recognizer,
        official_writer=TelemetryCsvWriter(official_path),
        block_questionnaires_path=block_q_path,
        session_summary_path=session_s_path,
    )
    recognizer.session = session

    # Cannot record F1/F2/F3 before a trial is active.
    assert session.record_observer_flag("false_start") is False
    assert session.record_facilitator_note("ignored") is False

    view = session.start("P00", timestamp_s=0.0)
    assert view.state is RunnerState.PRE_BLOCK
    assert view.mechanism == "M2"
    assert view.total_blocks == 1
    assert view.questionnaires_enabled is True
    assert view.borg_pre_done is False

    now = 0.0
    assert session.view.state is RunnerState.PRE_BLOCK
    assert session.view.block_index == 1

    # Pre-block Borg CR10 is mandatory before starting the block.
    pre_view = session.submit_pre_block_borg(1.0)
    assert pre_view.borg_pre_done is True

    session.begin_block(timestamp_s=now)
    assert session.view.state is RunnerState.WARM_UP

    # 4 warm-up chars
    for _ in range(4):
        now += 1.0
        session.on_committed_sample(_sample(), timestamp_s=now)
    assert session.view.state is RunnerState.FORMAL_CODES

    # 16 formal chars; trigger F1/F2/F3 on the very first formal trial.
    for char_idx in range(16):
        if char_idx == 0:
            assert session.record_observer_flag("false_start") is True
            assert session.record_observer_flag("false_end") is True
            assert session.record_facilitator_note("pilot check") is True
        now += 1.0
        session.on_committed_sample(_sample(), timestamp_s=now)

    # Must enter POST_BLOCK for Borg Post + NASA-TLX (no inter-block rest in 1-block M2).
    assert session.view.state is RunnerState.POST_BLOCK
    assert session.view.block_index == 1
    assert session.view.rest_remaining_s == 0.0

    post_borg_view = session.submit_post_block_borg(3.0)
    assert post_borg_view.borg_post_done is True

    after_tlx = session.submit_post_block_nasa_tlx(
        {
            "mental": 30.0,
            "physical": 40.0,
            "temporal": 20.0,
            "performance": 25.0,
            "effort": 35.0,
            "frustration": 15.0,
        },
        timestamp_s=now + 10.0,
    )
    assert after_tlx.state is RunnerState.END_SESSION

    # Submit post-session SUS (ranking defaults cleanly for single-mechanism M2 session).
    finished = session.submit_session_summary(
        sus_answers=(4, 2, 5, 1, 4, 2, 5, 1, 4, 2),
        comment="Pilot P00 smooth M2 run",
    )
    assert finished.state is RunnerState.FINISHED

    # Verify all 3 clean CSV files.
    with official_path.open(encoding="utf-8", newline="") as csv_file:
        telemetry_rows = list(csv.DictReader(csv_file))
    assert len(telemetry_rows) == 16
    assert tuple(telemetry_rows[0]) == TELEMETRY_CSV_COLUMNS
    assert {row["mechanism"] for row in telemetry_rows} == {"M2"}
    assert telemetry_rows[0]["obs_false_start"] == "1"
    assert telemetry_rows[0]["obs_false_end"] == "1"
    assert telemetry_rows[0]["notes"] == "pilot check"

    block_rows = read_block_questionnaires(block_q_path)
    assert len(block_rows) == 1
    assert block_rows[0].mechanism == "M2"
    assert block_rows[0].delta_borg == 2.0

    summary_rows = read_session_summaries(session_s_path)
    assert len(summary_rows) == 1
    assert summary_rows[0].participant_id == "P00"
    assert summary_rows[0].rank_1st == "M2"
    assert summary_rows[0].rank_2nd == ""
    assert summary_rows[0].rank_3rd == ""
    assert summary_rows[0].comment == "Pilot P00 smooth M2 run"


def test_runner_session_questionnaire_validation_atomicity_and_rest_edges(
    tmp_path: Path,
) -> None:
    import pytest

    from airwriting.experiment.questionnaires import read_block_questionnaires

    config = load_config(overrides={"experiment": {"rest_duration_s": 120.0}})
    official_path = tmp_path / "official.csv"
    block_q_path = tmp_path / "block_questionnaires.csv"
    session_s_path = tmp_path / "session_summary.csv"

    # Constructor guards: paired paths & distinct output files.
    with pytest.raises(ValueError, match="provided together"):
        bad_writer = TelemetryCsvWriter(tmp_path / "bad1.csv")
        try:
            RunnerSession(
                config,
                recognizer=TargetRecognizer(),
                official_writer=bad_writer,
                block_questionnaires_path=block_q_path,
            )
        finally:
            bad_writer.close()

    with pytest.raises(ValueError, match="distinct files"):
        bad_writer2 = TelemetryCsvWriter(official_path)
        try:
            RunnerSession(
                config,
                recognizer=TargetRecognizer(),
                official_writer=bad_writer2,
                block_questionnaires_path=official_path,
                session_summary_path=session_s_path,
            )
        finally:
            bad_writer2.close()

    recognizer = TargetRecognizer()
    session = RunnerSession(
        config,
        recognizer=recognizer,
        official_writer=TelemetryCsvWriter(official_path),
        block_questionnaires_path=block_q_path,
        session_summary_path=session_s_path,
        mechanisms=None,
    )
    recognizer.session = session
    session.start("P00", timestamp_s=0.0)

    # Cannot begin block before pre-block Borg CR10.
    with pytest.raises(RuntimeError, match="pre-block Borg"):
        session.begin_block(timestamp_s=0.0)

    valid_tlx = {
        "mental": 20.0,
        "physical": 30.0,
        "temporal": 10.0,
        "performance": 25.0,
        "effort": 35.0,
        "frustration": 15.0,
    }

    now = 0.0
    try:
        # Block 1: POST_BLOCK guards, NASA-TLX validation, atomicity, and skip during POST_BLOCK.
        session.submit_pre_block_borg(1.0)
        session.begin_block(timestamp_s=now)
        for _ in range(20):
            now += 1.0
            session.on_committed_sample(_sample(), timestamp_s=now)
        assert session.view.state is RunnerState.POST_BLOCK

        with pytest.raises(RuntimeError, match="Borg CR10 must be recorded"):
            session.submit_post_block_nasa_tlx(valid_tlx, timestamp_s=now)

        session.submit_post_block_borg(3.0)

        # Missing & extra NASA-TLX keys fail via #40 validator without writing CSV.
        with pytest.raises(ValueError, match="subscales"):
            session.submit_post_block_nasa_tlx({"mental": 10.0}, timestamp_s=now)
        with pytest.raises(ValueError, match="subscales"):
            session.submit_post_block_nasa_tlx({**valid_tlx, "extra": 5.0}, timestamp_s=now)
        assert not block_q_path.exists()
        assert session.view.state is RunnerState.POST_BLOCK

        # Invalid timestamp_s fails atomically without writing CSV or advancing block_index.
        with pytest.raises(ValueError, match="timestamp_s"):
            session.submit_post_block_nasa_tlx(valid_tlx, timestamp_s=-5.0)
        assert not block_q_path.exists()
        assert session.view.state is RunnerState.POST_BLOCK
        assert session.view.block_index == 1

        # Facilitator skips rest during POST_BLOCK -> jumps straight to Block 2 PRE_BLOCK.
        skipped_view = session.skip_rest()
        assert skipped_view.state is RunnerState.POST_BLOCK
        assert skipped_view.rest_remaining_s == 0.0
        after_b1 = session.submit_post_block_nasa_tlx(valid_tlx, timestamp_s=now + 5.0)
        assert after_b1.state is RunnerState.PRE_BLOCK
        assert after_b1.block_index == 2
        assert len(read_block_questionnaires(block_q_path)) == 1

        # Block 2: rest expires naturally during POST_BLOCK via tick() -> Block 3 PRE_BLOCK.
        session.submit_pre_block_borg(2.0)
        session.begin_block(timestamp_s=now + 10.0)
        now += 10.0
        for _ in range(20):
            now += 1.0
            session.on_committed_sample(_sample(), timestamp_s=now)
        assert session.view.state is RunnerState.POST_BLOCK
        ticked_post = session.tick(timestamp_s=now + 125.0)
        assert ticked_post.state is RunnerState.POST_BLOCK
        assert ticked_post.rest_remaining_s == 0.0
        session.submit_post_block_borg(4.0)
        after_b2 = session.submit_post_block_nasa_tlx(valid_tlx, timestamp_s=now + 125.0)
        assert after_b2.state is RunnerState.PRE_BLOCK
        assert after_b2.block_index == 3

        # Block 3: skip_rest() is a clean no-op when there is no inter-block rest timer.
        now += 130.0
        session.submit_pre_block_borg(2.0)
        session.begin_block(timestamp_s=now)
        for _ in range(20):
            now += 1.0
            session.on_committed_sample(_sample(), timestamp_s=now)
        assert session.view.state is RunnerState.POST_BLOCK
        msg_before = session.view.message
        no_op_skip = session.skip_rest()
        assert no_op_skip.state is RunnerState.POST_BLOCK
        assert no_op_skip.message == msg_before
    finally:
        session.close()


def test_runner_on_committed_sample_applies_roi_aspect_preprocessing_without_mutating_telemetry(
    tmp_path: Path,
) -> None:
    seen_samples: list[CharacterSample] = []

    class RecordingRecognizer:
        def __init__(self) -> None:
            self.session: RunnerSession | None = None

        def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
            del k
            seen_samples.append(sample)
            assert self.session is not None
            return [Prediction(self.session.view.target_char, 92.0)]

    recognizer = RecordingRecognizer()
    official = TelemetryCsvWriter(tmp_path / "official.csv")
    warmup_writer = TelemetryCsvWriter(tmp_path / "warmup.csv")
    session = RunnerSession(
        load_config(),
        recognizer=recognizer,
        official_writer=official,
        warmup_writer=warmup_writer,
    )
    recognizer.session = session
    try:
        session.start("P01", timestamp_s=0.0)
        session.begin_block(timestamp_s=1.0)
        # 16:9 horizontally squashed 'H' with a stray micro-speck
        squashed_with_speck = CharacterSample(
            label="0",
            writer_id="live",
            mechanism="M2_gesture",
            roi_size=(640, 480),
            strokes=(
                Stroke(
                    points=(
                        TrajectoryPoint(0.78, 0.25, 1.1),
                        TrajectoryPoint(0.785, 0.254, 1.12),
                    )
                ),
                Stroke(
                    points=(
                        TrajectoryPoint(0.44, 0.42, 1.2),
                        TrajectoryPoint(0.44, 0.72, 1.3),
                    )
                ),
                Stroke(
                    points=(
                        TrajectoryPoint(0.44, 0.56, 1.4),
                        TrajectoryPoint(0.54, 0.56, 1.5),
                    )
                ),
                Stroke(
                    points=(
                        TrajectoryPoint(0.54, 0.42, 1.6),
                        TrajectoryPoint(0.54, 0.72, 1.7),
                    )
                ),
            ),
        )
        session.on_committed_sample(
            squashed_with_speck,
            timestamp_s=2.0,
            roi_aspect_ratio=16.0 / 9.0,
        )
        assert len(seen_samples) == 1
        # Micro-speck dropped and width expanded for recognition
        assert seen_samples[0].num_strokes == 3
        xs = [pt.x for s in seen_samples[0].strokes for pt in s.points]
        ys = [pt.y for s in seen_samples[0].strokes for pt in s.points]
        assert (max(xs) - min(xs)) > 0.4 * (max(ys) - min(ys))

        # Raw telemetry keeps the unmodified 4-stroke sample count
        session.close()
        with (tmp_path / "warmup.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        assert int(rows[0]["num_strokes"]) == 4
    finally:
        session.close()
