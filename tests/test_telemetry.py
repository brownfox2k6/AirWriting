"""Tests for automatic False Start / False End detection and telemetry CSV logging."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, cast

import pytest

from airwriting.config import load_config
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
from airwriting.experiment.telemetry import (
    TELEMETRY_CSV_COLUMNS,
    AnomalyDetectionConfig,
    TelemetryCsvWriter,
    TrialRecord,
    TrialTelemetryTracker,
)
from airwriting.interaction.state_machine import InteractionSnapshot, InteractionState


def _stroke(coords: list[tuple[float, float, float]]) -> Stroke:
    return Stroke(points=tuple(TrajectoryPoint(x=x, y=y, t=t) for x, y, t in coords))


def _sample(
    label: str, strokes: tuple[Stroke, ...], mechanism: str = "M1_dwell"
) -> CharacterSample:
    return CharacterSample(
        label=label,
        writer_id="P01",
        mechanism=mechanism,
        roi_size=(640, 480),
        strokes=strokes,
    )


def test_auto_false_start_detects_tiny_path_and_brief_duration_strokes() -> None:
    cfg = load_config()
    tracker = TrialTelemetryTracker(cfg)

    # Tiny jitter stroke: path length ~0.005 (< 0.02), even though duration >= 0.08s
    tiny_stroke = _stroke([(0.50, 0.50, 1.0), (0.505, 0.50, 1.2)])
    # Ultra-brief swipe: long enough path (0.20), but duration 0.04s (< 0.08s)
    brief_stroke = _stroke([(0.20, 0.20, 2.0), (0.40, 0.20, 2.04)])
    # Normal valid stroke finishing the character "L"
    normal_stroke = _stroke([(0.30, 0.20, 3.0), (0.30, 0.80, 3.3), (0.75, 0.80, 3.6)])

    tracker.start_trial("P01", "M1-M2-M3", "M1_dwell", 0, "L", start_time_s=0.5)
    tracker.on_stroke_completed(tiny_stroke, timestamp_s=1.2)
    tracker.on_stroke_completed(brief_stroke, timestamp_s=2.04)
    tracker.on_stroke_completed(normal_stroke, timestamp_s=3.6)

    record = tracker.finish_trial(
        sample=_sample("L", (tiny_stroke, brief_stroke, normal_stroke)),
        predicted_top1="L",
        confidence=91.0,
        is_correct=True,
        task_completed=True,
        end_time_s=3.8,
    )
    assert record.auto_false_start == 2
    assert record.auto_false_end == 0


def test_auto_false_start_detects_quick_undo_and_clear_without_double_count() -> None:
    cfg = load_config()
    tracker = TrialTelemetryTracker(cfg)

    valid_1 = _stroke([(0.25, 0.20, 1.0), (0.25, 0.80, 1.4)])
    valid_2 = _stroke([(0.25, 0.50, 2.5), (0.65, 0.50, 2.9)])
    tiny_then_undone = _stroke([(0.40, 0.40, 4.0), (0.405, 0.40, 4.2)])
    valid_3 = _stroke([(0.70, 0.20, 5.0), (0.70, 0.80, 5.4)])

    tracker.start_trial("P02", "M2-M3-M1", "M2_gesture", 1, "H", start_time_s=0.0)
    # 1. Valid stroke undone quickly (0.5s < 1.5s) -> +1 auto_false_start
    tracker.on_stroke_completed(valid_1, timestamp_s=1.4)
    tracker.on_undo(timestamp_s=1.9)

    # 2. Valid stroke undone slowly (2.0s >= 1.5s) -> +0
    tracker.on_stroke_completed(valid_2, timestamp_s=2.9)
    tracker.on_undo(timestamp_s=4.9)

    # 3. Tiny stroke already flagged on completion, then undone quickly -> still +1 total, not +2
    tracker.on_stroke_completed(tiny_then_undone, timestamp_s=4.2)
    tracker.on_undo(timestamp_s=4.5)

    # 4. Valid stroke followed by quick Clear (0.4s < 1.5s) -> +1 auto_false_start
    tracker.on_stroke_completed(valid_3, timestamp_s=5.4)
    tracker.on_clear(timestamp_s=5.8)

    # 5. Finish with clean H strokes spaced cleanly
    h1 = _stroke([(0.28, 0.20, 6.0), (0.28, 0.80, 6.4)])
    h2 = _stroke([(0.72, 0.20, 7.0), (0.72, 0.80, 7.4)])
    h3 = _stroke([(0.28, 0.50, 8.0), (0.72, 0.50, 8.4)])
    for s, ts in ((h1, 6.4), (h2, 7.4), (h3, 8.4)):
        tracker.on_stroke_completed(s, timestamp_s=ts)

    record = tracker.finish_trial(
        sample=_sample("H", (h1, h2, h3), mechanism="M2_gesture"),
        predicted_top1="H",
        confidence=94.0,
        is_correct=True,
        task_completed=True,
        end_time_s=8.6,
    )
    assert record.auto_false_start == 3
    assert record.auto_false_end == 0
    assert record.num_strokes == 3


def test_auto_false_end_detects_close_micro_break_and_premature_commit() -> None:
    cfg = load_config()
    tracker = TrialTelemetryTracker(cfg)

    # Scenario A: 2 strokes separated by < 0.3s AND < 0.05 ROI proximity -> auto_false_end += 1
    seg1 = _stroke([(0.25, 0.80, 1.0), (0.38, 0.50, 1.3)])
    seg2 = _stroke([(0.40, 0.48, 1.45), (0.50, 0.20, 1.8)])  # gap=0.15s, dist~0.028

    # Normal gap >= 0.3s OR far apart -> does NOT trigger micro-break false end
    far_stroke = _stroke([(0.75, 0.80, 1.95), (0.35, 0.55, 2.3)])  # gap=0.15s, dist~0.35 >= 0.05

    tracker.start_trial("P03", "M3-M1-M2", "M1_dwell", 2, "A", start_time_s=0.5)
    tracker.on_stroke_completed(seg1, timestamp_s=1.3)
    tracker.on_stroke_completed(seg2, timestamp_s=1.8)
    tracker.on_stroke_completed(far_stroke, timestamp_s=2.3)

    rec_micro = tracker.finish_trial(
        sample=_sample("A", (seg1, seg2, far_stroke)),
        predicted_top1="A",
        confidence=88.0,
        is_correct=True,
        task_completed=True,
        end_time_s=2.5,
    )
    assert rec_micro.auto_false_end == 1

    # Scenario B: Premature commit on multi-stroke target "E" (expected >= 2, committed 1 and wrong)
    only_vertical = _stroke([(0.30, 0.20, 1.0), (0.30, 0.80, 1.5)])
    tracker.start_trial("P03", "M3-M1-M2", "M1_dwell", 3, "E", start_time_s=0.5)
    tracker.on_stroke_completed(only_vertical, timestamp_s=1.5)
    rec_premature = tracker.finish_trial(
        sample=_sample("E", (only_vertical,)),
        predicted_top1="1",
        confidence=79.0,
        is_correct=False,
        task_completed=False,
        end_time_s=1.8,
    )
    assert rec_premature.auto_false_end == 1

    # Missing strokes on correct prediction (e.g. cursive "4") must NOT trigger premature false end
    cursive_4 = _stroke(
        [(0.62, 0.20, 1.0), (0.25, 0.60, 1.3), (0.76, 0.60, 1.6), (0.62, 0.82, 1.9)]
    )
    tracker.start_trial("P03", "M3-M1-M2", "M1_dwell", 4, "4", start_time_s=0.5)
    tracker.on_stroke_completed(cursive_4, timestamp_s=1.9)
    rec_cursive = tracker.finish_trial(
        sample=_sample("4", (cursive_4,)),
        predicted_top1="4",
        confidence=85.0,
        is_correct=True,
        task_completed=True,
        end_time_s=2.1,
    )
    assert rec_cursive.auto_false_end == 0


def test_valid_multi_stroke_characters_trigger_zero_false_anomalies() -> None:
    cfg = load_config()
    assert cfg.experiment.false_end_break_s == pytest.approx(0.3)
    anomaly_cfg = AnomalyDetectionConfig.from_app_config(cfg)
    assert anomaly_cfg.false_end_break_s == pytest.approx(0.3)

    tracker = TrialTelemetryTracker(cfg)
    strokes_a = (
        _stroke([(0.25, 0.80, 1.0), (0.50, 0.20, 1.4), (0.75, 0.80, 1.8)]),
        _stroke([(0.35, 0.56, 2.2), (0.65, 0.56, 2.5)]),  # gap=0.4s >= 0.3s
    )
    tracker.start_trial("P01", "M1-M2-M3", "M3_spacebar", 0, "A", start_time_s=0.5)
    for stroke in strokes_a:
        tracker.on_stroke_completed(stroke)

    rec = tracker.finish_trial(
        sample=_sample("A", strokes_a, mechanism="M3_spacebar"),
        predicted_top1="A",
        confidence=96.0,
        is_correct=True,
        task_completed=True,
        end_time_s=2.7,
    )
    assert rec.auto_false_start == 0
    assert rec.auto_false_end == 0
    assert rec.char_type == "multi"


def test_multi_attempt_rewrite_timing_and_abandoned_trial_zero_success_time() -> None:
    cfg = load_config()
    tracker = TrialTelemetryTracker(cfg)

    # Attempt 1: starts at 10.0s, draws wrong stroke, facilitator triggers Rewrite (R) at 13.5s
    tracker.start_trial("P04", "M1-M2-M3", "M2_gesture", 5, "A", start_time_s=10.0)
    wrong_s = _stroke([(0.30, 0.20, 11.0), (0.30, 0.80, 11.8)])
    tracker.on_stroke_completed(wrong_s, timestamp_s=11.8)
    tracker.on_rewrite(timestamp_s=13.5)

    # Attempt 2: draws full "A" cleanly and finishes at 16.0s
    a1 = _stroke([(0.25, 0.80, 14.0), (0.50, 0.20, 14.5), (0.75, 0.80, 15.0)])
    a2 = _stroke([(0.35, 0.56, 15.4), (0.65, 0.56, 15.8)])
    tracker.on_stroke_completed(a1, timestamp_s=15.0)
    tracker.on_stroke_completed(a2, timestamp_s=15.8)

    rec = tracker.finish_trial(
        sample=_sample("A", (a1, a2), mechanism="M2_gesture"),
        predicted_top1="A",
        confidence=93.5,
        is_correct=True,
        task_completed=True,
        end_time_s=16.0,
    )
    assert rec.attempt_no == 2
    assert rec.rewrite_count == 1
    assert rec.task_time_s == pytest.approx(6.0)  # 16.0 - 10.0
    assert rec.success_stroke_time_s == pytest.approx(2.5)  # 16.0 - 13.5
    assert rec.task_time_s > rec.success_stroke_time_s > 0.0
    assert rec.num_strokes == 2

    # Uncompleted trial keeps task_time_s > 0 and sets success_stroke_time_s == 0.0
    tracker.start_trial("P04", "M1-M2-M3", "M2_gesture", 6, "5", start_time_s=20.0)
    tracker.on_rewrite(timestamp_s=23.0)
    tracker.on_rewrite(timestamp_s=26.0)
    failed_rec = tracker.finish_trial(
        sample=None,
        predicted_top1="",
        confidence=0.0,
        is_correct=False,
        task_completed=False,
        end_time_s=29.0,
    )
    assert failed_rec.attempt_no == 3
    assert failed_rec.rewrite_count == 2
    assert failed_rec.task_time_s == pytest.approx(9.0)
    assert failed_rec.success_stroke_time_s == pytest.approx(0.0)
    assert failed_rec.task_completed is False
    assert failed_rec.auto_false_end == 0


def test_rewrite_and_active_stroke_undo_sync_automatic_false_start() -> None:
    tracker = TrialTelemetryTracker(load_config())
    tracker.start_trial("P04", "1", "M1", 1, "A", start_time_s=10.0)

    stroke = _stroke([(0.3, 0.2, 10.1), (0.3, 0.7, 10.5)])
    tracker.on_stroke_completed(stroke, timestamp_s=10.5)
    tracker.on_rewrite(timestamp_s=11.0)

    active = _stroke([(0.4, 0.4, 11.1), (0.405, 0.4, 11.2)])
    tracker.on_active_stroke_undo(active, timestamp_s=11.3)
    record = tracker.finish_trial(
        sample=None,
        predicted_top1="",
        confidence=0.0,
        is_correct=False,
        task_completed=False,
        end_time_s=12.0,
    )

    assert record.attempt_no == 2
    assert record.rewrite_count == 1
    assert record.auto_false_start == 2


def test_on_snapshot_tracks_strokes_undo_clear_and_rebased_commit() -> None:
    cfg = load_config()
    tracker = TrialTelemetryTracker(cfg)
    tracker.start_trial("P05", "M1-M2-M3", "M1_dwell", 1, "K", start_time_s=50.0)

    # Normal stroke completed at t=51.4, undone quickly at t=52.0 -> +1 auto_false_start
    s_temp = _stroke([(0.20, 0.20, 51.0), (0.20, 0.80, 51.4)])
    tracker.on_snapshot(
        InteractionSnapshot(
            state=InteractionState.WAITING_NEXT_STROKE,
            mechanism_name="M1_dwell",
            completed_strokes=(s_temp,),
            active_stroke=(),
            cursor_roi=(0.20, 0.80),
        ),
        timestamp_s=51.4,
    )
    tracker.on_snapshot(
        InteractionSnapshot(
            state=InteractionState.HOVER,
            mechanism_name="M1_dwell",
            completed_strokes=(),
            active_stroke=(),
            cursor_roi=(0.50, 0.50),
        ),
        timestamp_s=52.0,
    )

    # First real stroke at t=53.4; final stroke breaks right next to endpoint after 0.15s on COMMIT
    s1 = _stroke([(0.28, 0.20, 53.0), (0.28, 0.80, 53.4)])
    tracker.on_snapshot(
        InteractionSnapshot(
            state=InteractionState.WAITING_NEXT_STROKE,
            mechanism_name="M1_dwell",
            completed_strokes=(s1,),
            active_stroke=(),
            cursor_roi=(0.28, 0.80),
        ),
        timestamp_s=53.4,
    )
    # StrokeCanvasBuffer.commit() sets completed_strokes=() and rebases committed_sample to t=0.0
    rebased_s1 = _stroke([(0.28, 0.20, 0.0), (0.28, 0.80, 0.4)])
    rebased_s2 = _stroke([(0.29, 0.79, 0.55), (0.72, 0.20, 1.0)])  # break=0.15s, dist~0.014
    committed = _sample("K", (rebased_s1, rebased_s2), mechanism="M1_dwell")
    tracker.on_snapshot(
        InteractionSnapshot(
            state=InteractionState.COMMITTED,
            mechanism_name="M1_dwell",
            completed_strokes=(),
            active_stroke=(),
            cursor_roi=None,
            progress=1.0,
            committed_sample=committed,
        ),
        timestamp_s=54.2,
    )
    # Post-commit reset frame before finish_trial must not trigger Clear or double-count
    tracker.on_snapshot(
        InteractionSnapshot(
            state=InteractionState.HOVER,
            mechanism_name="M1_dwell",
            completed_strokes=(),
            active_stroke=(),
            cursor_roi=(0.5, 0.5),
        ),
        timestamp_s=54.25,
    )

    rec = tracker.finish_trial(
        sample=committed,
        predicted_top1="K",
        confidence=90.0,
        is_correct=True,
        task_completed=True,
        end_time_s=54.2,
    )
    assert rec.auto_false_start == 1
    assert rec.auto_false_end == 1
    assert rec.num_strokes == 2


def test_observer_flags_and_notes_accumulate_and_reset_between_trials() -> None:
    tracker = TrialTelemetryTracker(load_config())
    tracker.start_trial("P06", "M1-M2-M3", "M3_spacebar", 0, "C", start_time_s=0.0)
    tracker.add_observer_flag("false_start")
    tracker.add_observer_flag("false_start")
    tracker.add_observer_flag("false_end")
    tracker.append_note("  Tay rung nhe  ")
    tracker.append_note("   ")  # ignored whitespace-only note
    tracker.append_note("Do sang chieu man")

    s_c = _stroke([(0.75, 0.25, 0.2), (0.50, 0.18, 0.5), (0.30, 0.50, 0.8), (0.75, 0.75, 1.1)])
    tracker.on_stroke_completed(s_c, timestamp_s=1.1)
    rec1 = tracker.finish_trial(
        sample=_sample("C", (s_c,), mechanism="M3_spacebar"),
        predicted_top1="C",
        confidence=97.0,
        is_correct=True,
        task_completed=True,
        end_time_s=1.3,
    )
    assert rec1.obs_false_start == 2
    assert rec1.obs_false_end == 1
    assert rec1.notes == "Tay rung nhe; Do sang chieu man"

    # Next trial must start with zero leaked observer flags or notes
    tracker.start_trial("P06", "M1-M2-M3", "M3_spacebar", 1, "2", start_time_s=2.0)
    s_2 = _stroke([(0.30, 0.25, 2.2), (0.70, 0.25, 2.5), (0.30, 0.80, 2.8), (0.72, 0.80, 3.1)])
    tracker.on_stroke_completed(s_2, timestamp_s=3.1)
    rec2 = tracker.finish_trial(
        sample=_sample("2", (s_2,), mechanism="M3_spacebar"),
        predicted_top1="2",
        confidence=95.0,
        is_correct=True,
        task_completed=True,
        end_time_s=3.2,
    )
    assert rec2.obs_false_start == 0
    assert rec2.obs_false_end == 0
    assert rec2.notes == ""


def test_tracker_and_config_validation_errors() -> None:
    with pytest.raises(ValueError):
        AnomalyDetectionConfig(min_stroke_length=0.0)
    with pytest.raises(ValueError):
        AnomalyDetectionConfig(false_end_break_s=-0.1)

    tracker = TrialTelemetryTracker(load_config())
    assert tracker.is_trial_active is False

    with pytest.raises(ValueError):
        tracker.add_observer_flag("false_start")
    with pytest.raises(ValueError):
        tracker.append_note("test")
    with pytest.raises(ValueError):
        tracker.finish_trial(
            sample=None,
            predicted_top1="A",
            confidence=50.0,
            is_correct=False,
            task_completed=False,
            end_time_s=1.0,
        )

    tracker.start_trial("P07", "M1-M2-M3", "M1_dwell", 0, "A", start_time_s=5.0)
    assert tracker.is_trial_active is True
    with pytest.raises(ValueError):
        tracker.start_trial("P07", "M1-M2-M3", "M1_dwell", 1, "C", start_time_s=6.0)
    with pytest.raises(ValueError):
        tracker.add_observer_flag(cast(Any, "invalid_flag"))
    with pytest.raises(ValueError):
        tracker.on_rewrite(timestamp_s=4.0)  # precedes start_time_s
    with pytest.raises(ValueError):
        tracker.finish_trial(
            sample=None,
            predicted_top1="A",
            confidence=120.0,
            is_correct=False,
            task_completed=False,
            end_time_s=6.0,
        )
    with pytest.raises(ValueError):
        tracker.finish_trial(
            sample=None,
            predicted_top1="A",
            confidence=50.0,
            is_correct=False,
            task_completed=False,
            end_time_s=4.0,  # precedes start_time_s
        )


def test_csv_writer_20_columns_immediate_flush_and_warmup_isolation(tmp_path: Path) -> None:
    expected_columns = [
        "participant_id",
        "order_group",
        "mechanism",
        "code_index",
        "char_target",
        "char_type",
        "attempt_no",
        "task_time_s",
        "success_stroke_time_s",
        "predicted_top1",
        "confidence",
        "is_correct",
        "task_completed",
        "rewrite_count",
        "auto_false_start",
        "obs_false_start",
        "auto_false_end",
        "obs_false_end",
        "num_strokes",
        "notes",
    ]
    assert list(TELEMETRY_CSV_COLUMNS) == expected_columns
    assert len(TELEMETRY_CSV_COLUMNS) == 20

    csv_path = tmp_path / "logs" / "telemetry.csv"
    warmup_record = TrialRecord(
        participant_id="P01",
        order_group="M1-M2-M3",
        mechanism="M1_dwell",
        code_index=0,
        char_target="2",
        char_type="single",
        attempt_no=1,
        task_time_s=1.2,
        success_stroke_time_s=1.2,
        predicted_top1="2",
        confidence=90.0,
        is_correct=True,
        task_completed=True,
        rewrite_count=0,
        auto_false_start=0,
        obs_false_start=0,
        auto_false_end=0,
        obs_false_end=0,
        num_strokes=1,
        notes="warmup",
        is_warmup=True,
    )
    official_record = TrialRecord(
        participant_id="P01",
        order_group="M1-M2-M3",
        mechanism="M1_dwell",
        code_index=0,
        char_target="A",
        char_type="multi",
        attempt_no=2,
        task_time_s=5.4,
        success_stroke_time_s=2.1,
        predicted_top1="A",
        confidence=94.25,
        is_correct=True,
        task_completed=True,
        rewrite_count=1,
        auto_false_start=1,
        obs_false_start=1,
        auto_false_end=0,
        obs_false_end=0,
        num_strokes=2,
        notes="retry clean",
        is_warmup=False,
    )

    writer = TelemetryCsvWriter(csv_path)
    try:
        # Warm-up trial must NOT leak into the official telemetry CSV
        assert writer.write_trial(warmup_record) is False
        assert writer.write_trial(official_record) is True

        # Verify data is already flushed on disk BEFORE closing the writer
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == expected_columns
            rows = list(reader)

        assert len(rows) == 1
        assert rows[0]["participant_id"] == "P01"
        assert rows[0]["order_group"] == "M1-M2-M3"
        assert rows[0]["mechanism"] == "M1_dwell"
        assert rows[0]["code_index"] == "0"
        assert rows[0]["char_target"] == "A"
        assert rows[0]["char_type"] == "multi"
        assert rows[0]["attempt_no"] == "2"
        assert float(rows[0]["task_time_s"]) == pytest.approx(5.4)
        assert float(rows[0]["success_stroke_time_s"]) == pytest.approx(2.1)
        assert rows[0]["predicted_top1"] == "A"
        assert float(rows[0]["confidence"]) == pytest.approx(94.25)
        assert rows[0]["is_correct"] == "True"
        assert rows[0]["task_completed"] == "True"
        assert rows[0]["rewrite_count"] == "1"
        assert rows[0]["auto_false_start"] == "1"
        assert rows[0]["obs_false_start"] == "1"
        assert rows[0]["auto_false_end"] == "0"
        assert rows[0]["obs_false_end"] == "0"
        assert rows[0]["num_strokes"] == "2"
        assert rows[0]["notes"] == "retry clean"
    finally:
        writer.close()

    with pytest.raises(ValueError):
        writer.write_trial(warmup_record)

    # Re-opening appends without duplicating the header
    with TelemetryCsvWriter(csv_path) as append_writer:
        second_official = TrialRecord(
            participant_id="P01",
            order_group="M1-M2-M3",
            mechanism="M1_dwell",
            code_index=0,
            char_target="3",
            char_type="single",
            attempt_no=1,
            task_time_s=1.8,
            success_stroke_time_s=1.8,
            predicted_top1="3",
            confidence=98.0,
            is_correct=True,
            task_completed=True,
            rewrite_count=0,
            auto_false_start=0,
            obs_false_start=0,
            auto_false_end=0,
            obs_false_end=0,
            num_strokes=1,
            notes="=CMD()",
            is_warmup=False,
        )
        assert append_writer.write_trial(second_official) is True

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows_after_append = list(csv.DictReader(f))
    assert [r["char_target"] for r in rows_after_append] == ["A", "3"]
    assert rows_after_append[1]["notes"] == "'=CMD()"

    # Separate warm-up log works cleanly with allow_warmup=True
    warmup_csv = tmp_path / "logs" / "warmup.csv"
    with TelemetryCsvWriter(warmup_csv) as warmup_writer:
        assert warmup_writer.write_trial(warmup_record, allow_warmup=True) is True
    with warmup_csv.open("r", encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 1

    # Appending to header-only file without trailing newline inserts newline cleanly
    no_nl_csv = tmp_path / "no_newline.csv"
    no_nl_csv.write_text(",".join(expected_columns), encoding="utf-8")
    with TelemetryCsvWriter(no_nl_csv) as no_nl_writer:
        assert no_nl_writer.write_trial(official_record) is True
    with no_nl_csv.open("r", encoding="utf-8", newline="") as f:
        no_nl_rows = list(csv.DictReader(f))
    assert len(no_nl_rows) == 1
    assert no_nl_rows[0]["char_target"] == "A"

    # Mismatched header on an existing file is rejected
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("col1,col2\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        TelemetryCsvWriter(bad_csv)


def test_tracker_warmup_isolation_custom_break_threshold_and_edge_sync(tmp_path: Path) -> None:
    custom_cfg = load_config(overrides={"experiment": {"false_end_break_s": 0.6}})
    tracker = TrialTelemetryTracker(custom_cfg)

    # Custom false_end_break_s=0.6 catches 0.45s micro-break during warmup and skips official CSV
    tracker.start_trial("P08", "M1-M2-M3", "M1_dwell", 0, "A", start_time_s=0.0, is_warmup=True)
    s1 = _stroke([(0.25, 0.80, 0.2), (0.50, 0.20, 0.6)])
    s2 = _stroke([(0.51, 0.21, 1.05), (0.75, 0.80, 1.5)])  # break=0.45s < 0.6s, dist~0.014
    tracker.on_snapshot(
        InteractionSnapshot(
            state=InteractionState.WAITING_NEXT_STROKE,
            mechanism_name="M1_dwell",
            completed_strokes=(s1,),
            active_stroke=(),
            cursor_roi=(0.50, 0.20),
        ),
        timestamp_s=0.6,
    )
    # Trailing s2 comes only inside sample at finish_trial()
    warmup_rec = tracker.finish_trial(
        sample=_sample("A", (s1, s2)),
        predicted_top1="A",
        confidence=92.0,
        is_correct=True,
        task_completed=True,
        end_time_s=1.6,
    )
    assert warmup_rec.is_warmup is True
    assert warmup_rec.auto_false_end == 1

    # Official trial resets is_warmup=False and avoids double-counting on snapshot shrink
    tracker.start_trial("P08", "M1-M2-M3", "M1_dwell", 1, "E", start_time_s=2.0)
    tiny_1 = _stroke([(0.20, 0.20, 2.2), (0.205, 0.20, 2.4)])  # flagged (+1 auto_false_start)
    valid_1 = _stroke([(0.30, 0.20, 3.0), (0.30, 0.80, 3.4)])
    valid_2 = _stroke([(0.30, 0.20, 4.2), (0.70, 0.20, 4.6)])
    tracker.on_snapshot(
        InteractionSnapshot(
            state=InteractionState.WAITING_NEXT_STROKE,
            mechanism_name="M1_dwell",
            completed_strokes=(tiny_1, valid_1, valid_2),
            active_stroke=(),
            cursor_roi=(0.70, 0.20),
        ),
        timestamp_s=4.6,
    )
    # Two trailing strokes removed cleanly without re-flagging tiny_1 (after >=1.5s)
    tracker.on_snapshot(
        InteractionSnapshot(
            state=InteractionState.WAITING_NEXT_STROKE,
            mechanism_name="M1_dwell",
            completed_strokes=(tiny_1,),
            active_stroke=(),
            cursor_roi=(0.205, 0.20),
        ),
        timestamp_s=6.5,
    )
    official_rec = tracker.finish_trial(
        sample=_sample("E", (tiny_1,)),
        predicted_top1="E",
        confidence=88.0,
        is_correct=True,
        task_completed=True,
        end_time_s=6.6,
    )
    assert official_rec.is_warmup is False
    assert official_rec.auto_false_start == 1  # tiny_1 counted strictly once

    csv_path = tmp_path / "official.csv"
    with TelemetryCsvWriter(csv_path) as writer:
        assert writer.write_trial(warmup_rec) is False
        assert writer.write_trial(official_rec) is True
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["char_target"] for r in rows] == ["E"]
