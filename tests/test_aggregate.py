"""Tests for experiment CSV aggregation, integrity checks, and N=12 synthetic generator."""

from __future__ import annotations

import csv
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from airwriting.config import load_config
from airwriting.experiment.aggregate import (
    PARTICIPANT_MECHANISM_CHARTYPE_COLUMNS,
    PARTICIPANT_MECHANISM_COLUMNS,
    aggregate_experiment_data,
    generate_synthetic_dataset,
    main,
)
from airwriting.experiment.questionnaires import (
    BlockQuestionnaireResponse,
    SessionSummaryResponse,
    append_block_questionnaire,
    append_session_summary,
)
from airwriting.experiment.telemetry import TelemetryCsvWriter, TrialRecord


def _write_p01_dataset(base_dir: Path) -> dict[str, dict[str, float | int | str]]:
    """Create a hand-calculable 1-participant dataset (3 mechanisms x 16 evaluation chars)."""
    cfg = load_config()
    eval_chars = cfg.experiment.evaluation_characters
    assert len(eval_chars) == 16

    telemetry_path = base_dir / "telemetry.csv"
    block_q_path = base_dir / "block_questionnaires.csv"
    session_s_path = base_dir / "session_summary.csv"

    expected_by_mech: dict[str, dict[str, float | int | str]] = {}

    with TelemetryCsvWriter(telemetry_path) as writer:
        for mech_idx, mech in enumerate(("M1", "M2", "M3"), start=1):
            task_times: list[float] = []
            success_times: list[float] = []
            completed_flags: list[bool] = []
            auto_fs_sum = 0
            obs_fs_sum = 0
            auto_fe_sum = 0
            obs_fe_sum = 0
            rewrite_sum = 0

            for char_idx, ch in enumerate(eval_chars):
                char_type = cfg.characters.char_type(ch)
                # Force the final multi-stroke char to fail in M1 to test failure handling
                is_failed = mech == "M1" and char_idx == 15
                task_t = float(mech_idx) + 0.25 * (char_idx + 1)
                succ_t = 0.0 if is_failed else task_t - (0.5 if char_idx == 0 else 0.0)
                rewrites = 1 if char_idx == 0 else 0
                a_fs = 1 if char_idx in (1, 9) else 0
                o_fs = 1 if char_idx == 1 else 0
                a_fe = 1 if (mech == "M1" and char_idx == 8) else 0
                o_fe = 1 if (mech == "M2" and char_idx == 10) else 0

                task_times.append(task_t)
                if not is_failed:
                    success_times.append(succ_t)
                completed_flags.append(not is_failed)
                auto_fs_sum += a_fs
                obs_fs_sum += o_fs
                auto_fe_sum += a_fe
                obs_fe_sum += o_fe
                rewrite_sum += rewrites

                writer.write_trial(
                    TrialRecord(
                        participant_id="P01",
                        order_group="2",
                        mechanism=mech,
                        code_index=(char_idx // 4) + 1,
                        char_target=ch,
                        char_type=char_type,
                        attempt_no=1 + rewrites,
                        task_time_s=task_t,
                        success_stroke_time_s=succ_t,
                        predicted_top1=ch if not is_failed else "?",
                        confidence=90.0 if not is_failed else 40.0,
                        is_correct=not is_failed,
                        task_completed=not is_failed,
                        rewrite_count=rewrites,
                        auto_false_start=a_fs,
                        obs_false_start=o_fs,
                        auto_false_end=a_fe,
                        obs_false_end=o_fe,
                        num_strokes=cfg.characters.expected_strokes(ch),
                        notes="",
                        is_warmup=False,
                    )
                )

            expected_by_mech[mech] = {
                "task_time_mean_s": statistics.fmean(task_times),
                "task_time_median_s": statistics.median(task_times),
                "success_stroke_time_mean_s": statistics.fmean(success_times),
                "success_stroke_time_median_s": statistics.median(success_times),
                "completion_rate_pct": (sum(1 for x in completed_flags if x) / 16.0) * 100.0,
                "false_start_total": auto_fs_sum + obs_fs_sum,
                "auto_false_start_total": auto_fs_sum,
                "obs_false_start_total": obs_fs_sum,
                "false_end_total": auto_fe_sum + obs_fe_sum,
                "auto_false_end_total": auto_fe_sum,
                "obs_false_end_total": obs_fe_sum,
                "rewrite_count_total": rewrite_sum,
            }

            append_block_questionnaire(
                block_q_path,
                BlockQuestionnaireResponse(
                    participant_id="P01",
                    order_group="2",
                    mechanism=mech,
                    borg_pre=1.0,
                    borg_post=float(mech_idx) + 1.5,
                    nasa_mental=20.0 * mech_idx,
                    nasa_physical=15.0 * mech_idx,
                    nasa_temporal=10.0 * mech_idx,
                    nasa_performance=10.0 * mech_idx,
                    nasa_effort=25.0 * mech_idx,
                    nasa_frustration=10.0 * mech_idx,
                ),
            )

    append_session_summary(
        session_s_path,
        SessionSummaryResponse(
            participant_id="P01",
            sus_answers=(
                5,
                2,
                4,
                2,
                5,
                2,
                4,
                2,
                4,
                2,
            ),  # odd=(5+4+5+4+4-5)=17, even=(25-10)=15 -> 80.0
            rank_1st="M2",
            rank_2nd="M3",
            rank_3rd="M1",
            comment="M2 natural",
        ),
    )
    return expected_by_mech


def test_hand_verified_aggregation_for_participant_mechanism_and_chartype(
    tmp_path: Path,
) -> None:
    expected_by_mech = _write_p01_dataset(tmp_path / "raw")
    out_dir = tmp_path / "aggregated"
    result = aggregate_experiment_data(tmp_path / "raw", out_dir)

    assert result.participant_count == 1
    assert result.official_trial_count == 48
    assert result.issues == ()

    with result.participant_mechanism_path.open("r", encoding="utf-8", newline="") as f:
        pm_reader = csv.DictReader(f)
        assert pm_reader.fieldnames == list(PARTICIPANT_MECHANISM_COLUMNS)
        pm_rows = list(pm_reader)
    assert len(pm_rows) == 3

    rank_expected = {"M2": "1", "M3": "2", "M1": "3"}
    for row in pm_rows:
        mech = row["mechanism"]
        exp = expected_by_mech[mech]
        assert row["participant_id"] == "P01"
        assert row["order_group"] == "2"
        assert float(row["task_time_mean_s"]) == pytest.approx(float(exp["task_time_mean_s"]))
        assert float(row["task_time_median_s"]) == pytest.approx(float(exp["task_time_median_s"]))
        assert float(row["success_stroke_time_mean_s"]) == pytest.approx(
            float(exp["success_stroke_time_mean_s"])
        )
        assert float(row["success_stroke_time_median_s"]) == pytest.approx(
            float(exp["success_stroke_time_median_s"])
        )
        assert float(row["completion_rate_pct"]) == pytest.approx(float(exp["completion_rate_pct"]))
        assert int(row["false_start_total"]) == int(exp["false_start_total"])
        assert int(row["auto_false_start_total"]) == int(exp["auto_false_start_total"])
        assert int(row["obs_false_start_total"]) == int(exp["obs_false_start_total"])
        assert int(row["false_end_total"]) == int(exp["false_end_total"])
        assert int(row["auto_false_end_total"]) == int(exp["auto_false_end_total"])
        assert int(row["obs_false_end_total"]) == int(exp["obs_false_end_total"])
        assert int(row["rewrite_count_total"]) == int(exp["rewrite_count_total"])
        assert float(row["sus_score"]) == pytest.approx(80.0)
        assert row["preference_rank"] == rank_expected[mech]
        mech_idx = {"M1": 1, "M2": 2, "M3": 3}[mech]
        assert float(row["borg_pre"]) == pytest.approx(1.0)
        assert float(row["borg_post"]) == pytest.approx(float(mech_idx) + 1.5)
        assert float(row["delta_borg"]) == pytest.approx(float(mech_idx) + 0.5)
        assert float(row["nasa_mental"]) == pytest.approx(20.0 * mech_idx)
        assert float(row["nasa_physical"]) == pytest.approx(15.0 * mech_idx)
        assert float(row["nasa_temporal"]) == pytest.approx(10.0 * mech_idx)
        assert float(row["nasa_performance"]) == pytest.approx(10.0 * mech_idx)
        assert float(row["nasa_effort"]) == pytest.approx(25.0 * mech_idx)
        assert float(row["nasa_frustration"]) == pytest.approx(10.0 * mech_idx)
        assert float(row["nasa_tlx_total"]) == pytest.approx((90.0 * mech_idx) / 6.0)

    with result.chartype_path.open("r", encoding="utf-8", newline="") as f:
        ct_reader = csv.DictReader(f)
        assert ct_reader.fieldnames == list(PARTICIPANT_MECHANISM_CHARTYPE_COLUMNS)
        ct_rows = list(ct_reader)
    assert len(ct_rows) == 6

    m1_single = next(r for r in ct_rows if r["mechanism"] == "M1" and r["char_type"] == "single")
    m1_multi = next(r for r in ct_rows if r["mechanism"] == "M1" and r["char_type"] == "multi")
    assert int(m1_single["trial_count"]) == 8
    assert int(m1_multi["trial_count"]) == 8
    assert float(m1_single["completion_rate_pct"]) == pytest.approx(100.0)
    assert float(m1_multi["completion_rate_pct"]) == pytest.approx(87.5)  # 7/8 completed
    assert int(m1_single["false_start_total"]) == 2  # char_idx=1: auto=1 + obs=1
    assert int(m1_multi["false_start_total"]) == 1  # char_idx=9: auto=1
    assert int(m1_multi["false_end_total"]) == 1  # char_idx=8: auto=1
    assert float(m1_multi["success_stroke_time_mean_s"]) > 0.0


def test_integrity_checks_detect_missing_trial_missing_block_and_participant_mismatch(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    _write_p01_dataset(raw_dir)

    # 1. Remove 1 trial row (M2 last char) AND all M3 telemetry rows -> missing char + missing block
    telemetry_path = raw_dir / "telemetry.csv"
    with telemetry_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    target_drop_char = load_config().experiment.evaluation_characters[-1]
    filtered = [
        r
        for r in rows
        if r["mechanism"] != "M3"
        and not (r["mechanism"] == "M2" and r["char_target"] == target_drop_char)
    ]
    with telemetry_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(filtered)

    # 2. Add orphan participant P99 in both questionnaire CSVs
    append_block_questionnaire(
        raw_dir / "block_questionnaires.csv",
        BlockQuestionnaireResponse(
            participant_id="P99",
            order_group="1",
            mechanism="M1",
            borg_pre=1.0,
            borg_post=2.0,
            nasa_mental=20.0,
            nasa_physical=20.0,
            nasa_temporal=20.0,
            nasa_performance=20.0,
            nasa_effort=20.0,
            nasa_frustration=20.0,
        ),
    )
    append_session_summary(
        raw_dir / "session_summary.csv",
        SessionSummaryResponse(
            participant_id="P99",
            sus_answers=(4,) * 10,
            rank_1st="M1",
            rank_2nd="M2",
            rank_3rd="M3",
        ),
    )

    res = aggregate_experiment_data(raw_dir, tmp_path / "out")
    codes = {issue.code for issue in res.issues}
    assert "missing_block" in codes
    assert "trial_count_mismatch" in codes
    assert "missing_eval_chars" in codes
    assert "participant_mismatch" in codes
    assert any(i.code == "missing_eval_chars" and target_drop_char in i.message for i in res.issues)


def test_warmup_files_and_rows_excluded_and_in_place_aggregation_is_idempotent(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "P01"
    _write_p01_dataset(session_dir)

    # Separate warmup.csv in same folder must be ignored silently
    with TelemetryCsvWriter(session_dir / "P01_warmup.csv") as wu_writer:
        wu_writer.write_trial(
            TrialRecord(
                participant_id="P01",
                order_group="2",
                mechanism="M1",
                code_index=0,
                char_target="2",
                char_type="single",
                attempt_no=1,
                task_time_s=99.0,
                success_stroke_time_s=99.0,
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
            ),
            allow_warmup=True,
        )

    first = aggregate_experiment_data(tmp_path, tmp_path)
    assert first.official_trial_count == 48
    assert first.issues == ()

    # Re-running when by_participant_mechanism*.csv already sit inside input_dir stays clean
    second = aggregate_experiment_data(tmp_path, tmp_path)
    assert second.official_trial_count == 48
    assert second.issues == ()

    # Accidental code_index=0 warm-up row inside official telemetry.csv is excluded & flagged
    with TelemetryCsvWriter(session_dir / "telemetry.csv") as official_writer:
        official_writer.write_trial(
            TrialRecord(
                participant_id="P01",
                order_group="2",
                mechanism="M1",
                code_index=0,
                char_target="2",
                char_type="single",
                attempt_no=1,
                task_time_s=99.0,
                success_stroke_time_s=99.0,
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
                notes="",
                is_warmup=False,
            )
        )
    with_wu_leak = aggregate_experiment_data(tmp_path, tmp_path)
    assert with_wu_leak.official_trial_count == 48
    assert any(i.code == "warmup_in_official_csv" for i in with_wu_leak.issues)


def test_generate_synthetic_n12_and_strict_cli_pipeline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    syn_dir = tmp_path / "synthetic_n12"
    out_dir = tmp_path / "aggregated_n12"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "airwriting.experiment.aggregate",
            "generate-synthetic",
            "--output-dir",
            str(syn_dir),
            "--participants",
            "12",
            "--seed",
            "42",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    with (syn_dir / "telemetry.csv").open("r", encoding="utf-8", newline="") as f:
        t_rows = list(csv.DictReader(f))
    with (syn_dir / "block_questionnaires.csv").open("r", encoding="utf-8", newline="") as f:
        bq_rows = list(csv.DictReader(f))
    with (syn_dir / "session_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ss_rows = list(csv.DictReader(f))

    assert len(t_rows) == 12 * 3 * 16  # 576 official trials
    assert len(bq_rows) == 12 * 3  # 36 block questionnaires
    assert len(ss_rows) == 12  # 12 session summaries

    # Balanced across all 6 order_group permutations (2 participants each -> 6 * 2 = 12)
    order_by_pid = {r["participant_id"]: r["order_group"] for r in bq_rows}
    assert Counter(order_by_pid.values()) == {str(i): 2 for i in range(1, 7)}

    # Strict CLI aggregation succeeds cleanly with exit code 0
    exit_code = main(
        [
            "aggregate",
            "--input-dir",
            str(syn_dir),
            "--output-dir",
            str(out_dir),
            "--strict",
        ]
    )
    assert exit_code == 0

    with (out_dir / "by_participant_mechanism.csv").open("r", encoding="utf-8", newline="") as f:
        pm_rows = list(csv.DictReader(f))
    with (out_dir / "by_participant_mechanism_chartype.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        ct_rows = list(csv.DictReader(f))

    assert len(pm_rows) == 36
    assert len(ct_rows) == 72

    # Non-overwrite safety vs overwrite=True regeneration
    with pytest.raises(FileExistsError):
        generate_synthetic_dataset(syn_dir, num_participants=12)
    regenerated = generate_synthetic_dataset(syn_dir, num_participants=12, seed=99, overwrite=True)
    assert regenerated.trial_count == 576

    # Deleting 1 row causes --strict CLI shortcut entrypoint to exit non-zero with integrity alert
    with (syn_dir / "telemetry.csv").open("r", encoding="utf-8", newline="") as f:
        lines = f.readlines()
    (syn_dir / "telemetry.csv").write_text("".join(lines[:-1]), encoding="utf-8")

    capsys.readouterr()
    strict_fail_code = main(["--input-dir", str(syn_dir), "--output-dir", str(out_dir), "--strict"])
    captured = capsys.readouterr()
    assert strict_fail_code == 2
    assert "INTEGRITY:" in captured.err

    # Root --output-dir placed before `aggregate` is NOT overwritten by subparser defaults
    alt_out = tmp_path / "alt_out"
    assert main(["--output-dir", str(alt_out), "aggregate", "--input-dir", str(syn_dir)]) == 0
    assert (alt_out / "by_participant_mechanism.csv").exists()


def test_edge_validation_dedup_missing_questionnaires_and_malformed_csv(tmp_path: Path) -> None:
    raw_dir = tmp_path / "edge_raw"
    _write_p01_dataset(raw_dir)

    # Rename telemetry & drop questionnaires/add mismatches and duplicates
    (raw_dir / "session_summary.csv").unlink()
    (raw_dir / "block_questionnaires.csv").unlink()

    # Intentional P01_warm_up.csv is ignored without triggering warmup_in_official_csv
    with TelemetryCsvWriter(raw_dir / "P01_warm_up.csv") as wu:
        wu.write_trial(
            TrialRecord(
                participant_id="P01",
                order_group="2",
                mechanism="M1",
                code_index=0,
                char_target="2",
                char_type="single",
                attempt_no=1,
                task_time_s=9.0,
                success_stroke_time_s=9.0,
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
            ),
            allow_warmup=True,
        )

    # Add conflicting order_group & duplicate char inside M2 + duplicate block questionnaire
    with TelemetryCsvWriter(raw_dir / "telemetry.csv") as tw:
        tw.write_trial(
            TrialRecord(
                participant_id="P01",
                order_group="5",
                mechanism="M2",
                code_index=1,
                char_target=load_config().experiment.evaluation_characters[0],
                char_type="single",
                attempt_no=1,
                task_time_s=2.0,
                success_stroke_time_s=2.0,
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
                notes="dup",
                is_warmup=False,
            )
        )

    bq = BlockQuestionnaireResponse(
        participant_id="P01",
        order_group="1",  # mismatches telemetry order_group "2"
        mechanism="M1",
        borg_pre=1.0,
        borg_post=2.0,
        nasa_mental=20.0,
        nasa_physical=20.0,
        nasa_temporal=20.0,
        nasa_performance=20.0,
        nasa_effort=20.0,
        nasa_frustration=20.0,
    )
    append_block_questionnaire(raw_dir / "block_questionnaires.csv", bq)
    append_block_questionnaire(raw_dir / "block_questionnaires.csv", bq)  # duplicate entry

    res = aggregate_experiment_data(raw_dir, tmp_path / "edge_out")
    codes = {i.code for i in res.issues}
    assert "warmup_in_official_csv" not in codes
    assert "duplicate_eval_chars" in codes
    assert "order_group_mismatch" in codes
    assert "duplicate_block_questionnaire" in codes
    assert "missing_block_questionnaire" in codes
    assert "missing_session_summary" in codes
    # Deduplicated count stays 48 official trials instead of 49
    assert res.official_trial_count == 48

    # Non-finite telemetry duration raises contextual ValueError instead of corrupting means
    bad_dir = tmp_path / "bad_nan"
    _write_p01_dataset(bad_dir)
    text = (bad_dir / "telemetry.csv").read_text(encoding="utf-8")
    (bad_dir / "telemetry.csv").write_text(text.replace("1.25", "nan", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="task_time_s"):
        aggregate_experiment_data(bad_dir, tmp_path / "bad_out")
