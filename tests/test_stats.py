"""Behavioral tests for participant-level statistical analysis."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from airwriting.experiment.aggregate import (
    aggregate_experiment_data,
    generate_synthetic_dataset,
)
from airwriting.experiment.stats import (
    analyze_experiment,
    result_to_dict,
    write_stats_reports,
)


def _aggregated_dataset(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    aggregated = tmp_path / "aggregated"
    generate_synthetic_dataset(raw, num_participants=12, seed=42)
    aggregate_experiment_data(raw, aggregated)
    return (
        aggregated / "by_participant_mechanism.csv",
        aggregated / "by_participant_mechanism_chartype.csv",
    )


def test_end_to_end_uses_participant_pairing_and_reports_all_rqs(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    result = analyze_experiment(participant_csv, chartype_csv)
    report = result_to_dict(result)

    assert result.participant_count == 12
    assert report["schema_version"] == 1
    assert len(report["research_questions"]["rq1"]["metrics"]) == 6
    assert len(report["research_questions"]["rq2"]["metrics"]) == 6
    assert len(report["research_questions"]["rq3"]["metrics"]) == 10
    assert all(
        metric["friedman"]["n"] == 12
        for metric in report["research_questions"]["rq1"]["metrics"].values()
    )
    assert report["research_questions"]["rq3"]["metrics"]["sus_score"]["test"] is None


def test_zero_difference_is_explicit_and_not_an_inference_failure(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    # Force one complete metric to be exactly equal across all mechanisms for every participant.
    with participant_csv.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
        fields = list(rows[0])
    for row in rows:
        row["false_start_total"] = "0"
    with participant_csv.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    result = analyze_experiment(participant_csv, chartype_csv)
    comparisons = result_to_dict(result)["research_questions"]["rq1"]["metrics"][
        "false_start_total"
    ]["pairwise"]
    assert all(c["p_raw"] == 1.0 and c["p_adjusted"] == 1.0 for c in comparisons)
    assert all(c["effect_size"] == 0.0 and c["zero_differences"] is True for c in comparisons)
    assert all(c["zero_difference_count"] == 12 for c in comparisons)


def test_mixed_zero_differences_are_reported(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    with participant_csv.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
        fields = list(rows[0])
    for row in rows:
        base = int(row["participant_id"][1:])
        offset = {"M1": 0, "M2": 1, "M3": 3}[row["mechanism"]]
        row["task_time_mean_s"] = str(base + offset)
    # One participant has an exact M1/M2 tie; the remaining paired differences are nonzero.
    for row in rows:
        if row["participant_id"] == "P01" and row["mechanism"] == "M2":
            row["task_time_mean_s"] = "1"
    with participant_csv.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    result = analyze_experiment(participant_csv, chartype_csv)
    comparison = result_to_dict(result)["research_questions"]["rq1"]["metrics"]["task_time_mean_s"][
        "pairwise"
    ][0]
    assert comparison["n"] == 12
    assert comparison["zero_differences"] is True
    assert comparison["zero_difference_count"] == 1


def test_missing_and_duplicate_participant_mechanism_rows_are_reported(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    with participant_csv.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
        fields = list(rows[0])
    duplicate = dict(rows[0])
    rows.append(duplicate)
    with participant_csv.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="duplicate.*participant.*mechanism"):
        analyze_experiment(participant_csv, chartype_csv)


def test_report_writers_and_module_cli_produce_stable_outputs(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    result = analyze_experiment(participant_csv, chartype_csv)
    paths = write_stats_reports(result, tmp_path / "reports")
    assert {path.name for path in paths} == {
        "stats_results.json",
        "results_tables.md",
        "results_tables.tex",
    }
    assert (
        json.loads((tmp_path / "reports" / "stats_results.json").read_text(encoding="utf-8"))[
            "schema_version"
        ]
        == 1
    )
    markdown = (tmp_path / "reports" / "results_tables.md").read_text(encoding="utf-8")
    latex = (tmp_path / "reports" / "results_tables.tex").read_text(encoding="utf-8")
    assert "RQ1" in markdown
    assert "IQR=" in markdown and "p_adjusted=" in markdown and "r_rb=" in markdown
    assert r"\begin{tabular}" in latex
    assert r"p\_adjusted" in latex and "IQR" in latex

    output_dir = tmp_path / "cli-reports"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "airwriting.experiment.stats",
            "--participant-mechanism",
            str(participant_csv),
            "--chartype",
            str(chartype_csv),
            "--output-dir",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (output_dir / "stats_results.json").is_file()


def test_rq2_uses_participant_level_multi_minus_single(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    with chartype_csv.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
        fields = list(rows[0])
    for row in rows:
        row["task_time_mean_s"] = "4" if row["char_type"] == "multi" else "1"
    with chartype_csv.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    result = analyze_experiment(participant_csv, chartype_csv)
    metric = result_to_dict(result)["research_questions"]["rq2"]["metrics"]["task_time_mean_s"]
    assert metric["contrast"] == "multi - single"
    assert metric["n"] == 12
    assert all(group["mean"] == 3.0 for group in metric["descriptive"].values())


def test_missing_chartype_pair_is_reported_and_not_imputed(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    with chartype_csv.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
        fields = list(rows[0])
    rows = [
        row
        for row in rows
        if not (
            row["participant_id"] == "P01"
            and row["mechanism"] == "M1"
            and row["char_type"] == "multi"
        )
    ]
    with chartype_csv.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    result = analyze_experiment(participant_csv, chartype_csv)
    metric = result_to_dict(result)["research_questions"]["rq2"]["metrics"]["task_time_mean_s"]
    assert metric["n"] == 11
    assert any("P01" in warning for warning in result.warnings)


def test_non_finite_metric_and_invalid_participant_id_are_rejected(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    with participant_csv.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
        fields = list(rows[0])
    rows[0]["task_time_mean_s"] = "NaN"
    with participant_csv.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="finite"):
        analyze_experiment(participant_csv, chartype_csv)

    rows[0]["task_time_mean_s"] = "1.0"
    rows[0]["participant_id"] = "participant-one"
    with participant_csv.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="invalid participant_id"):
        analyze_experiment(participant_csv, chartype_csv)


def test_friedman_kendall_w_pairing_iqr_and_adjusted_wilcoxon(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    with participant_csv.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
        fields = list(rows[0])
    for row in rows:
        participant_index = int(row["participant_id"][1:])
        base = float(participant_index)
        row["task_time_mean_s"] = str(base + {"M1": 0, "M2": 1, "M3": 3}[row["mechanism"]])
    # Reverse input order to prove observations are aligned by participant_id.
    rows.reverse()
    with participant_csv.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    result = analyze_experiment(participant_csv, chartype_csv)
    metric = result_to_dict(result)["research_questions"]["rq1"]["metrics"]["task_time_mean_s"]
    assert metric["friedman"]["statistic"] == pytest.approx(24.0)
    assert metric["friedman"]["kendalls_w"] == pytest.approx(1.0)
    assert metric["descriptive"]["M1"]["iqr"] == pytest.approx(5.5)
    comparison = metric["pairwise"][0]
    assert comparison["effect_size"] == pytest.approx(-1.0)
    assert comparison["p_adjusted"] == pytest.approx(min(1.0, comparison["p_raw"] * 3))


def test_empty_aggregation_input_is_rejected(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    with participant_csv.open("r", encoding="utf-8", newline="") as source:
        fields = next(csv.reader(source))
    with participant_csv.open("w", encoding="utf-8", newline="") as destination:
        csv.writer(destination).writerow(fields)
    with pytest.raises(ValueError, match="no participant observations"):
        analyze_experiment(participant_csv, chartype_csv)


def test_fractional_preference_rank_is_rejected(tmp_path: Path) -> None:
    participant_csv, chartype_csv = _aggregated_dataset(tmp_path)
    with participant_csv.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
        fields = list(rows[0])
    for row in rows:
        if row["participant_id"] == "P01" and row["mechanism"] == "M1":
            row["preference_rank"] = "1.5"
    with participant_csv.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="integral permutation"):
        analyze_experiment(participant_csv, chartype_csv)
