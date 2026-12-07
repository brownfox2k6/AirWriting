"""Participant-level inferential statistics for Issue #28 aggregation outputs.

Quartiles use NumPy's linear method (Hyndman-Fan type 7). Pairwise effects are
matched-pairs rank-biserial correlations oriented first condition minus second.
Bonferroni families contain only one outcome's three post-hoc contrasts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from airwriting.config import AppConfig, load_config
from airwriting.experiment.aggregate import (
    EXPECTED_MECHANISMS,
    PARTICIPANT_MECHANISM_CHARTYPE_COLUMNS,
    PARTICIPANT_MECHANISM_COLUMNS,
)

_SCHEMA_VERSION = 1
_PAIRS = (("M1", "M2"), ("M1", "M3"), ("M2", "M3"))
_RQ1 = {
    "task_time_mean_s": ("seconds", "lower"),
    "success_stroke_time_mean_s": ("seconds", "lower"),
    "false_start_total": ("count", "lower"),
    "false_end_total": ("count", "lower"),
    "rewrite_count_total": ("count", "lower"),
    "completion_rate_pct": ("percent", "higher"),
}
_RQ2 = dict(_RQ1)
_RQ3 = {
    "nasa_tlx_total": ("score (0-100)", "lower"),
    "nasa_mental": ("score (0-100)", "lower"),
    "nasa_physical": ("score (0-100)", "lower"),
    "nasa_temporal": ("score (0-100)", "lower"),
    "nasa_performance": ("score (0-100)", "lower"),
    "nasa_effort": ("score (0-100)", "lower"),
    "nasa_frustration": ("score (0-100)", "lower"),
    "delta_borg": ("CR10 points (post - pre)", "lower"),
    "sus_score": ("score (0-100)", "higher"),
    "preference_rank": ("rank (1=best)", "lower"),
}


@dataclass(frozen=True)
class StatisticsResult:
    """JSON-ready result for RQ1, RQ2, RQ3 and analysis metadata."""

    participant_count: int
    research_questions: dict[str, Any]
    warnings: tuple[str, ...]
    metadata: dict[str, Any]


def _read_rows(path: Path, required: tuple[str, ...], chartype: bool) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"Input CSV does not exist: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = sorted(set(required) - set(reader.fieldnames))
        if missing:
            raise ValueError(f"{path}: missing required columns: {missing}")
        rows = list(reader)
    seen: set[tuple[str, ...]] = set()
    for row_no, row in enumerate(rows, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{path}: malformed CSV row {row_no}")
        pid, mechanism = row["participant_id"].strip(), row["mechanism"].strip()
        if not pid:
            raise ValueError(f"{path}: empty participant_id at row {row_no}")
        if mechanism not in EXPECTED_MECHANISMS:
            raise ValueError(f"{path}: invalid mechanism {mechanism!r} at row {row_no}")
        if re.fullmatch(r"P(?:0[0-9]|[1-9][0-9]+)", pid) is None:
            raise ValueError(f"{path}: invalid participant_id {pid!r} at row {row_no}")
        row["participant_id"], row["mechanism"] = pid, mechanism
        identity: tuple[str, ...]
        if chartype:
            char_type = row["char_type"].strip().lower()
            row["char_type"] = char_type
            if char_type not in {"single", "multi"}:
                raise ValueError(f"{path}: invalid char_type {char_type!r} at row {row_no}")
            identity = (pid, mechanism, char_type)
        else:
            identity = (pid, mechanism)
        if identity in seen:
            raise ValueError(f"duplicate participant-mechanism row: {identity}")
        seen.add(identity)
    return rows


def _num(raw: str, context: str) -> float | None:
    raw = raw.strip()
    if raw == "":
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{context}: invalid number {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{context}: value must be finite")
    return value


def _desc(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "sd": None,
            "median": None,
            "q1": None,
            "q3": None,
            "iqr": None,
        }
    q1, q3 = np.quantile(np.asarray(values), [0.25, 0.75], method="linear")
    return {
        "n": len(values),
        "mean": float(statistics.fmean(values)),
        "sd": float(statistics.stdev(values)) if len(values) > 1 else None,
        "median": float(statistics.median(values)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
    }


def _rank_biserial(diff: np.ndarray) -> float:
    nonzero = diff[diff != 0]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = a - b
    zero_difference_count = int(np.count_nonzero(diff == 0))
    if not len(diff):
        return {
            "statistic": None,
            "p_raw": None,
            "p_adjusted": None,
            "effect_size": None,
            "effect_size_name": "matched_pairs_rank_biserial",
            "n": 0,
            "zero_differences": False,
            "zero_difference_count": 0,
            "warnings": [],
            "significant": None,
        }
    if np.all(diff == 0):
        statistic, p = 0.0, 1.0
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = wilcoxon(
                    a, b, alternative="two-sided", zero_method="wilcox", method="auto"
                )
            except (ValueError, FloatingPointError) as exc:
                return {
                    "statistic": None,
                    "p_raw": None,
                    "p_adjusted": None,
                    "effect_size": None,
                    "effect_size_name": "matched_pairs_rank_biserial",
                    "n": len(diff),
                    "zero_differences": zero_difference_count > 0,
                    "zero_difference_count": zero_difference_count,
                    "warnings": [str(exc)],
                    "significant": None,
                }
        statistic, p = float(result.statistic), float(result.pvalue)
        caught_warnings = [str(item.message) for item in caught]
        adjusted = min(1.0, p * 3)
        return {
            "statistic": statistic,
            "p_raw": p,
            "p_adjusted": adjusted,
            "effect_size": _rank_biserial(diff),
            "effect_size_name": "matched_pairs_rank_biserial",
            "n": len(diff),
            "zero_differences": zero_difference_count > 0,
            "zero_difference_count": zero_difference_count,
            "warnings": caught_warnings,
            "significant": adjusted < 0.05,
        }
    adjusted = min(1.0, p * 3)
    return {
        "statistic": statistic,
        "p_raw": p,
        "p_adjusted": adjusted,
        "effect_size": 0.0,
        "effect_size_name": "matched_pairs_rank_biserial",
        "n": len(diff),
        "zero_differences": True,
        "zero_difference_count": zero_difference_count,
        "warnings": [],
        "significant": adjusted < 0.05,
    }


def _friedman(cols: list[np.ndarray]) -> dict[str, Any]:
    n = len(cols[0]) if cols else 0
    if n < 2:
        return {
            "statistic": None,
            "p_value": None,
            "kendalls_w": None,
            "n": n,
            "warning": "Friedman requires at least two complete participants",
        }
    if all(np.array_equal(cols[0], col) for col in cols[1:]):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "kendalls_w": 0.0,
            "n": n,
            "warning": "All mechanism values are identical",
        }
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = friedmanchisquare(*cols)
        chi2, p = float(result.statistic), float(result.pvalue)
        return {
            "statistic": chi2,
            "p_value": p,
            "kendalls_w": chi2 / (n * 2),
            "n": n,
            "warnings": [str(item.message) for item in caught],
        }
    except (ValueError, FloatingPointError) as exc:
        return {
            "statistic": None,
            "p_value": None,
            "kendalls_w": None,
            "n": n,
            "warning": f"Friedman unavailable: {exc}",
        }


def _paired(
    participants: list[str],
    mapping: dict[tuple[str, str], float | None],
    warnings_out: list[str],
    label: str,
) -> tuple[list[str], list[np.ndarray]]:
    complete = [
        pid
        for pid in participants
        if all(mapping.get((pid, mech)) is not None for mech in EXPECTED_MECHANISMS)
    ]
    missing = [pid for pid in participants if pid not in complete]
    if missing:
        warnings_out.append(
            f"{label}: omitted from inference due to missing paired observations: {missing}"
        )
    cols = [
        np.asarray([mapping[(pid, mech)] for pid in complete], dtype=float)
        for mech in EXPECTED_MECHANISMS
    ]
    return complete, cols


def _finish_metric(
    name: str,
    unit: str,
    direction: str,
    descriptive: dict[str, Any],
    n: int,
    cols: list[np.ndarray],
    warnings_out: list[str],
    *,
    contrast: str | None = None,
) -> dict[str, Any]:
    omnibus = _friedman(cols)
    omnibus["significant"] = None if omnibus["p_value"] is None else omnibus["p_value"] < 0.05
    pairs = []
    for first_name, second_name in _PAIRS:
        first = EXPECTED_MECHANISMS.index(first_name)
        second = EXPECTED_MECHANISMS.index(second_name)
        comparison = _wilcoxon(cols[first], cols[second])
        comparison.update({"first": first_name, "second": second_name})
        if len(cols[first]) < 2:
            comparison.update(
                {
                    "p_raw": None,
                    "p_adjusted": None,
                    "effect_size": None,
                    "significant": None,
                    "warning": "Wilcoxon requires at least two complete participants",
                }
            )
        else:
            comparison["p_adjusted"] = (
                min(1.0, comparison["p_raw"] * 3) if comparison["p_raw"] is not None else None
            )
            comparison["significant"] = (
                comparison["p_adjusted"] < 0.05 if comparison["p_adjusted"] is not None else None
            )
        pairs.append(comparison)
    metric = {
        "name": name,
        "unit": unit,
        "direction": direction,
        "n": n,
        "descriptive": descriptive,
        "friedman": omnibus,
        "pairwise": pairs,
        "pairwise_family": {
            "correction": "Bonferroni",
            "comparisons": 3,
            "adjusted_p_used_for_significance": True,
        },
    }
    if contrast:
        metric["contrast"] = contrast
    return metric


def _rq1_metric(
    rows: list[dict[str, str]],
    name: str,
    unit: str,
    direction: str,
    participants: list[str],
    warning_list: list[str],
) -> dict[str, Any]:
    values = {
        (row["participant_id"], row["mechanism"]): _num(
            row[name], f"{row['participant_id']}/{row['mechanism']}/{name}"
        )
        for row in rows
    }
    complete, cols = _paired(participants, values, warning_list, name)
    descriptive = {
        mech: _desc(
            [value for pid in participants if (value := values.get((pid, mech))) is not None]
        )
        for mech in EXPECTED_MECHANISMS
    }
    return _finish_metric(name, unit, direction, descriptive, len(complete), cols, warning_list)


def _rq2_metric(
    rows: list[dict[str, str]],
    name: str,
    unit: str,
    direction: str,
    participants: list[str],
    warning_list: list[str],
) -> dict[str, Any]:
    raw = {
        (row["participant_id"], row["mechanism"], row["char_type"]): _num(
            row[name], f"{row['participant_id']}/{row['mechanism']}/{row['char_type']}/{name}"
        )
        for row in rows
    }
    differences: dict[tuple[str, str], float | None] = {}
    descriptive: dict[str, Any] = {}
    for mech in EXPECTED_MECHANISMS:
        vals = []
        for pid in participants:
            single, multi = raw.get((pid, mech, "single")), raw.get((pid, mech, "multi"))
            diff = None if single is None or multi is None else multi - single
            differences[(pid, mech)] = diff
            if diff is not None:
                vals.append(diff)
        descriptive[mech] = _desc(vals)
    complete, cols = _paired(participants, differences, warning_list, f"RQ2 {name} multi-single")
    return _finish_metric(
        name,
        unit,
        direction,
        descriptive,
        len(complete),
        cols,
        warning_list,
        contrast="multi - single",
    )


def analyze_experiment(
    participant_mechanism_csv: str | Path,
    chartype_csv: str | Path,
    *,
    config: AppConfig | None = None,
    alpha: float = 0.05,
) -> StatisticsResult:
    """Read #27 summary CSVs and analyze complete paired participant observations."""
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and in (0, 1)")
    config = config or load_config()
    pm_path, ct_path = Path(participant_mechanism_csv), Path(chartype_csv)
    pm = _read_rows(pm_path, PARTICIPANT_MECHANISM_COLUMNS, False)
    ct = _read_rows(ct_path, PARTICIPANT_MECHANISM_CHARTYPE_COLUMNS, True)
    participants = sorted({row["participant_id"] for row in pm})
    if not participants:
        raise ValueError("participant-mechanism CSV contains no participant observations")
    ctpids = {row["participant_id"] for row in ct}
    if set(participants) != ctpids:
        mechanism_only = sorted(set(participants) - ctpids)
        chartype_only = sorted(ctpids - set(participants))
        raise ValueError(
            "participant mismatch between inputs: "
            f"mechanism_only={mechanism_only}, chartype_only={chartype_only}"
        )
    for pid in participants:
        mechanisms = {row["mechanism"] for row in pm if row["participant_id"] == pid}
        if mechanisms != set(EXPECTED_MECHANISMS):
            raise ValueError(f"participant {pid!r} missing mechanism observations")
    ranks_by_pid: dict[str, set[int]] = {}
    invalid_ranks: dict[str, list[float | None]] = {}
    for pid in participants:
        participant_ranks = [
            _num(row["preference_rank"], f"{pid}/preference_rank")
            for row in pm
            if row["participant_id"] == pid
        ]
        valid_integral_ranks = len(participant_ranks) == 3 and all(
            value is not None and value.is_integer() and 1 <= value <= 3
            for value in participant_ranks
        )
        if valid_integral_ranks:
            ranks_by_pid[pid] = {int(value) for value in participant_ranks if value is not None}
        if not valid_integral_ranks or ranks_by_pid.get(pid) != {1, 2, 3}:
            invalid_ranks[pid] = participant_ranks
    if invalid_ranks:
        raise ValueError(
            "preference_rank must be an integral permutation of 1, 2, 3 per participant: "
            f"{invalid_ranks}"
        )
    warning_list: list[str] = []
    rq1 = {
        name: _rq1_metric(pm, name, unit, direction, participants, warning_list)
        for name, (unit, direction) in _RQ1.items()
    }
    rq2 = {
        name: _rq2_metric(ct, name, unit, direction, participants, warning_list)
        for name, (unit, direction) in _RQ2.items()
    }

    rq3: dict[str, Any] = {}
    # NASA-TLX total + six subscales and Borg are block-level repeated measures.
    for name in tuple(_RQ3)[:8]:
        unit, direction = _RQ3[name]
        rq3[name] = _rq1_metric(pm, name, unit, direction, participants, warning_list)
    sus_values: list[float] = []
    for pid in participants:
        vals = [
            _num(row["sus_score"], f"{pid}/sus_score") for row in pm if row["participant_id"] == pid
        ]
        if len(vals) != 3 or any(value is None for value in vals) or len(set(vals)) != 1:
            raise ValueError(
                "SUS score must be present and identical across three mechanism rows "
                f"for participant {pid!r}"
            )
        score = vals[0]
        assert score is not None
        sus_values.append(score)
    rq3["sus_score"] = {
        "name": "sus_score",
        "unit": _RQ3["sus_score"][0],
        "direction": _RQ3["sus_score"][1],
        "n": len(sus_values),
        "descriptive": {"all": _desc(sus_values)},
        "test": None,
        "test_reason": (
            "SUS is session-level and repeated by the aggregator; a within-participant "
            "mechanism comparison is not valid."
        ),
    }
    preference = _rq1_metric(
        pm, "preference_rank", *_RQ3["preference_rank"], participants, warning_list
    )
    preference["ordinal_method"] = (
        "Friedman test on participant mechanism ranks with paired Wilcoxon post-hoc"
    )
    preference["descriptive_counts"] = dict(
        sorted(
            Counter(
                str(int(_num(row["preference_rank"], "preference_rank") or 0)) for row in pm
            ).items()
        )
    )
    rq3["preference_rank"] = preference
    # Significance uses caller alpha, not a hard-coded threshold.
    for section in (rq1, rq2, rq3):
        for metric in section.values():
            if "friedman" not in metric:
                continue
            p = metric["friedman"]["p_value"]
            metric["friedman"]["significant"] = None if p is None else p < alpha
            metric["pairwise_family"].update({"alpha": alpha})
            for pair in metric["pairwise"]:
                pair["significant"] = (
                    None if pair["p_adjusted"] is None else pair["p_adjusted"] < alpha
                )
    result = StatisticsResult(
        participant_count=len(participants),
        research_questions={
            "rq1": {"question": "Differences among mechanisms", "metrics": rq1},
            "rq2": {"question": "Mechanism differences in Multi - Single outcomes", "metrics": rq2},
            "rq3": {"question": "Workload, fatigue, usability, and preference", "metrics": rq3},
        },
        warnings=tuple(warning_list),
        metadata={
            "schema_version": _SCHEMA_VERSION,
            "source": {"participant_mechanism_csv": str(pm_path), "chartype_csv": str(ct_path)},
            "participant_id_alignment": "paired by exact participant_id; no imputation",
            "mechanism_order": list(EXPECTED_MECHANISMS),
            "quantile_method": "NumPy linear (Hyndman-Fan type 7)",
            "standard_deviation": "sample SD (ddof=1), null for N<2",
            "effect_size": "matched-pairs rank-biserial correlation, first condition minus second",
            "multiple_comparisons": (
                "Bonferroni within each outcome's three post-hoc comparisons; no second adjustment"
            ),
            "alpha": alpha,
            "scipy_version": scipy.__version__,
            "evaluation_characters": list(config.experiment.evaluation_characters),
            "metric_directions": {
                **{key: value[1] for key, value in _RQ1.items()},
                **{key: value[1] for key, value in _RQ3.items()},
            },
        },
    )
    return result


def result_to_dict(result: StatisticsResult) -> dict[str, Any]:
    """Return the stable schema used by JSON output and downstream Issue #29."""
    return {
        "schema_version": _SCHEMA_VERSION,
        "participant_count": result.participant_count,
        "research_questions": result.research_questions,
        "warnings": list(result.warnings),
        "metadata": result.metadata,
    }


def _format_descriptive(groups: dict[str, Any]) -> str:
    return "; ".join(
        f"{group}: N={stats['n']}, mean={stats['mean']}, SD={stats['sd']}, "
        f"median={stats['median']}, Q1={stats['q1']}, Q3={stats['q3']}, IQR={stats['iqr']}"
        for group, stats in groups.items()
    )


def _format_pairwise(comparisons: list[dict[str, Any]]) -> str:
    return "; ".join(
        f"{item['first']} vs {item['second']}: p_raw={item['p_raw']}, "
        f"p_adjusted={item['p_adjusted']}, r_rb={item['effect_size']}"
        for item in comparisons
    )


def _markdown(result: StatisticsResult) -> str:
    data = result_to_dict(result)
    lines = ["# Statistical results", "", f"Participants: {result.participant_count}", ""]
    for key, section in data["research_questions"].items():
        lines.extend(
            [
                f"## {key.upper()}: {section['question']}",
                "",
                "| Metric | Unit | N | Descriptives | Friedman χ² | p | Kendall's W | "
                "Paired post-hoc (raw p / adjusted p / r_rb) |",
                "|---|---|---:|---|---:|---:|---:|---|",
            ]
        )
        for name, metric in section["metrics"].items():
            test = metric.get("friedman") or {}
            posthoc = (
                _format_pairwise(metric["pairwise"]) if metric.get("pairwise") else "Not applicable"
            )
            lines.append(
                f"| {name} | {metric['unit']} | {metric.get('n', '')} | "
                f"{_format_descriptive(metric.get('descriptive', {}))} | "
                f"{test.get('statistic', '')} | {test.get('p_value', '')} | "
                f"{test.get('kendalls_w', '')} | {posthoc} |"
            )
        if "test_reason" in section["metrics"].get("sus_score", {}):
            lines.extend(["", section["metrics"]["sus_score"]["test_reason"]])
        lines.append("")
    if result.warnings:
        lines.extend(["## Warnings", "", *[f"- {warning}" for warning in result.warnings], ""])
    return "\n".join(lines)


def _latex_escape(value: str) -> str:
    return (
        value.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _latex(result: StatisticsResult) -> str:
    row_end = chr(92) * 2
    lines = [
        r"\begin{tabular}{llrllrrrrr}",
        r"\hline",
        "RQ & Metric & N & Group & Mean & SD & Median & Q1 & Q3 & IQR " + row_end,
        r"\hline",
    ]
    for key, section in result.research_questions.items():
        for name, metric in section["metrics"].items():
            for group, stats in metric.get("descriptive", {}).items():
                cells = [
                    key.upper(),
                    name,
                    str(stats["n"]),
                    group,
                    str(stats["mean"] if stats["mean"] is not None else "--"),
                    str(stats["sd"] if stats["sd"] is not None else "--"),
                    str(stats["median"] if stats["median"] is not None else "--"),
                    str(stats["q1"] if stats["q1"] is not None else "--"),
                    str(stats["q3"] if stats["q3"] is not None else "--"),
                    str(stats["iqr"] if stats["iqr"] is not None else "--"),
                ]
                row = " & ".join(_latex_escape(cell) for cell in cells)
                lines.append(row + " " + row_end)
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            "",
            r"\begin{tabular}{llrrrp{9cm}}",
            r"\hline",
            "RQ & Metric & Friedman chi2 & p & Kendall W & Pairwise tests "
            "(raw p, adjusted p, rank-biserial effect) " + row_end,
            r"\hline",
        ]
    )
    for key, section in result.research_questions.items():
        for name, metric in section["metrics"].items():
            test = metric.get("friedman") or {}
            pairwise = _format_pairwise(metric.get("pairwise", [])) or "Not applicable"
            cells = [
                key.upper(),
                name,
                str(test.get("statistic") if test.get("statistic") is not None else "--"),
                str(test.get("p_value") if test.get("p_value") is not None else "--"),
                str(test.get("kendalls_w") if test.get("kendalls_w") is not None else "--"),
                pairwise,
            ]
            row = " & ".join(_latex_escape(cell) for cell in cells)
            lines.append(row + " " + row_end)
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def write_stats_reports(
    result: StatisticsResult, output_dir: str | Path
) -> tuple[Path, Path, Path]:
    """Write JSON, Markdown and LaTeX reports and return their paths."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = (
        directory / "stats_results.json",
        directory / "results_tables.md",
        directory / "results_tables.tex",
    )
    paths[0].write_text(
        json.dumps(result_to_dict(result), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    paths[1].write_text(_markdown(result), encoding="utf-8")
    paths[2].write_text(_latex(result), encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run participant-level experiment statistics")
    parser.add_argument("--participant-mechanism", required=True, type=Path)
    parser.add_argument("--chartype", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args(argv)
    try:
        result = analyze_experiment(args.participant_mechanism, args.chartype, alpha=args.alpha)
        for path in write_stats_reports(result, args.output_dir):
            print(path)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
