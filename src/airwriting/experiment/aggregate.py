"""Aggregation, integrity validation, and N=12 synthetic generator for HCI experiment CSVs."""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from airwriting.config import AppConfig, load_config
from airwriting.experiment.questionnaires import (
    BLOCK_QUESTIONNAIRE_COLUMNS,
    SESSION_SUMMARY_COLUMNS,
    BlockQuestionnaireResponse,
    SessionSummaryResponse,
    append_block_questionnaire,
    append_session_summary,
)
from airwriting.experiment.schedule import generate_participant_schedule
from airwriting.experiment.telemetry import (
    TELEMETRY_CSV_COLUMNS,
    TelemetryCsvWriter,
    TrialRecord,
)

EXPECTED_MECHANISMS: Final[tuple[str, ...]] = ("M1", "M2", "M3")
_MECHANISM_ALIASES: Final[dict[str, str]] = {
    "M1": "M1",
    "M1_dwell": "M1",
    "M2": "M2",
    "M2_gesture": "M2",
    "M3": "M3",
    "M3_spacebar": "M3",
}
_FORMULA_PREFIXES: Final[tuple[str, ...]] = ("=", "+", "-", "@", "\t", "\r")

PARTICIPANT_MECHANISM_COLUMNS: Final[tuple[str, ...]] = (
    "participant_id",
    "order_group",
    "mechanism",
    "task_time_mean_s",
    "task_time_median_s",
    "success_stroke_time_mean_s",
    "success_stroke_time_median_s",
    "completion_rate_pct",
    "false_start_total",
    "auto_false_start_total",
    "obs_false_start_total",
    "false_end_total",
    "auto_false_end_total",
    "obs_false_end_total",
    "rewrite_count_total",
    "borg_pre",
    "borg_post",
    "delta_borg",
    "nasa_mental",
    "nasa_physical",
    "nasa_temporal",
    "nasa_performance",
    "nasa_effort",
    "nasa_frustration",
    "nasa_tlx_total",
    "sus_score",
    "preference_rank",
)

PARTICIPANT_MECHANISM_CHARTYPE_COLUMNS: Final[tuple[str, ...]] = (
    "participant_id",
    "order_group",
    "mechanism",
    "char_type",
    "trial_count",
    "task_time_mean_s",
    "task_time_median_s",
    "success_stroke_time_mean_s",
    "success_stroke_time_median_s",
    "completion_rate_pct",
    "false_start_total",
    "auto_false_start_total",
    "obs_false_start_total",
    "false_end_total",
    "auto_false_end_total",
    "obs_false_end_total",
    "rewrite_count_total",
)


@dataclass(frozen=True)
class IntegrityIssue:
    """One data-integrity warning discovered while validating telemetry and questionnaires."""

    code: str
    message: str
    participant_id: str = ""
    mechanism: str = ""


@dataclass(frozen=True)
class AggregationResult:
    """Outputs and integrity findings produced by ``aggregate_experiment_data``."""

    participant_mechanism_path: Path
    chartype_path: Path
    participant_count: int
    official_trial_count: int
    issues: tuple[IntegrityIssue, ...]


@dataclass(frozen=True)
class SyntheticDatasetResult:
    """Summary of synthetic CSV files generated for end-to-end pipeline verification."""

    output_dir: Path
    telemetry_path: Path
    block_questionnaires_path: Path
    session_summary_path: Path
    participant_count: int
    trial_count: int
    block_questionnaire_count: int
    session_summary_count: int


@dataclass(frozen=True)
class _ParsedTrial:
    participant_id: str
    order_group: str
    mechanism: str
    code_index: int
    char_target: str
    char_type: str
    task_time_s: float
    success_stroke_time_s: float
    task_completed: bool
    rewrite_count: int
    auto_false_start: int
    obs_false_start: int
    auto_false_end: int
    obs_false_end: int


def _sanitize_csv_text(value: str) -> str:
    if value and value[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def _normalize_mechanism_id(raw: str) -> str:
    cleaned = raw.strip()
    return _MECHANISM_ALIASES.get(cleaned, cleaned)


def _ordered_keys(observed: Iterable[str], preferred: Sequence[str]) -> list[str]:
    obs_set = set(observed)
    return [key for key in preferred if key in obs_set] + sorted(obs_set - set(preferred))


def _parse_bool(raw: str, context: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"{context}: invalid boolean value {raw!r}")


def _parse_non_negative_float(raw: str, field: str, context: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{context}: invalid float for {field!r}: {raw!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{context}: {field!r} must be finite and >= 0.0, got {value!r}")
    return value


def _parse_non_negative_int(raw: str, field: str, context: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{context}: invalid int for {field!r}: {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{context}: {field!r} must be >= 0, got {value!r}")
    return value


def _participant_sort_key(participant_id: str) -> tuple[int, str]:
    suffix = participant_id[1:] if participant_id.startswith("P") else participant_id
    if suffix.isdigit():
        return (0, f"{int(suffix):06d}")
    return (1, participant_id)


def _is_ignored_csv(path: Path) -> bool:
    lower_name = path.name.lower()
    if "warmup" in lower_name or "warm_up" in lower_name:
        return True
    return lower_name in {
        "by_participant_mechanism.csv",
        "by_participant_mechanism_chartype.csv",
    }


def _parse_telemetry_row(row: Mapping[str, str], context: str) -> _ParsedTrial:
    if None in row or any(val is None for val in row.values()):
        raise ValueError(f"{context}: malformed or truncated CSV row")
    code_index = _parse_non_negative_int(row["code_index"], "code_index", context)
    return _ParsedTrial(
        participant_id=row["participant_id"].strip(),
        order_group=row["order_group"].strip(),
        mechanism=_normalize_mechanism_id(row["mechanism"]),
        code_index=code_index,
        char_target=row["char_target"].strip(),
        char_type=row["char_type"].strip(),
        task_time_s=_parse_non_negative_float(row["task_time_s"], "task_time_s", context),
        success_stroke_time_s=_parse_non_negative_float(
            row["success_stroke_time_s"], "success_stroke_time_s", context
        ),
        task_completed=_parse_bool(row["task_completed"], context),
        rewrite_count=_parse_non_negative_int(row["rewrite_count"], "rewrite_count", context),
        auto_false_start=_parse_non_negative_int(
            row["auto_false_start"], "auto_false_start", context
        ),
        obs_false_start=_parse_non_negative_int(row["obs_false_start"], "obs_false_start", context),
        auto_false_end=_parse_non_negative_int(row["auto_false_end"], "auto_false_end", context),
        obs_false_end=_parse_non_negative_int(row["obs_false_end"], "obs_false_end", context),
    )


def _discover_inputs(
    input_dir: Path,
) -> tuple[
    list[_ParsedTrial],
    list[BlockQuestionnaireResponse],
    list[SessionSummaryResponse],
    list[IntegrityIssue],
]:
    trials: list[_ParsedTrial] = []
    block_q: list[BlockQuestionnaireResponse] = []
    session_s: list[SessionSummaryResponse] = []
    issues: list[IntegrityIssue] = []

    for csv_path in sorted(input_dir.rglob("*.csv")):
        if _is_ignored_csv(csv_path):
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
            if header == list(TELEMETRY_CSV_COLUMNS):
                for line_no, row in enumerate(reader, start=2):
                    trial = _parse_telemetry_row(row, f"{csv_path.name}:{line_no}")
                    if trial.code_index <= 0:
                        issues.append(
                            IntegrityIssue(
                                code="warmup_in_official_csv",
                                message=(
                                    f"Excluded warm-up row (code_index={trial.code_index}) in "
                                    f"official telemetry file {csv_path.name}"
                                ),
                                participant_id=trial.participant_id,
                                mechanism=trial.mechanism,
                            )
                        )
                        continue
                    trials.append(trial)
            elif header == list(BLOCK_QUESTIONNAIRE_COLUMNS):
                for line_no, row in enumerate(reader, start=2):
                    if None in row or any(val is None for val in row.values()):
                        raise ValueError(f"{csv_path.name}:{line_no}: malformed CSV row")
                    block_q.append(BlockQuestionnaireResponse.from_csv_row(row))
            elif header == list(SESSION_SUMMARY_COLUMNS):
                for line_no, row in enumerate(reader, start=2):
                    if None in row or any(val is None for val in row.values()):
                        raise ValueError(f"{csv_path.name}:{line_no}: malformed CSV row")
                    session_s.append(SessionSummaryResponse.from_csv_row(row))
            else:
                issues.append(
                    IntegrityIssue(
                        code="unknown_csv_schema",
                        message=f"Ignored {csv_path.name}: header does not match known schemas",
                    )
                )

    return trials, block_q, session_s, issues


def _compute_behavior_metrics(rows: Sequence[_ParsedTrial]) -> dict[str, int | float | str]:
    if not rows:
        raise ValueError("Cannot compute behavioral metrics from empty trial slice")
    count = len(rows)
    task_times = [r.task_time_s for r in rows]
    success_times = [r.success_stroke_time_s for r in rows if r.task_completed]
    completed_count = sum(1 for r in rows if r.task_completed)
    auto_fs = sum(r.auto_false_start for r in rows)
    obs_fs = sum(r.obs_false_start for r in rows)
    auto_fe = sum(r.auto_false_end for r in rows)
    obs_fe = sum(r.obs_false_end for r in rows)
    rewrites = sum(r.rewrite_count for r in rows)

    return {
        "trial_count": count,
        "task_time_mean_s": round(statistics.fmean(task_times), 6),
        "task_time_median_s": round(statistics.median(task_times), 6),
        "success_stroke_time_mean_s": (
            round(statistics.fmean(success_times), 6) if success_times else ""
        ),
        "success_stroke_time_median_s": (
            round(statistics.median(success_times), 6) if success_times else ""
        ),
        "completion_rate_pct": round((completed_count / float(count)) * 100.0, 4),
        "false_start_total": auto_fs + obs_fs,
        "auto_false_start_total": auto_fs,
        "obs_false_start_total": obs_fs,
        "false_end_total": auto_fe + obs_fe,
        "auto_false_end_total": auto_fe,
        "obs_false_end_total": obs_fe,
        "rewrite_count_total": rewrites,
    }


def _preference_rank_for(summary: SessionSummaryResponse | None, mechanism: str) -> str:
    if summary is None:
        return ""
    for rank, chosen in enumerate(
        (summary.rank_1st, summary.rank_2nd, summary.rank_3rd),
        start=1,
    ):
        if chosen == mechanism:
            return str(rank)
    return ""


def _write_csv(
    path: Path,
    columns: tuple[str, ...],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        handle.flush()


def _validate_and_deduplicate_block(
    pid: str,
    mech: str,
    block_rows: Sequence[_ParsedTrial],
    expected_eval_chars: tuple[str, ...],
    issues: list[IntegrityIssue],
) -> list[_ParsedTrial]:
    expected_count = len(expected_eval_chars)
    expected_set = set(expected_eval_chars)
    if len(block_rows) != expected_count:
        issues.append(
            IntegrityIssue(
                code="trial_count_mismatch",
                message=(
                    f"{pid}/{mech}: expected {expected_count} official trials, "
                    f"found {len(block_rows)}"
                ),
                participant_id=pid,
                mechanism=mech,
            )
        )

    observed_chars = [r.char_target for r in block_rows]
    observed_set = set(observed_chars)
    missing_chars = [ch for ch in expected_eval_chars if ch not in observed_set]
    extra_chars = sorted(observed_set - expected_set)
    if missing_chars:
        issues.append(
            IntegrityIssue(
                code="missing_eval_chars",
                message=f"{pid}/{mech}: missing evaluation char(s): {missing_chars}",
                participant_id=pid,
                mechanism=mech,
            )
        )
    if extra_chars:
        issues.append(
            IntegrityIssue(
                code="unexpected_eval_chars",
                message=f"{pid}/{mech}: non-evaluation char(s) in telemetry: {extra_chars}",
                participant_id=pid,
                mechanism=mech,
            )
        )

    seen_chars: set[str] = set()
    unique_rows: list[_ParsedTrial] = []
    has_duplicates = False
    for row in block_rows:
        if row.char_target in seen_chars:
            has_duplicates = True
            continue
        seen_chars.add(row.char_target)
        unique_rows.append(row)
    if has_duplicates:
        issues.append(
            IntegrityIssue(
                code="duplicate_eval_chars",
                message=f"{pid}/{mech}: duplicate target characters in official block",
                participant_id=pid,
                mechanism=mech,
            )
        )

    distinct_orders = sorted({row.order_group for row in block_rows})
    if len(distinct_orders) > 1:
        issues.append(
            IntegrityIssue(
                code="order_group_mismatch",
                message=(
                    f"{pid}/{mech}: conflicting order_group values in telemetry: {distinct_orders}"
                ),
                participant_id=pid,
                mechanism=mech,
            )
        )
    return unique_rows


def _index_questionnaires(
    block_q_list: Sequence[BlockQuestionnaireResponse],
    session_s_list: Sequence[SessionSummaryResponse],
    telemetry_pids: set[str],
    issues: list[IntegrityIssue],
) -> tuple[dict[tuple[str, str], BlockQuestionnaireResponse], dict[str, SessionSummaryResponse]]:
    block_q_map: dict[tuple[str, str], BlockQuestionnaireResponse] = {}
    block_q_pids: set[str] = set()
    for block_entry in block_q_list:
        block_q_pids.add(block_entry.participant_id)
        key = (block_entry.participant_id, block_entry.mechanism)
        if key in block_q_map:
            issues.append(
                IntegrityIssue(
                    code="duplicate_block_questionnaire",
                    message=(
                        f"Duplicate block questionnaire for "
                        f"{block_entry.participant_id}/{block_entry.mechanism}"
                    ),
                    participant_id=block_entry.participant_id,
                    mechanism=block_entry.mechanism,
                )
            )
            continue
        block_q_map[key] = block_entry

    session_s_map: dict[str, SessionSummaryResponse] = {}
    for summary_entry in session_s_list:
        if summary_entry.participant_id in session_s_map:
            issues.append(
                IntegrityIssue(
                    code="duplicate_session_summary",
                    message=f"Duplicate session summary entry for {summary_entry.participant_id}",
                    participant_id=summary_entry.participant_id,
                )
            )
            continue
        session_s_map[summary_entry.participant_id] = summary_entry

    for pid in sorted(block_q_pids - telemetry_pids, key=_participant_sort_key):
        issues.append(
            IntegrityIssue(
                code="participant_mismatch",
                message=f"{pid} in block_questionnaires.csv but missing from telemetry CSV",
                participant_id=pid,
            )
        )
    for pid in sorted(set(session_s_map) - telemetry_pids, key=_participant_sort_key):
        issues.append(
            IntegrityIssue(
                code="participant_mismatch",
                message=f"{pid} in session_summary.csv but missing from telemetry CSV",
                participant_id=pid,
            )
        )
    return block_q_map, session_s_map


def _build_participant_mechanism_row(
    pid: str,
    order_group: str,
    mech: str,
    metrics: Mapping[str, int | float | str],
    bq: BlockQuestionnaireResponse | None,
    summary: SessionSummaryResponse | None,
) -> dict[str, Any]:
    bq_fields: dict[str, float | str] = (
        {
            "borg_pre": round(bq.borg_pre, 4),
            "borg_post": round(bq.borg_post, 4),
            "delta_borg": round(bq.delta_borg, 4),
            "nasa_mental": round(bq.nasa_mental, 4),
            "nasa_physical": round(bq.nasa_physical, 4),
            "nasa_temporal": round(bq.nasa_temporal, 4),
            "nasa_performance": round(bq.nasa_performance, 4),
            "nasa_effort": round(bq.nasa_effort, 4),
            "nasa_frustration": round(bq.nasa_frustration, 4),
            "nasa_tlx_total": round(bq.nasa_tlx_total, 4),
        }
        if bq is not None
        else {
            "borg_pre": "",
            "borg_post": "",
            "delta_borg": "",
            "nasa_mental": "",
            "nasa_physical": "",
            "nasa_temporal": "",
            "nasa_performance": "",
            "nasa_effort": "",
            "nasa_frustration": "",
            "nasa_tlx_total": "",
        }
    )
    return {
        "participant_id": _sanitize_csv_text(pid),
        "order_group": _sanitize_csv_text(order_group),
        "mechanism": _sanitize_csv_text(mech),
        "task_time_mean_s": metrics["task_time_mean_s"],
        "task_time_median_s": metrics["task_time_median_s"],
        "success_stroke_time_mean_s": metrics["success_stroke_time_mean_s"],
        "success_stroke_time_median_s": metrics["success_stroke_time_median_s"],
        "completion_rate_pct": metrics["completion_rate_pct"],
        "false_start_total": metrics["false_start_total"],
        "auto_false_start_total": metrics["auto_false_start_total"],
        "obs_false_start_total": metrics["obs_false_start_total"],
        "false_end_total": metrics["false_end_total"],
        "auto_false_end_total": metrics["auto_false_end_total"],
        "obs_false_end_total": metrics["obs_false_end_total"],
        "rewrite_count_total": metrics["rewrite_count_total"],
        **bq_fields,
        "sus_score": round(summary.sus_score, 4) if summary is not None else "",
        "preference_rank": _preference_rank_for(summary, mech),
    }


def aggregate_experiment_data(
    input_dir: Path | str,
    output_dir: Path | str,
    *,
    config: AppConfig | None = None,
) -> AggregationResult:
    """Aggregate raw telemetry and questionnaire CSVs into clean participant-level tables."""
    source_dir = Path(input_dir)
    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {source_dir}")

    dest_dir = Path(output_dir)
    selected_config = load_config() if config is None else config
    expected_eval_chars = tuple(selected_config.experiment.evaluation_characters)

    trials, block_q_list, session_s_list, issues = _discover_inputs(source_dir)
    if not trials:
        issues.append(
            IntegrityIssue(
                code="no_telemetry_data",
                message=f"No official telemetry trials found under {source_dir}",
            )
        )

    trials_by_pm: dict[tuple[str, str], list[_ParsedTrial]] = defaultdict(list)
    telemetry_pids: set[str] = set()
    for trial in trials:
        telemetry_pids.add(trial.participant_id)
        trials_by_pm[(trial.participant_id, trial.mechanism)].append(trial)

    block_q_map, session_s_map = _index_questionnaires(
        block_q_list, session_s_list, telemetry_pids, issues
    )

    pm_rows: list[dict[str, Any]] = []
    ct_rows: list[dict[str, Any]] = []
    sorted_pids = sorted(telemetry_pids, key=_participant_sort_key)
    dedup_trial_total = 0

    for pid in sorted_pids:
        if pid not in session_s_map:
            issues.append(
                IntegrityIssue(
                    code="missing_session_summary",
                    message=f"{pid}: missing post-session SUS & ranking entry",
                    participant_id=pid,
                )
            )

        observed_mechs = {m for p, m in trials_by_pm if p == pid}
        for expected_mech in EXPECTED_MECHANISMS:
            if expected_mech not in observed_mechs:
                issues.append(
                    IntegrityIssue(
                        code="missing_block",
                        message=f"{pid}: missing mechanism block {expected_mech}",
                        participant_id=pid,
                        mechanism=expected_mech,
                    )
                )

        summary = session_s_map.get(pid)
        participant_orders: set[str] = set()
        for mech in _ordered_keys(observed_mechs, EXPECTED_MECHANISMS):
            clean_rows = _validate_and_deduplicate_block(
                pid, mech, trials_by_pm[(pid, mech)], expected_eval_chars, issues
            )
            dedup_trial_total += len(clean_rows)
            order_group = clean_rows[0].order_group
            participant_orders.add(order_group)

            bq = block_q_map.get((pid, mech))
            if bq is None:
                issues.append(
                    IntegrityIssue(
                        code="missing_block_questionnaire",
                        message=f"{pid}/{mech}: missing Borg CR10 / NASA-TLX row",
                        participant_id=pid,
                        mechanism=mech,
                    )
                )
            elif bq.order_group != order_group:
                issues.append(
                    IntegrityIssue(
                        code="order_group_mismatch",
                        message=(
                            f"{pid}/{mech}: telemetry order_group={order_group!r} != "
                            f"questionnaire order_group={bq.order_group!r}"
                        ),
                        participant_id=pid,
                        mechanism=mech,
                    )
                )

            metrics = _compute_behavior_metrics(clean_rows)
            pm_rows.append(
                _build_participant_mechanism_row(pid, order_group, mech, metrics, bq, summary)
            )

            rows_by_type: dict[str, list[_ParsedTrial]] = defaultdict(list)
            for row in clean_rows:
                rows_by_type[row.char_type].append(row)
            for char_type in _ordered_keys(rows_by_type, ("single", "multi")):
                ct_rows.append(
                    {
                        "participant_id": _sanitize_csv_text(pid),
                        "order_group": _sanitize_csv_text(order_group),
                        "mechanism": _sanitize_csv_text(mech),
                        "char_type": _sanitize_csv_text(char_type),
                        **_compute_behavior_metrics(rows_by_type[char_type]),
                    }
                )

        if len(participant_orders) > 1:
            issues.append(
                IntegrityIssue(
                    code="order_group_mismatch",
                    message=(
                        f"{pid}: inconsistent order_group across blocks: "
                        f"{sorted(participant_orders)}"
                    ),
                    participant_id=pid,
                )
            )

    pm_path = dest_dir / "by_participant_mechanism.csv"
    ct_path = dest_dir / "by_participant_mechanism_chartype.csv"
    _write_csv(pm_path, PARTICIPANT_MECHANISM_COLUMNS, pm_rows)
    _write_csv(ct_path, PARTICIPANT_MECHANISM_CHARTYPE_COLUMNS, ct_rows)

    return AggregationResult(
        participant_mechanism_path=pm_path,
        chartype_path=ct_path,
        participant_count=len(sorted_pids),
        official_trial_count=dedup_trial_total,
        issues=tuple(issues),
    )


def _synthetic_mechanism_profile(mechanism: str) -> dict[str, float]:
    """Return realistic baseline HCI profiles per mechanism (M3 fastest, M1 slowest)."""
    profiles: dict[str, dict[str, float]] = {
        "M1": {
            "base_time": 3.4,
            "fail_prob": 0.08,
            "rewrite_prob": 0.14,
            "fs_prob": 0.15,
            "fe_prob": 0.12,
            "borg_delta": 2.5,
            "nasa_base": 52.0,
        },
        "M2": {
            "base_time": 2.3,
            "fail_prob": 0.03,
            "rewrite_prob": 0.07,
            "fs_prob": 0.06,
            "fe_prob": 0.05,
            "borg_delta": 1.5,
            "nasa_base": 32.0,
        },
        "M3": {
            "base_time": 2.1,
            "fail_prob": 0.02,
            "rewrite_prob": 0.05,
            "fs_prob": 0.04,
            "fe_prob": 0.03,
            "borg_delta": 1.0,
            "nasa_base": 26.0,
        },
    }
    return profiles[mechanism]


def _clamp_nasa_value(base: float, rng: random.Random, low: float, high: float) -> float:
    return min(100.0, max(0.0, base + rng.uniform(low, high)))


def _make_synthetic_trial(
    pid: str,
    order_group: str,
    mechanism: str,
    code_index: int,
    ch: str,
    config: AppConfig,
    rng: random.Random,
    profile: Mapping[str, float],
) -> TrialRecord:
    char_type = config.characters.char_type(ch)
    expected_strokes = config.characters.expected_strokes(ch)
    multi_extra = 0.65 if char_type == "multi" else 0.0
    succ_t = max(0.6, profile["base_time"] + multi_extra + rng.gauss(0.0, 0.35))
    rewrites = 1 if rng.random() < profile["rewrite_prob"] else 0
    task_completed = rng.random() >= profile["fail_prob"]
    task_t = succ_t + (rewrites * rng.uniform(0.9, 1.8))
    auto_fs = 1 if rng.random() < profile["fs_prob"] else 0
    auto_fe = 1 if rng.random() < profile["fe_prob"] else 0
    return TrialRecord(
        participant_id=pid,
        order_group=order_group,
        mechanism=mechanism,
        code_index=code_index,
        char_target=ch,
        char_type=char_type,
        attempt_no=1 + rewrites,
        task_time_s=task_t,
        success_stroke_time_s=succ_t if task_completed else 0.0,
        predicted_top1=ch if task_completed else "?",
        confidence=round(
            rng.uniform(78.0, 98.0) if task_completed else rng.uniform(35.0, 62.0),
            2,
        ),
        is_correct=task_completed,
        task_completed=task_completed,
        rewrite_count=rewrites,
        auto_false_start=auto_fs,
        obs_false_start=1 if (auto_fs == 1 and rng.random() < 0.5) else 0,
        auto_false_end=auto_fe,
        obs_false_end=1 if (auto_fe == 1 and rng.random() < 0.5) else 0,
        num_strokes=expected_strokes,
        notes="synthetic",
        is_warmup=False,
    )


def generate_synthetic_dataset(
    output_dir: Path | str,
    *,
    num_participants: int = 12,
    seed: int = 42,
    config: AppConfig | None = None,
    overwrite: bool = False,
) -> SyntheticDatasetResult:
    """Generate a balanced synthetic HCI dataset (default N=12 -> 576 official trials)."""
    if (
        isinstance(num_participants, bool)
        or not isinstance(num_participants, int)
        or num_participants < 1
    ):
        raise ValueError(f"num_participants must be an integer >= 1, got {num_participants!r}")

    dest_dir = Path(output_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = dest_dir / "telemetry.csv"
    block_q_path = dest_dir / "block_questionnaires.csv"
    session_s_path = dest_dir / "session_summary.csv"

    for candidate in (telemetry_path, block_q_path, session_s_path):
        if candidate.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Output CSV already exists: {candidate}; pass overwrite=True to replace"
                )
            candidate.unlink()

    selected_config = load_config() if config is None else config
    rng = random.Random(seed)
    total_trials = 0
    total_block_q = 0

    with TelemetryCsvWriter(telemetry_path) as writer:
        for p_idx in range(1, num_participants + 1):
            pid = f"P{p_idx:02d}"
            schedule = generate_participant_schedule(pid, config=selected_config)
            order_str = str(schedule.order_group)

            for block in schedule.blocks:
                profile = _synthetic_mechanism_profile(block.mechanism)
                for code in block.codes:
                    for ch in code.chars:
                        writer.write_trial(
                            _make_synthetic_trial(
                                pid,
                                order_str,
                                block.mechanism,
                                code.code_index,
                                ch,
                                selected_config,
                                rng,
                                profile,
                            )
                        )
                        total_trials += 1

                borg_pre = round(min(4.0, max(0.5, 1.0 + 0.5 * (block.block_index - 1))), 1)
                borg_post = round(
                    min(10.0, borg_pre + profile["borg_delta"] + rng.choice((-0.5, 0.0, 0.5))),
                    1,
                )
                nasa_base = profile["nasa_base"]
                append_block_questionnaire(
                    block_q_path,
                    BlockQuestionnaireResponse(
                        participant_id=pid,
                        order_group=order_str,
                        mechanism=block.mechanism,
                        borg_pre=borg_pre,
                        borg_post=borg_post,
                        nasa_mental=_clamp_nasa_value(nasa_base, rng, -10.0, 12.0),
                        nasa_physical=_clamp_nasa_value(nasa_base + 5.0, rng, -10.0, 12.0),
                        nasa_temporal=_clamp_nasa_value(nasa_base - 5.0, rng, -10.0, 12.0),
                        nasa_performance=_clamp_nasa_value(nasa_base - 8.0, rng, -8.0, 10.0),
                        nasa_effort=_clamp_nasa_value(nasa_base + 4.0, rng, -10.0, 12.0),
                        nasa_frustration=_clamp_nasa_value(nasa_base - 6.0, rng, -8.0, 12.0),
                    ),
                )
                total_block_q += 1

            ranking = rng.choice([("M2", "M3", "M1"), ("M3", "M2", "M1"), ("M2", "M1", "M3")])
            sus_answers = tuple(
                rng.randint(3, 5) if (q_idx % 2 == 1) else rng.randint(1, 3)
                for q_idx in range(1, 11)
            )
            append_session_summary(
                session_s_path,
                SessionSummaryResponse(
                    participant_id=pid,
                    sus_answers=sus_answers,
                    rank_1st=ranking[0],
                    rank_2nd=ranking[1],
                    rank_3rd=ranking[2],
                    comment=f"Synthetic summary for {pid}",
                ),
            )

    return SyntheticDatasetResult(
        output_dir=dest_dir,
        telemetry_path=telemetry_path,
        block_questionnaires_path=block_q_path,
        session_summary_path=session_s_path,
        participant_count=num_participants,
        trial_count=total_trials,
        block_questionnaire_count=total_block_q,
        session_summary_count=num_participants,
    )


def _add_aggregate_args(target: argparse.ArgumentParser, *, suppress_defaults: bool) -> None:
    default_unset = argparse.SUPPRESS if suppress_defaults else None
    target.add_argument(
        "--input-dir",
        type=Path,
        default=default_unset,
        help="Directory containing telemetry and questionnaire CSV files.",
    )
    target.add_argument(
        "--output-dir",
        type=Path,
        default=default_unset,
        help="Directory to write by_participant_mechanism*.csv (defaults to --input-dir).",
    )
    strict_kwargs: dict[str, Any] = {"action": "store_true"}
    if suppress_defaults:
        strict_kwargs["default"] = argparse.SUPPRESS
    target.add_argument(
        "--strict",
        **strict_kwargs,
        help="Exit with non-zero status (2) if any data-integrity issue is detected.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate/validate experiment CSV logs or generate N=12 synthetic datasets.",
    )
    _add_aggregate_args(parser, suppress_defaults=False)
    subparsers = parser.add_subparsers(dest="command")

    gen_parser = subparsers.add_parser(
        "generate-synthetic",
        help="Generate synthetic N=12 telemetry and questionnaire CSV files.",
    )
    gen_parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where synthetic telemetry and questionnaire CSV files are written.",
    )
    gen_parser.add_argument(
        "--participants",
        type=int,
        default=12,
        help="Number of synthetic participants to generate (default: 12).",
    )
    gen_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible synthetic metrics (default: 42).",
    )
    gen_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing CSV files in --output-dir if present.",
    )

    agg_parser = subparsers.add_parser(
        "aggregate",
        help="Aggregate and validate raw CSV files into participant-level summaries.",
    )
    _add_aggregate_args(agg_parser, suppress_defaults=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: ``python -m airwriting.experiment.aggregate``."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "generate-synthetic":
        syn = generate_synthetic_dataset(
            args.output_dir,
            num_participants=args.participants,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        print(
            f"Generated synthetic dataset for {syn.participant_count} participants: "
            f"{syn.trial_count} trials, {syn.block_questionnaire_count} block questionnaires, "
            f"{syn.session_summary_count} session summaries in {syn.output_dir}"
        )
        return 0

    input_dir = getattr(args, "input_dir", None)
    if input_dir is None:
        parser.error("--input-dir is required when aggregating CSV files")

    raw_output_dir = getattr(args, "output_dir", None)
    out_dir = raw_output_dir if raw_output_dir is not None else input_dir
    result = aggregate_experiment_data(input_dir, out_dir)
    print(
        f"Aggregated {result.official_trial_count} official trials across "
        f"{result.participant_count} participant(s) -> "
        f"{result.participant_mechanism_path.name}, {result.chartype_path.name}"
    )
    if result.issues:
        for issue in result.issues:
            print(f"[INTEGRITY:{issue.code}] {issue.message}", file=sys.stderr)
        if getattr(args, "strict", False):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
