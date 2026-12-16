"""Scoring formulas, validated data models, and CSV I/O for Borg CR10, NASA-TLX, and SUS."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

NASA_TLX_SUBSCALES: Final[tuple[str, ...]] = (
    "mental",
    "physical",
    "temporal",
    "performance",
    "effort",
    "frustration",
)

VALID_MECHANISMS: Final[frozenset[str]] = frozenset({"M1", "M2", "M3"})

BLOCK_QUESTIONNAIRE_COLUMNS: Final[tuple[str, ...]] = (
    "participant_id",
    "order_group",
    "mechanism",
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
)

SESSION_SUMMARY_COLUMNS: Final[tuple[str, ...]] = (
    "participant_id",
    "sus_q1",
    "sus_q2",
    "sus_q3",
    "sus_q4",
    "sus_q5",
    "sus_q6",
    "sus_q7",
    "sus_q8",
    "sus_q9",
    "sus_q10",
    "sus_score",
    "rank_1st",
    "rank_2nd",
    "rank_3rd",
    "comment",
)

_FORMULA_PREFIXES: Final[tuple[str, ...]] = ("=", "+", "-", "@", "\t", "\r")


def _require_finite_range(value: float, low: float, high: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (low <= float(value) <= high)
    ):
        raise ValueError(f"{name} must be finite and in [{low}, {high}], got {value!r}")
    return float(value)


def _require_int_range(value: int, low: int, high: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
        raise ValueError(f"{name} must be an integer in [{low}, {high}], got {value!r}")
    return value


def _require_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _sanitize_csv_text(value: str) -> str:
    if value and value[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def compute_delta_borg(pre: float, post: float) -> float:
    """Compute Borg CR10 fatigue change (``post - pre``) after validating ``[0.0, 10.0]``."""
    v_pre = _require_finite_range(pre, 0.0, 10.0, "borg_pre")
    v_post = _require_finite_range(post, 0.0, 10.0, "borg_post")
    return v_post - v_pre


def compute_nasa_tlx_total(subscales: Mapping[str, float]) -> float:
    """Compute unweighted NASA-TLX workload mean across all 6 subscales in ``[0.0, 100.0]``."""
    if not isinstance(subscales, Mapping):
        raise ValueError("subscales must be a mapping")
    expected = set(NASA_TLX_SUBSCALES)
    actual = set(subscales.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(str(k) for k in actual - expected)
        raise ValueError(f"Invalid NASA-TLX subscales: missing={missing}, unknown={unknown}")

    total = 0.0
    for key in NASA_TLX_SUBSCALES:
        total += _require_finite_range(subscales[key], 0.0, 100.0, f"nasa_{key}")
    return total / float(len(NASA_TLX_SUBSCALES))


def compute_sus_score(scores: Sequence[int]) -> float:
    """Compute standard Brooke (1996) SUS usability score in ``[0.0, 100.0]`` from 10 Likert items.

    Odd items (1-indexed 1, 3, 5, 7, 9) contribute ``x - 1``; even items (2, 4, 6, 8, 10)
    contribute ``5 - x``; the sum across all 10 items is multiplied by ``2.5``.
    """
    if isinstance(scores, (str, bytes)) or not isinstance(scores, Sequence) or len(scores) != 10:
        raise ValueError("SUS requires exactly 10 integer scores in [1, 5]")

    points = 0
    for idx, raw in enumerate(scores):
        item_score = _require_int_range(raw, 1, 5, f"sus_q{idx + 1}")
        is_odd_item = (idx % 2) == 0
        points += (item_score - 1) if is_odd_item else (5 - item_score)
    return float(points) * 2.5


def validate_mechanism_ranking(
    rank_1st: str,
    rank_2nd: str,
    rank_3rd: str,
) -> tuple[str, str, str]:
    """Validate that ``(rank_1st, rank_2nd, rank_3rd)`` is a strict permutation of M1, M2, M3."""
    ranking = (rank_1st, rank_2nd, rank_3rd)
    for label in ranking:
        if not isinstance(label, str) or label not in VALID_MECHANISMS:
            raise ValueError(
                f"Mechanism rank must be one of {sorted(VALID_MECHANISMS)}, got {label!r}"
            )
    if len(set(ranking)) != len(VALID_MECHANISMS):
        raise ValueError(f"Mechanism ranking must not contain duplicates, got {ranking!r}")
    return ranking


@dataclass(frozen=True)
class BlockQuestionnaireResponse:
    """Validated Borg CR10 + NASA-TLX questionnaire response for one experimental block."""

    participant_id: str
    order_group: str
    mechanism: str
    borg_pre: float
    borg_post: float
    nasa_mental: float
    nasa_physical: float
    nasa_temporal: float
    nasa_performance: float
    nasa_effort: float
    nasa_frustration: float

    def __post_init__(self) -> None:
        _require_non_empty_str(self.participant_id, "participant_id")
        _require_non_empty_str(self.order_group, "order_group")
        if not isinstance(self.mechanism, str) or self.mechanism not in VALID_MECHANISMS:
            raise ValueError(
                f"mechanism must be one of {sorted(VALID_MECHANISMS)}, got {self.mechanism!r}"
            )
        object.__setattr__(
            self, "borg_pre", _require_finite_range(self.borg_pre, 0.0, 10.0, "borg_pre")
        )
        object.__setattr__(
            self, "borg_post", _require_finite_range(self.borg_post, 0.0, 10.0, "borg_post")
        )
        for key in NASA_TLX_SUBSCALES:
            attr = f"nasa_{key}"
            object.__setattr__(
                self, attr, _require_finite_range(getattr(self, attr), 0.0, 100.0, attr)
            )

    @property
    def delta_borg(self) -> float:
        """Return Borg CR10 fatigue increase (``borg_post - borg_pre``)."""
        return compute_delta_borg(self.borg_pre, self.borg_post)

    @property
    def nasa_tlx_total(self) -> float:
        """Return unweighted mean NASA-TLX workload score across all 6 subscales."""
        return compute_nasa_tlx_total(
            {
                "mental": self.nasa_mental,
                "physical": self.nasa_physical,
                "temporal": self.nasa_temporal,
                "performance": self.nasa_performance,
                "effort": self.nasa_effort,
                "frustration": self.nasa_frustration,
            }
        )

    def to_csv_row(self) -> dict[str, str | float]:
        """Serialize strictly to the 13-column ``block_questionnaires.csv`` schema."""
        return {
            "participant_id": _sanitize_csv_text(self.participant_id),
            "order_group": _sanitize_csv_text(self.order_group),
            "mechanism": self.mechanism,
            "borg_pre": round(self.borg_pre, 4),
            "borg_post": round(self.borg_post, 4),
            "delta_borg": round(self.delta_borg, 4),
            "nasa_mental": round(self.nasa_mental, 4),
            "nasa_physical": round(self.nasa_physical, 4),
            "nasa_temporal": round(self.nasa_temporal, 4),
            "nasa_performance": round(self.nasa_performance, 4),
            "nasa_effort": round(self.nasa_effort, 4),
            "nasa_frustration": round(self.nasa_frustration, 4),
            "nasa_tlx_total": round(self.nasa_tlx_total, 4),
        }

    @classmethod
    def from_csv_row(cls, row: Mapping[str, str]) -> BlockQuestionnaireResponse:
        """Parse and validate a ``BlockQuestionnaireResponse`` from a CSV row mapping."""
        return cls(
            participant_id=row["participant_id"],
            order_group=row["order_group"],
            mechanism=row["mechanism"],
            borg_pre=float(row["borg_pre"]),
            borg_post=float(row["borg_post"]),
            nasa_mental=float(row["nasa_mental"]),
            nasa_physical=float(row["nasa_physical"]),
            nasa_temporal=float(row["nasa_temporal"]),
            nasa_performance=float(row["nasa_performance"]),
            nasa_effort=float(row["nasa_effort"]),
            nasa_frustration=float(row["nasa_frustration"]),
        )


@dataclass(frozen=True)
class SessionSummaryResponse:
    """Validated post-session SUS + M1/M2/M3 preference ranking + qualitative comment."""

    participant_id: str
    sus_answers: tuple[int, ...]
    rank_1st: str
    rank_2nd: str
    rank_3rd: str
    comment: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str(self.participant_id, "participant_id")
        if isinstance(self.sus_answers, (str, bytes)) or not isinstance(self.sus_answers, Sequence):
            raise ValueError("sus_answers must be a sequence of 10 integers")
        normalized = tuple(
            _require_int_range(score, 1, 5, f"sus_q{idx + 1}")
            for idx, score in enumerate(self.sus_answers)
        )
        if len(normalized) != 10:
            raise ValueError(f"sus_answers must contain 10 items, got {len(normalized)}")
        object.__setattr__(self, "sus_answers", normalized)
        if not (self.rank_1st in VALID_MECHANISMS and self.rank_2nd == "" and self.rank_3rd == ""):
            validate_mechanism_ranking(self.rank_1st, self.rank_2nd, self.rank_3rd)
        if not isinstance(self.comment, str):
            raise ValueError("comment must be a string")

    @property
    def sus_score(self) -> float:
        """Return Brooke (1996) SUS usability score in ``[0.0, 100.0]``."""
        return compute_sus_score(self.sus_answers)

    def to_csv_row(self) -> dict[str, str | int | float]:
        """Serialize strictly to the 16-column ``session_summary.csv`` schema."""
        row: dict[str, str | int | float] = {
            "participant_id": _sanitize_csv_text(self.participant_id),
        }
        for idx, score in enumerate(self.sus_answers, start=1):
            row[f"sus_q{idx}"] = score
        row["sus_score"] = round(self.sus_score, 4)
        row["rank_1st"] = self.rank_1st
        row["rank_2nd"] = self.rank_2nd
        row["rank_3rd"] = self.rank_3rd
        row["comment"] = _sanitize_csv_text(self.comment)
        return row

    @classmethod
    def from_csv_row(cls, row: Mapping[str, str]) -> SessionSummaryResponse:
        """Parse and validate a ``SessionSummaryResponse`` from a CSV row mapping."""
        answers = tuple(int(row[f"sus_q{idx}"]) for idx in range(1, 11))
        return cls(
            participant_id=row["participant_id"],
            sus_answers=answers,
            rank_1st=row["rank_1st"],
            rank_2nd=row["rank_2nd"],
            rank_3rd=row["rank_3rd"],
            comment=row["comment"],
        )


def _append_csv_row(
    path: Path | str,
    columns: tuple[str, ...],
    row: Mapping[str, Any],
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing_has_data = destination.exists() and destination.stat().st_size > 0
    needs_leading_newline = False
    if existing_has_data:
        with destination.open("r", encoding="utf-8", newline="") as reader_file:
            existing_header = next(csv.reader(reader_file), None)
        if existing_header != list(columns):
            raise ValueError(
                f"Existing CSV header {existing_header!r} does not match expected {list(columns)!r}"
            )
        with destination.open("rb") as tail_file:
            tail_file.seek(-1, 2)
            needs_leading_newline = tail_file.read(1) != b"\n"

    with destination.open("a", encoding="utf-8", newline="") as handle:
        if needs_leading_newline:
            handle.write("\n")
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="raise")
        if not existing_has_data:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
    return destination


def _read_csv_rows(path: Path | str, columns: tuple[str, ...]) -> list[dict[str, str]]:
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(columns):
            raise ValueError(
                f"CSV header {reader.fieldnames!r} in {source} does not match "
                f"expected schema {list(columns)!r}"
            )
        return list(reader)


def append_block_questionnaire(
    path: Path | str,
    response: BlockQuestionnaireResponse,
) -> Path:
    """Append one ``BlockQuestionnaireResponse`` to CSV, writing header if new, and flush."""
    return _append_csv_row(path, BLOCK_QUESTIONNAIRE_COLUMNS, response.to_csv_row())


def read_block_questionnaires(path: Path | str) -> list[BlockQuestionnaireResponse]:
    """Read and validate all rows from ``block_questionnaires.csv``."""
    return [
        BlockQuestionnaireResponse.from_csv_row(row)
        for row in _read_csv_rows(path, BLOCK_QUESTIONNAIRE_COLUMNS)
    ]


def append_session_summary(
    path: Path | str,
    response: SessionSummaryResponse,
) -> Path:
    """Append one ``SessionSummaryResponse`` to CSV, writing header if new, and flush."""
    return _append_csv_row(path, SESSION_SUMMARY_COLUMNS, response.to_csv_row())


def read_session_summaries(path: Path | str) -> list[SessionSummaryResponse]:
    """Read and validate all rows from ``session_summary.csv``."""
    return [
        SessionSummaryResponse.from_csv_row(row)
        for row in _read_csv_rows(path, SESSION_SUMMARY_COLUMNS)
    ]
