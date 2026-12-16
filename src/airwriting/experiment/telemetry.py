"""Automatic False Start / False End detector and real-time Telemetry CSV logger."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TextIO

from airwriting.config import AppConfig, load_config
from airwriting.core.trajectory import CharacterSample, Stroke, TrajectoryPoint
from airwriting.interaction.state_machine import InteractionSnapshot, InteractionState

TELEMETRY_CSV_COLUMNS: Final[tuple[str, ...]] = (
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
)


_FORMULA_PREFIXES: Final[tuple[str, ...]] = ("=", "+", "-", "@", "\t", "\r")


def _require_finite_bound(value: float, name: str, *, allow_zero: bool = False) -> float:
    invalid_bound = float(value) < 0.0 if allow_zero else float(value) <= 0.0
    cmp_label = ">= 0.0" if allow_zero else "> 0.0"
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or invalid_bound
    ):
        raise ValueError(f"{name} must be finite and {cmp_label}, got {value!r}")
    return float(value)


def _require_positive_finite(value: float, name: str) -> float:
    return _require_finite_bound(value, name, allow_zero=False)


def _require_non_negative_finite(value: float, name: str) -> float:
    return _require_finite_bound(value, name, allow_zero=True)


def _sanitize_csv_text(value: str) -> str:
    """Prefix dangerous leading formula characters to neutralize spreadsheet injection."""
    if value and value[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def _require_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_non_bool_int(value: int, minimum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class AnomalyDetectionConfig:
    """Thresholds controlling automatic False Start and False End detection."""

    min_stroke_length: float = 0.02
    min_stroke_duration_s: float = 0.08
    quick_undo_window_s: float = 1.5
    false_end_break_s: float = 0.3
    false_end_proximity: float = 0.05

    def __post_init__(self) -> None:
        _require_positive_finite(self.min_stroke_length, "min_stroke_length")
        _require_positive_finite(self.min_stroke_duration_s, "min_stroke_duration_s")
        _require_positive_finite(self.quick_undo_window_s, "quick_undo_window_s")
        _require_positive_finite(self.false_end_break_s, "false_end_break_s")
        _require_positive_finite(self.false_end_proximity, "false_end_proximity")

    @classmethod
    def from_app_config(cls, config: AppConfig) -> AnomalyDetectionConfig:
        """Create detector thresholds synchronized with ``config.experiment.false_end_break_s``."""
        return cls(false_end_break_s=float(config.experiment.false_end_break_s))


def stroke_path_length(stroke: Stroke) -> float:
    """Return total Euclidean path length of a single stroke in ROI coordinates."""
    if len(stroke.points) < 2:
        return 0.0
    return sum(
        math.hypot(next_pt.x - pt.x, next_pt.y - pt.y)
        for pt, next_pt in zip(stroke.points, stroke.points[1:], strict=False)
    )


def stroke_duration_s(stroke: Stroke) -> float:
    """Return elapsed seconds from the first to the last point in ``stroke``."""
    if len(stroke.points) < 2:
        return 0.0
    return max(0.0, float(stroke.points[-1].t - stroke.points[0].t))


def is_false_start_stroke(stroke: Stroke, cfg: AnomalyDetectionConfig) -> bool:
    """Return True if a completed stroke is too short or brief (accidental jitter tap)."""
    if not stroke.points:
        raise ValueError("stroke must contain at least one point")
    return (
        stroke_path_length(stroke) < cfg.min_stroke_length
        or stroke_duration_s(stroke) < cfg.min_stroke_duration_s
    )


def is_false_end_break(
    prev_stroke: Stroke,
    next_stroke: Stroke,
    cfg: AnomalyDetectionConfig,
) -> bool:
    """Return True when consecutive strokes break (< ``false_end_break_s``) at close endpoints."""
    if not prev_stroke.points or not next_stroke.points:
        raise ValueError("strokes must each contain at least one point")
    end_pt = prev_stroke.points[-1]
    start_pt = next_stroke.points[0]
    break_s = float(start_pt.t - end_pt.t)
    endpoint_dist = math.hypot(start_pt.x - end_pt.x, start_pt.y - end_pt.y)
    return 0.0 <= break_s < cfg.false_end_break_s and endpoint_dist < cfg.false_end_proximity


def is_premature_commit_false_end(
    num_strokes: int,
    expected_strokes: int,
    is_correct: bool,
) -> bool:
    """Return True if committing (>0 and < expected strokes) produced a wrong prediction."""
    return 0 < num_strokes < expected_strokes and not is_correct


@dataclass(frozen=True)
class TrialRecord:
    """Immutable telemetry record for a single completed trial matching the 20-column CSV."""

    participant_id: str
    order_group: str
    mechanism: str
    code_index: int
    char_target: str
    char_type: Literal["single", "multi"]
    attempt_no: int
    task_time_s: float
    success_stroke_time_s: float
    predicted_top1: str
    confidence: float
    is_correct: bool
    task_completed: bool
    rewrite_count: int
    auto_false_start: int
    obs_false_start: int
    auto_false_end: int
    obs_false_end: int
    num_strokes: int
    notes: str
    is_warmup: bool = False

    def to_csv_row(self) -> dict[str, str | int | float | bool]:
        """Serialize strictly the 20 official telemetry CSV columns in schema order."""
        return {
            "participant_id": _sanitize_csv_text(self.participant_id),
            "order_group": _sanitize_csv_text(self.order_group),
            "mechanism": _sanitize_csv_text(self.mechanism),
            "code_index": self.code_index,
            "char_target": self.char_target,
            "char_type": self.char_type,
            "attempt_no": self.attempt_no,
            "task_time_s": round(self.task_time_s, 6),
            "success_stroke_time_s": round(self.success_stroke_time_s, 6),
            "predicted_top1": _sanitize_csv_text(self.predicted_top1),
            "confidence": round(self.confidence, 4),
            "is_correct": self.is_correct,
            "task_completed": self.task_completed,
            "rewrite_count": self.rewrite_count,
            "auto_false_start": self.auto_false_start,
            "obs_false_start": self.obs_false_start,
            "auto_false_end": self.auto_false_end,
            "obs_false_end": self.obs_false_end,
            "num_strokes": self.num_strokes,
            "notes": _sanitize_csv_text(self.notes),
        }


@dataclass(frozen=True)
class _TrackedStroke:
    stroke: Stroke
    completed_at_s: float
    flagged_false_start: bool


class TrialTelemetryTracker:
    """Tracks per-trial stroke events, anomalies, timings, and facilitator observations."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        anomaly_config: AnomalyDetectionConfig | None = None,
    ) -> None:
        self._app_config = load_config() if config is None else config
        self._anomaly_cfg = (
            AnomalyDetectionConfig.from_app_config(self._app_config)
            if anomaly_config is None
            else anomaly_config
        )
        self._active = False
        self._reset_trial_state()

    def _reset_trial_state(self) -> None:
        self._participant_id = ""
        self._order_group = ""
        self._mechanism = ""
        self._code_index = 0
        self._char_target = ""
        self._char_type: Literal["single", "multi"] = "single"
        self._is_warmup = False
        self._trial_start_time_s = 0.0
        self._attempt_start_time_s = 0.0
        self._attempt_no = 1
        self._rewrite_count = 0
        self._auto_false_start = 0
        self._auto_false_end = 0
        self._obs_false_start = 0
        self._obs_false_end = 0
        self._attempt_committed = False
        self._strokes: list[_TrackedStroke] = []
        self._notes: list[str] = []

    def _require_active(self) -> None:
        if not self._active:
            raise ValueError("No trial is currently active; call start_trial() first")

    @property
    def is_trial_active(self) -> bool:
        """Return whether a trial is currently open for telemetry accumulation."""
        return self._active

    def start_trial(
        self,
        participant_id: str,
        order_group: str,
        mechanism: str,
        code_index: int,
        char_target: str,
        *,
        start_time_s: float,
        is_warmup: bool = False,
    ) -> None:
        """Begin tracking a new trial for ``char_target`` at monotonic ``start_time_s``."""
        if self._active:
            raise ValueError("A trial is already active; finish it before starting a new trial")

        pid = _require_non_empty_str(participant_id, "participant_id")
        og = _require_non_empty_str(order_group, "order_group")
        mech = _require_non_empty_str(mechanism, "mechanism")
        c_idx = _require_non_bool_int(code_index, 0, "code_index")
        target = _require_non_empty_str(char_target, "char_target")
        if target not in self._app_config.characters.expected_strokes_map:
            raise ValueError(f"Unknown target character label: {target!r}")
        t0 = _require_non_negative_finite(start_time_s, "start_time_s")

        self._reset_trial_state()
        self._participant_id = pid
        self._order_group = og
        self._mechanism = mech
        self._code_index = c_idx
        self._char_target = target
        self._char_type = self._app_config.characters.char_type(target)
        self._is_warmup = bool(is_warmup)
        self._trial_start_time_s = t0
        self._attempt_start_time_s = t0
        self._active = True

    def on_stroke_completed(self, stroke: Stroke, *, timestamp_s: float | None = None) -> None:
        """Record a completed stroke and evaluate immediate False Start / False End rules."""
        self._require_active()
        if not stroke.points:
            raise ValueError("Completed stroke must contain at least one point")
        completed_at = _require_non_negative_finite(
            float(stroke.points[-1].t) if timestamp_s is None else timestamp_s,
            "timestamp_s",
        )

        flagged_fs = False
        if is_false_start_stroke(stroke, self._anomaly_cfg):
            self._auto_false_start += 1
            flagged_fs = True

        if self._strokes and is_false_end_break(
            self._strokes[-1].stroke, stroke, self._anomaly_cfg
        ):
            self._auto_false_end += 1

        self._strokes.append(
            _TrackedStroke(
                stroke=stroke,
                completed_at_s=completed_at,
                flagged_false_start=flagged_fs,
            )
        )

    def _ingest_trailing_sample_strokes(
        self,
        strokes: tuple[Stroke, ...],
        *,
        timestamp_s: float | None = None,
    ) -> None:
        # Validate every incoming stroke before mutating tracker state.
        for stroke in strokes:
            if not stroke.points:
                raise ValueError("Each stroke in sample must contain at least one point")
            if timestamp_s is None:
                _require_non_negative_finite(float(stroke.points[-1].t), "stroke.points[-1].t")

        prev_count = len(self._strokes)
        if prev_count >= len(strokes):
            return
        rebase_offset = (
            self._strokes[0].stroke.points[0].t - strokes[0].points[0].t
            if strokes and prev_count > 0
            else 0.0
        )
        for stroke in strokes[prev_count:]:
            if abs(rebase_offset) > 1e-9:
                stroke = Stroke(
                    points=tuple(
                        TrajectoryPoint(x=pt.x, y=pt.y, t=pt.t + rebase_offset)
                        for pt in stroke.points
                    )
                )
            self.on_stroke_completed(stroke, timestamp_s=timestamp_s)

    def _flag_quick_cancel_if_applicable(self, timestamp_s: float) -> None:
        if not self._strokes:
            return
        latest = self._strokes[-1]
        elapsed = timestamp_s - latest.completed_at_s
        if (
            not latest.flagged_false_start
            and 0.0 <= elapsed < self._anomaly_cfg.quick_undo_window_s
        ):
            self._auto_false_start += 1

    def on_undo(self, *, timestamp_s: float) -> bool:
        """Handle Undo of the most recent completed stroke; returns True if a stroke was popped."""
        self._require_active()
        ts = _require_non_negative_finite(timestamp_s, "timestamp_s")
        if not self._strokes:
            return False
        self._flag_quick_cancel_if_applicable(ts)
        self._strokes.pop()
        return True

    def on_active_stroke_undo(self, stroke: Stroke, *, timestamp_s: float) -> None:
        """Count a cancelled active stroke without popping an unrelated completed stroke."""
        self._require_active()
        ts = _require_non_negative_finite(timestamp_s, "timestamp_s")
        if not isinstance(stroke, Stroke) or not stroke.points:
            raise ValueError("Cancelled active stroke must contain at least one point")
        if is_false_start_stroke(stroke, self._anomaly_cfg):
            self._auto_false_start += 1
            return
        elapsed = ts - stroke.points[-1].t
        if 0.0 <= elapsed < self._anomaly_cfg.quick_undo_window_s:
            self._auto_false_start += 1

    def on_clear(self, *, timestamp_s: float) -> None:
        """Handle Clear canvas, checking if a just-written stroke was abandoned immediately."""
        self._require_active()
        ts = _require_non_negative_finite(timestamp_s, "timestamp_s")
        self._flag_quick_cancel_if_applicable(ts)
        self._strokes.clear()

    def on_snapshot(self, snapshot: InteractionSnapshot, *, timestamp_s: float) -> None:
        """Sync stroke additions, undo, and clear directly from an ``InteractionSnapshot``."""
        self._require_active()
        ts = _require_non_negative_finite(timestamp_s, "timestamp_s")

        if snapshot.state == InteractionState.COMMITTED:
            if not self._attempt_committed:
                self._attempt_committed = True
                if snapshot.committed_sample is not None:
                    self._ingest_trailing_sample_strokes(
                        snapshot.committed_sample.strokes,
                        timestamp_s=ts,
                    )
            return

        # Ignore post-commit canvas reset frames arriving before finish_trial().
        if self._attempt_committed:
            return

        current_strokes = snapshot.completed_strokes
        prev_count = len(self._strokes)
        curr_count = len(current_strokes)

        common = 0
        limit = min(prev_count, curr_count)
        while common < limit and (
            self._strokes[common].stroke is current_strokes[common]
            or self._strokes[common].stroke == current_strokes[common]
        ):
            common += 1

        if common == prev_count and curr_count == prev_count:
            return
        if common < prev_count:
            if curr_count == 0:
                self.on_clear(timestamp_s=ts)
                return
            self._flag_quick_cancel_if_applicable(ts)
            del self._strokes[common:]
        for stroke in current_strokes[common:]:
            self.on_stroke_completed(stroke, timestamp_s=ts)

    def on_rewrite(self, *, timestamp_s: float) -> None:
        """Record facilitator retry (``R`` hotkey) and reset per-attempt timing and strokes."""
        self._require_active()
        ts = _require_non_negative_finite(timestamp_s, "timestamp_s")
        if ts < self._trial_start_time_s or ts < self._attempt_start_time_s:
            raise ValueError("on_rewrite timestamp_s cannot precede trial or attempt start time")
        self._flag_quick_cancel_if_applicable(ts)
        self._attempt_no += 1
        self._rewrite_count += 1
        self._attempt_start_time_s = ts
        self._attempt_committed = False
        self._strokes.clear()

    def add_observer_flag(self, flag: Literal["false_start", "false_end"]) -> None:
        """Accumulate a facilitator observation flag (``F1`` / ``F2``) on the active trial."""
        self._require_active()
        if flag == "false_start":
            self._obs_false_start += 1
        elif flag == "false_end":
            self._obs_false_end += 1
        else:
            raise ValueError(
                f"Unsupported observer flag {flag!r}; expected 'false_start'|'false_end'"
            )

    def append_note(self, note: str) -> None:
        """Append a non-empty facilitator note to the active trial."""
        self._require_active()
        if not isinstance(note, str):
            raise ValueError("note must be a string")
        cleaned = note.strip()
        if cleaned:
            self._notes.append(cleaned)

    def finish_trial(
        self,
        *,
        sample: CharacterSample | None,
        predicted_top1: str,
        confidence: float,
        is_correct: bool,
        task_completed: bool,
        end_time_s: float,
    ) -> TrialRecord:
        """Finalize the active trial, compute metrics, and return an immutable ``TrialRecord``."""
        self._require_active()
        t_end = _require_non_negative_finite(end_time_s, "end_time_s")
        if t_end < self._trial_start_time_s or t_end < self._attempt_start_time_s:
            raise ValueError("end_time_s cannot precede trial or attempt start time")
        conf = _require_non_negative_finite(confidence, "confidence")
        if conf > 100.0:
            raise ValueError(f"confidence must be in [0.0, 100.0], got {confidence!r}")
        if not isinstance(predicted_top1, str):
            raise ValueError("predicted_top1 must be a string")

        if sample is not None and sample.strokes:
            self._ingest_trailing_sample_strokes(sample.strokes)

        num_strokes = len(sample.strokes) if sample is not None else len(self._strokes)
        expected_strokes = self._app_config.characters.expected_strokes(self._char_target)
        if is_premature_commit_false_end(num_strokes, expected_strokes, bool(is_correct)):
            self._auto_false_end += 1

        task_time_s = t_end - self._trial_start_time_s
        success_stroke_time_s = (t_end - self._attempt_start_time_s) if task_completed else 0.0

        record = TrialRecord(
            participant_id=self._participant_id,
            order_group=self._order_group,
            mechanism=self._mechanism,
            code_index=self._code_index,
            char_target=self._char_target,
            char_type=self._char_type,
            attempt_no=self._attempt_no,
            task_time_s=task_time_s,
            success_stroke_time_s=success_stroke_time_s,
            predicted_top1=predicted_top1,
            confidence=conf,
            is_correct=bool(is_correct),
            task_completed=bool(task_completed),
            rewrite_count=self._rewrite_count,
            auto_false_start=self._auto_false_start,
            obs_false_start=self._obs_false_start,
            auto_false_end=self._auto_false_end,
            obs_false_end=self._obs_false_end,
            num_strokes=num_strokes,
            notes="; ".join(self._notes),
            is_warmup=self._is_warmup,
        )
        self._active = False
        self._reset_trial_state()
        return record


class TelemetryCsvWriter:
    """Append-safe CSV logger enforcing the exact 20-column schema and immediate ``flush()``."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        existing_has_data = self._path.exists() and self._path.stat().st_size > 0
        needs_leading_newline = False
        if existing_has_data:
            with self._path.open("r", encoding="utf-8", newline="") as reader_file:
                existing_header = next(csv.reader(reader_file), None)
            if existing_header != list(TELEMETRY_CSV_COLUMNS):
                raise ValueError(
                    f"Existing telemetry CSV header {existing_header!r} does not match "
                    f"expected 20-column schema {list(TELEMETRY_CSV_COLUMNS)!r}"
                )
            with self._path.open("rb") as tail_file:
                tail_file.seek(-1, 2)
                needs_leading_newline = tail_file.read(1) != b"\n"

        self._file: TextIO = self._path.open("a", encoding="utf-8", newline="")
        try:
            self._writer = csv.DictWriter(
                self._file,
                fieldnames=list(TELEMETRY_CSV_COLUMNS),
                extrasaction="raise",
            )
            if not existing_has_data:
                self._writer.writeheader()
                self._file.flush()
            elif needs_leading_newline:
                self._file.write("\n")
                self._file.flush()
        except Exception:
            self._file.close()
            raise

    @property
    def path(self) -> Path:
        """Return the destination CSV file path."""
        return self._path

    def write_trial(self, record: TrialRecord, *, allow_warmup: bool = False) -> bool:
        """Write one trial row and ``flush()`` immediately; skips warm-up rows unless allowed."""
        if self._file.closed:
            raise ValueError("Cannot write to a closed TelemetryCsvWriter")
        if record.is_warmup and not allow_warmup:
            return False
        self._writer.writerow(record.to_csv_row())
        self._file.flush()
        return True

    def close(self) -> None:
        """Close the underlying CSV file handle cleanly."""
        if not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self) -> TelemetryCsvWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
