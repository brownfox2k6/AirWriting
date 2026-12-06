"""Pure-Python Data Collector session manager for multi-stroke JSON trajectory capture.

Intentionally has zero PyQt6 dependencies so session planning, disk resume, break staging,
and JSON validation can be unit-tested headlessly and deterministically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from airwriting.config import AppConfig, load_config
from airwriting.core.trajectory import CharacterSample, save_sample

DEFAULT_COLLECTION_DIR = Path("data") / "raw"
DEFAULT_SAMPLES_PER_CHAR = 3

_WRITER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")

_SPECIAL_STROKE_NOTES: dict[str, str] = {
    "I": "có gạch ngang đầu-cuối để phân biệt với số 1",
    "1": "nét thẳng, phân biệt với chữ I",
}


def validate_writer_id(writer_id: str) -> str:
    """Validate and normalize an anonymous writer identifier (e.g., ``W01``)."""
    cleaned = writer_id.strip()
    if not cleaned or not _WRITER_ID_PATTERN.match(cleaned):
        raise ValueError(
            "writer_id phải là mã ẩn danh chỉ gồm chữ cái, số, '-' hoặc '_' (ví dụ: W01)"
        )
    return cleaned


def build_stroke_hint(
    label: str, expected_strokes: int, char_type: Literal["single", "multi"]
) -> str:
    """Build a gentle reference stroke-count hint that still welcomes natural writing habits."""
    kind = "Đơn nét" if char_type == "single" else "Đa nét"
    extra = _SPECIAL_STROKE_NOTES.get(label)
    if extra is not None:
        return f"{kind} (gợi ý {expected_strokes} nét — {extra}; viết tự nhiên vẫn hợp lệ)"
    return f"{kind} (gợi ý {expected_strokes} nét; viết tự nhiên vẫn hợp lệ)"


@dataclass(frozen=True)
class CollectionTask:
    """One scheduled sample-capture unit inside a writer's data-collection session."""

    label: str
    sample_index: int
    samples_per_char: int
    global_index: int
    total_tasks: int
    stage: int
    expected_strokes: int
    char_type: Literal["single", "multi"]
    stroke_hint: str

    @property
    def filename_stem(self) -> str:
        """Stable character+sample suffix used inside ``<writer_id>_<label>_<nn>.json``."""
        return f"{self.label}_{self.sample_index:02d}"


class DataCollectionSession:
    """Manages a writer's multi-stage 36-character trajectory collection plan with safe resume."""

    def __init__(
        self,
        writer_id: str,
        output_dir: Path | str = DEFAULT_COLLECTION_DIR,
        *,
        config: AppConfig | None = None,
        samples_per_char: int = DEFAULT_SAMPLES_PER_CHAR,
    ) -> None:
        if isinstance(samples_per_char, bool) or not isinstance(samples_per_char, int):
            raise ValueError("samples_per_char must be a positive integer")
        if samples_per_char < 1:
            raise ValueError(f"samples_per_char must be >= 1, got {samples_per_char}")

        self._writer_id: str = validate_writer_id(writer_id)
        self._output_dir: Path = Path(output_dir)
        self._config: AppConfig = load_config() if config is None else config
        self._samples_per_char: int = samples_per_char

        labels = self._config.characters.all_labels
        total_tasks = len(labels) * samples_per_char
        self._break_after_count: int = total_tasks // 2

        planned: list[CollectionTask] = []
        global_index = 0
        for label in labels:
            expected = self._config.characters.expected_strokes(label)
            char_type = self._config.characters.char_type(label)
            hint = build_stroke_hint(label, expected, char_type)
            for sample_index in range(1, samples_per_char + 1):
                global_index += 1
                stage = 1 if global_index <= self._break_after_count else 2
                planned.append(
                    CollectionTask(
                        label=label,
                        sample_index=sample_index,
                        samples_per_char=samples_per_char,
                        global_index=global_index,
                        total_tasks=total_tasks,
                        stage=stage,
                        expected_strokes=expected,
                        char_type=char_type,
                        stroke_hint=hint,
                    )
                )

        self._tasks: tuple[CollectionTask, ...] = tuple(planned)
        self._completed_indices: set[int] = {
            idx for idx, task in enumerate(self._tasks) if self.task_file_path(task).exists()
        }
        self._break_pending: bool = False
        self._break_acknowledged: bool = len(self._completed_indices) >= self._break_after_count

    @property
    def writer_id(self) -> str:
        """Anonymized writer identifier."""
        return self._writer_id

    @property
    def output_dir(self) -> Path:
        """Root output directory containing per-writer subdirectories."""
        return self._output_dir

    @property
    def writer_dir(self) -> Path:
        """Per-writer output directory ``<output_dir>/<writer_id>``."""
        return self._output_dir / self._writer_id

    @property
    def config(self) -> AppConfig:
        """Active application configuration governing character labels & validation."""
        return self._config

    @property
    def samples_per_char(self) -> int:
        """Configured target sample count per character."""
        return self._samples_per_char

    @property
    def tasks(self) -> tuple[CollectionTask, ...]:
        """Full ordered collection plan for this writer."""
        return self._tasks

    @property
    def total_tasks(self) -> int:
        """Total number of planned samples (e.g., 36 x 3 = 108)."""
        return len(self._tasks)

    @property
    def completed_count(self) -> int:
        """Number of planned samples already persisted on disk."""
        return len(self._completed_indices)

    @property
    def remaining_count(self) -> int:
        """Number of samples remaining to collect."""
        return self.total_tasks - self.completed_count

    @property
    def break_after_count(self) -> int:
        """Sample count separating Stage 1 and Stage 2 (e.g., 54 out of 108)."""
        return self._break_after_count

    @property
    def should_prompt_break(self) -> bool:
        """Return True when the writer just finished Stage 1 and should take a short rest."""
        return self._break_pending

    @property
    def is_complete(self) -> bool:
        """Return True when every planned task has been saved."""
        return self.completed_count >= self.total_tasks

    def _next_pending_entry(self) -> tuple[int, CollectionTask] | None:
        for idx, task in enumerate(self._tasks):
            if idx not in self._completed_indices:
                return (idx, task)
        return None

    @property
    def current_task(self) -> CollectionTask | None:
        """Return the next unsaved task in order, or ``None`` if the session is complete."""
        entry = self._next_pending_entry()
        return None if entry is None else entry[1]

    def task_file_path(self, task: CollectionTask) -> Path:
        """Return the canonical JSON file path for ``task``."""
        return self.writer_dir / f"{self._writer_id}_{task.filename_stem}.json"

    def acknowledge_break(self) -> None:
        """Dismiss the mid-session rest prompt so Stage 2 collection can continue."""
        self._break_pending = False
        self._break_acknowledged = True

    def save_current_sample(
        self,
        sample: CharacterSample,
        *,
        roi_size: tuple[int, int] | None = None,
        timestamp_iso: str | None = None,
        notes: str = "",
    ) -> Path:
        """Validate and persist ``sample`` for the current task without overwriting disk files."""
        entry = self._next_pending_entry()
        if entry is None:
            raise RuntimeError(f"Collection session for {self._writer_id!r} is already complete")
        task_index, task = entry

        target_path = self.task_file_path(task)
        if target_path.exists():
            self._completed_indices.add(task_index)
            raise FileExistsError(f"Refusing to overwrite existing sample file: {target_path}")

        resolved_timestamp = (
            timestamp_iso
            if timestamp_iso is not None
            else (sample.timestamp_iso or datetime.now(UTC).isoformat())
        )
        labeled_sample = CharacterSample(
            label=task.label,
            writer_id=self._writer_id,
            mechanism=sample.mechanism,
            roi_size=roi_size if roi_size is not None else sample.roi_size,
            strokes=sample.strokes,
            timestamp_iso=resolved_timestamp,
            notes=notes,
        )
        save_sample(labeled_sample, target_path, config=self._config)
        self._completed_indices.add(task_index)

        if (
            self._break_after_count > 0
            and not self._break_acknowledged
            and self.completed_count >= self._break_after_count
            and not self.is_complete
        ):
            self._break_pending = True

        return target_path
