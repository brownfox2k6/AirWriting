"""Pure-Python controller for one participant's scheduled experiment session."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib import import_module
from pathlib import Path
from typing import Final, Literal

from airwriting.config import AppConfig, load_config
from airwriting.core.trajectory import CharacterSample, Stroke
from airwriting.experiment.questionnaires import (
    BlockQuestionnaireResponse,
    SessionSummaryResponse,
    append_block_questionnaire,
    append_session_summary,
    compute_delta_borg,
    compute_nasa_tlx_total,
)
from airwriting.experiment.schedule import (
    MechanismBlockSchedule,
    ParticipantSchedule,
    generate_participant_schedule,
)
from airwriting.experiment.telemetry import (
    TelemetryCsvWriter,
    TrialRecord,
    TrialTelemetryTracker,
)
from airwriting.interaction.state_machine import InteractionSnapshot
from airwriting.recognition.base import Prediction, Recognizer
from airwriting.recognition.dollar_p import DollarPRecognizer, preprocess_sample_for_recognition
from airwriting.recognition.renderer import build_default_36_samples

DEFAULT_FACILITATOR_NOTE: Final[str] = "technical_incident"
DEFAULT_RUNNER_MECHANISMS: Final[tuple[str, ...]] = ("M2",)


class RunnerState(StrEnum):
    """High-level experiment workflow states, independent of Qt."""

    SETUP = "setup"
    PRE_BLOCK = "pre_block"
    WARM_UP = "warm_up"
    FORMAL_CODES = "formal_codes"
    POST_BLOCK = "post_block"
    REST_NEXT_BLOCK = "rest_next_block"
    END_SESSION = "end_session"
    FINISHED = "finished"


@dataclass(frozen=True)
class RunnerViewState:
    """Immutable data needed to render the current runner screen."""

    state: RunnerState
    participant_id: str = ""
    mechanism: str = ""
    target_char: str = ""
    phase: str = ""
    code_index: int = 0
    code_chars: tuple[str, ...] = ()
    completed_in_code: int = 0
    attempt_no: int = 0
    max_attempts: int = 0
    rewrite_count: int = 0
    block_index: int = 0
    total_blocks: int = 0
    awaiting_rewrite: bool = False
    message: str = ""
    rest_remaining_s: float = 0.0
    questionnaires_enabled: bool = False
    borg_pre_done: bool = False
    borg_post_done: bool = False
    nasa_tlx_done: bool = False
    obs_false_start: int = 0
    obs_false_end: int = 0
    obs_note_count: int = 0


Clock = Callable[[], float]


def build_configured_recognizer(
    config: AppConfig,
    *,
    mobilenet_checkpoint: Path | str | None = None,
) -> Recognizer:
    """Build the configured fixed-class recognizer when its artifacts are available."""
    expected_labels = config.characters.all_labels
    if len(expected_labels) != 36:
        raise ValueError("Experiment recognition requires the configured 36-character label set")
    if config.recognition.active_model == "dollar_p":
        samples = build_default_36_samples()
        if tuple(samples) != expected_labels:
            raise ValueError("$P templates do not match the configured 36-class label order")
        return DollarPRecognizer(tuple(samples.values()))
    if config.recognition.active_model == "mobilenet_v3":
        if mobilenet_checkpoint is None:
            raise ValueError(
                "MobileNetV3 is selected but no checkpoint path is configured; "
                "inject a configured 36-class Recognizer"
            )
        MobileNetV3Recognizer = import_module(
            "airwriting.recognition.mobilenet"
        ).MobileNetV3Recognizer
        recognizer = MobileNetV3Recognizer(mobilenet_checkpoint)
        if recognizer.class_labels != expected_labels:
            raise ValueError("MobileNet checkpoint labels do not match configured label order")
        return recognizer
    raise ValueError(f"Unsupported configured recognizer: {config.recognition.active_model!r}")


class RunnerSession:
    """Orchestrate one participant schedule, facilitator logs, rest timer, and questionnaires."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        recognizer: Recognizer | None = None,
        mobilenet_checkpoint: Path | str | None = None,
        official_writer: TelemetryCsvWriter,
        warmup_writer: TelemetryCsvWriter | None = None,
        block_questionnaires_path: Path | str | None = None,
        session_summary_path: Path | str | None = None,
        mechanisms: Sequence[str] | None = DEFAULT_RUNNER_MECHANISMS,
        clock: Clock = time.perf_counter,
    ) -> None:
        self._config = load_config() if config is None else config
        self._recognizer = (
            build_configured_recognizer(
                self._config,
                mobilenet_checkpoint=mobilenet_checkpoint,
            )
            if recognizer is None
            else recognizer
        )
        self._official_writer = official_writer
        self._warmup_writer = warmup_writer
        if (
            warmup_writer is not None
            and warmup_writer.path.resolve() == official_writer.path.resolve()
        ):
            raise ValueError("Official and warm-up telemetry must use separate CSV files")

        if (block_questionnaires_path is None) != (session_summary_path is None):
            raise ValueError(
                "Both block_questionnaires_path and session_summary_path must be provided together"
            )
        self._block_questionnaires_path: Path | None = (
            Path(block_questionnaires_path) if block_questionnaires_path is not None else None
        )
        self._session_summary_path: Path | None = (
            Path(session_summary_path) if session_summary_path is not None else None
        )
        if self._block_questionnaires_path is not None and self._session_summary_path is not None:
            resolved_paths = [
                official_writer.path.resolve(),
                self._block_questionnaires_path.resolve(),
                self._session_summary_path.resolve(),
            ]
            if warmup_writer is not None:
                resolved_paths.append(warmup_writer.path.resolve())
            if len(set(resolved_paths)) != len(resolved_paths):
                raise ValueError("Telemetry and questionnaire CSV outputs must use distinct files")

        self._questionnaires_enabled: bool = (
            self._block_questionnaires_path is not None and self._session_summary_path is not None
        )
        self._mechanisms: tuple[str, ...] | None = None if mechanisms is None else tuple(mechanisms)
        self._clock = clock
        self._tracker = TrialTelemetryTracker(self._config)
        self._schedule: ParticipantSchedule | None = None
        self._state = RunnerState.SETUP
        self._block_index = 0
        self._warmup_index = 0
        self._code_index = 0
        self._char_index = 0
        self._attempt_no = 0
        self._rewrite_count = 0
        self._rest_started_at: float | None = None
        self._rest_remaining_s: float = 0.0
        self._rest_skipped: bool = False
        self._pending_borg_pre: float | None = None
        self._pending_borg_post: float | None = None
        self._pending_nasa_tlx_done: bool = False
        self._obs_false_start: int = 0
        self._obs_false_end: int = 0
        self._obs_note_count: int = 0
        self._awaiting_rewrite = False
        self._last_committed_sample: CharacterSample | None = None
        self._message = ""
        self._closed = False

    @property
    def state(self) -> RunnerState:
        return self._state

    @property
    def schedule(self) -> ParticipantSchedule | None:
        return self._schedule

    @property
    def recognizer(self) -> Recognizer:
        return self._recognizer

    @property
    def awaiting_rewrite(self) -> bool:
        return self._awaiting_rewrite

    @property
    def questionnaires_enabled(self) -> bool:
        return self._questionnaires_enabled

    @property
    def mechanisms(self) -> tuple[str, ...] | None:
        return self._mechanisms

    @property
    def official_csv_path(self) -> Path:
        return self._official_writer.path

    @property
    def block_questionnaires_path(self) -> Path | None:
        return self._block_questionnaires_path

    @property
    def session_summary_path(self) -> Path | None:
        return self._session_summary_path

    @property
    def is_trial_active(self) -> bool:
        return self._tracker.is_trial_active

    @property
    def view(self) -> RunnerViewState:
        block = self._current_block()
        phase = "warm_up" if self._state is RunnerState.WARM_UP else "formal"
        target = self._current_target()
        code_chars: tuple[str, ...] = ()
        completed = 0
        code_index = 0
        if self._state is RunnerState.FORMAL_CODES and block is not None:
            code = block.codes[self._code_index]
            code_chars = code.chars
            completed = self._char_index
            code_index = code.code_index
        return RunnerViewState(
            state=self._state,
            participant_id="" if self._schedule is None else self._schedule.participant_id,
            mechanism=(
                block.mechanism
                if block is not None
                else (
                    self._mechanisms[0]
                    if self._mechanisms is not None and len(self._mechanisms) == 1
                    else ""
                )
            ),
            target_char=target,
            phase=phase if self._state in (RunnerState.WARM_UP, RunnerState.FORMAL_CODES) else "",
            code_index=code_index,
            code_chars=code_chars,
            completed_in_code=completed,
            attempt_no=self._attempt_no,
            max_attempts=self._config.experiment.max_attempts_per_char,
            rewrite_count=self._rewrite_count,
            block_index=0 if block is None else block.block_index,
            total_blocks=0 if self._schedule is None else len(self._schedule.blocks),
            awaiting_rewrite=self._awaiting_rewrite,
            message=self._message,
            rest_remaining_s=self._rest_remaining_s,
            questionnaires_enabled=self._questionnaires_enabled,
            borg_pre_done=self._pending_borg_pre is not None,
            borg_post_done=self._pending_borg_post is not None,
            nasa_tlx_done=self._pending_nasa_tlx_done,
            obs_false_start=self._obs_false_start,
            obs_false_end=self._obs_false_end,
            obs_note_count=self._obs_note_count,
        )

    def start(self, participant_id: str, *, timestamp_s: float | None = None) -> RunnerViewState:
        """Generate the participant schedule once and enter the first pre-block state."""
        if self._state is not RunnerState.SETUP:
            raise RuntimeError("Runner session has already started")
        self._now(timestamp_s)
        self._schedule = generate_participant_schedule(
            participant_id,
            self._config,
            mechanisms=self._mechanisms,
        )
        self._block_index = 0
        self._pending_borg_pre = None
        self._pending_borg_post = None
        self._pending_nasa_tlx_done = False
        self._rest_started_at = None
        self._rest_remaining_s = 0.0
        self._rest_skipped = False
        self._state = RunnerState.PRE_BLOCK
        self._message = (
            "Đánh giá mức độ mỏi tay (Borg CR10) trước khi bắt đầu block."
            if self._questionnaires_enabled
            else "Prepare the first mechanism block."
        )
        return self.view

    def submit_pre_block_borg(self, score: float) -> RunnerViewState:
        """Record pre-block Borg CR10 score using #40 validation and unlock block start."""
        if not self._questionnaires_enabled:
            raise RuntimeError("Questionnaires are not configured for this RunnerSession")
        if self._state is not RunnerState.PRE_BLOCK:
            raise RuntimeError(f"Cannot submit pre-block Borg CR10 while in {self._state.value}")
        compute_delta_borg(score, 0.0)
        self._pending_borg_pre = float(score)
        self._message = "Đã ghi nhận Borg trước block — sẵn sàng bắt đầu."
        return self.view

    def begin_block(self, *, timestamp_s: float | None = None) -> RunnerViewState:
        """Start the scheduled block's warm-up; this never changes its mechanism order."""
        if self._state is not RunnerState.PRE_BLOCK:
            raise RuntimeError(f"Cannot begin a mechanism block while in {self._state.value}")
        if self._current_block() is None:
            raise RuntimeError("Participant schedule has no remaining mechanism block")
        if self._questionnaires_enabled and self._pending_borg_pre is None:
            raise RuntimeError("Submit pre-block Borg CR10 before beginning the mechanism block")
        self._state = RunnerState.WARM_UP
        self._warmup_index = 0
        self._attempt_no = 0
        self._rewrite_count = 0
        self._message = "Warm-up"
        self._start_trial(self._now(timestamp_s))
        return self.view

    def submit_post_block_borg(self, score: float) -> RunnerViewState:
        """Record post-block Borg CR10 rating during POST_BLOCK."""
        if not self._questionnaires_enabled:
            raise RuntimeError("Questionnaires are not configured for this RunnerSession")
        if self._state is not RunnerState.POST_BLOCK:
            raise RuntimeError(f"Cannot submit post-block Borg CR10 while in {self._state.value}")
        compute_delta_borg(0.0, score)
        self._pending_borg_post = float(score)
        self._message = "Đã ghi nhận Borg sau block — tiếp tục bảng hỏi NASA-TLX."
        return self.view

    def submit_post_block_nasa_tlx(
        self,
        subscales: Mapping[str, float],
        *,
        timestamp_s: float | None = None,
    ) -> RunnerViewState:
        """Validate & append block questionnaire CSV via #40, then transition to rest/next/end."""
        if not self._questionnaires_enabled:
            raise RuntimeError("Questionnaires are not configured for this RunnerSession")
        if self._state is not RunnerState.POST_BLOCK:
            raise RuntimeError(f"Cannot submit NASA-TLX while in {self._state.value}")
        if self._pending_borg_pre is None or self._pending_borg_post is None:
            raise RuntimeError("Pre-block and post-block Borg CR10 must be recorded first")
        block = self._current_block()
        assert block is not None and self._schedule is not None
        assert self._block_questionnaires_path is not None

        compute_nasa_tlx_total(subscales)
        now = self._now(timestamp_s)

        response = BlockQuestionnaireResponse(
            participant_id=self._schedule.participant_id,
            order_group=str(self._schedule.order_group),
            mechanism=block.mechanism,
            borg_pre=self._pending_borg_pre,
            borg_post=self._pending_borg_post,
            nasa_mental=subscales["mental"],
            nasa_physical=subscales["physical"],
            nasa_temporal=subscales["temporal"],
            nasa_performance=subscales["performance"],
            nasa_effort=subscales["effort"],
            nasa_frustration=subscales["frustration"],
        )
        append_block_questionnaire(self._block_questionnaires_path, response)

        self._pending_borg_pre = None
        self._pending_borg_post = None
        self._pending_nasa_tlx_done = True
        self._block_index += 1

        if self._block_index >= len(self._schedule.blocks):
            self._rest_started_at = None
            self._rest_remaining_s = 0.0
            self._rest_skipped = False
            self._state = RunnerState.END_SESSION
            self._message = (
                "Hoàn tất thực nghiệm M2 — vui lòng điền bảng hỏi SUS."
                if len(self._schedule.blocks) == 1
                else "Hoàn tất 3 block — vui lòng điền bảng hỏi SUS và xếp hạng cơ chế."
            )
            return self.view

        remaining = self._update_rest_remaining(now)
        if remaining <= 0.0 or self._rest_skipped:
            self._rest_started_at = None
            self._rest_remaining_s = 0.0
            self._rest_skipped = False
            self._pending_nasa_tlx_done = False
            self._state = RunnerState.PRE_BLOCK
            self._message = "Đánh giá mức độ mỏi tay (Borg CR10) trước block tiếp theo."
        else:
            self._state = RunnerState.REST_NEXT_BLOCK
            self._message = "Nghỉ giữa block trước khi bắt đầu cơ chế tiếp theo."
        return self.view

    def submit_session_summary(
        self,
        *,
        sus_answers: Sequence[int],
        rank_1st: str = "",
        rank_2nd: str = "",
        rank_3rd: str = "",
        comment: str = "",
    ) -> RunnerViewState:
        """Validate & append post-session SUS + ranking CSV via #40 and finish session."""
        if not self._questionnaires_enabled:
            raise RuntimeError("Questionnaires are not configured for this RunnerSession")
        if self._state is not RunnerState.END_SESSION:
            raise RuntimeError(f"Cannot submit session summary while in {self._state.value}")
        assert self._schedule is not None and self._session_summary_path is not None

        if len(self._schedule.blocks) == 1 and not rank_1st and not rank_2nd and not rank_3rd:
            rank_1st = self._schedule.blocks[0].mechanism
            rank_2nd = ""
            rank_3rd = ""

        response = SessionSummaryResponse(
            participant_id=self._schedule.participant_id,
            sus_answers=tuple(sus_answers),
            rank_1st=rank_1st,
            rank_2nd=rank_2nd,
            rank_3rd=rank_3rd,
            comment=comment,
        )
        append_session_summary(self._session_summary_path, response)
        self._state = RunnerState.FINISHED
        self._message = "Hoàn tất phiên thực nghiệm."
        self.close()
        return self.view

    def skip_rest(self) -> RunnerViewState:
        """Allow facilitator-confirmed skip of the inter-block rest countdown."""
        if self._state is RunnerState.POST_BLOCK and self._rest_started_at is not None:
            self._rest_skipped = True
            self._rest_started_at = None
            self._rest_remaining_s = 0.0
            self._message = "Đã bỏ qua thời gian nghỉ — hoàn tất bảng hỏi để tiếp tục."
            return self.view
        if self._state is RunnerState.REST_NEXT_BLOCK:
            self._rest_skipped = False
            self._rest_started_at = None
            self._rest_remaining_s = 0.0
            self._pending_borg_pre = None
            self._pending_nasa_tlx_done = False
            self._state = RunnerState.PRE_BLOCK
            self._message = (
                "Đánh giá mức độ mỏi tay (Borg CR10) trước block tiếp theo."
                if self._questionnaires_enabled
                else "Next mechanism block is ready."
            )
            return self.view
        return self.view

    def tick(self, *, timestamp_s: float | None = None) -> RunnerViewState:
        """Advance a rest interval using monotonic seconds supplied by caller or clock."""
        if self._state is RunnerState.POST_BLOCK and self._rest_started_at is not None:
            self._update_rest_remaining(self._now(timestamp_s))
        elif self._state is RunnerState.REST_NEXT_BLOCK and self._rest_started_at is not None:
            remaining = self._update_rest_remaining(self._now(timestamp_s))
            if remaining <= 0.0:
                self._rest_started_at = None
                self._rest_remaining_s = 0.0
                self._rest_skipped = False
                self._pending_borg_pre = None
                self._pending_nasa_tlx_done = False
                self._state = RunnerState.PRE_BLOCK
                self._message = (
                    "Đánh giá mức độ mỏi tay (Borg CR10) trước block tiếp theo."
                    if self._questionnaires_enabled
                    else "Next mechanism block is ready."
                )
        return self.view

    def record_observer_flag(self, flag: Literal["false_start", "false_end"]) -> bool:
        """Accumulate facilitator F1/F2 observation flag on active trial without interrupting."""
        if flag not in ("false_start", "false_end"):
            raise ValueError(
                f"Unsupported observer flag {flag!r}; expected 'false_start'|'false_end'"
            )
        if not self._tracker.is_trial_active:
            return False
        self._tracker.add_observer_flag(flag)
        if flag == "false_start":
            self._obs_false_start += 1
        else:
            self._obs_false_end += 1
        return True

    def record_facilitator_note(self, note: str = DEFAULT_FACILITATOR_NOTE) -> bool:
        """Append a facilitator F3 technical incident note to active trial without interrupting."""
        if not isinstance(note, str):
            raise ValueError("note must be a string")
        if not self._tracker.is_trial_active:
            return False
        cleaned = note.strip() or DEFAULT_FACILITATOR_NOTE
        self._tracker.append_note(cleaned)
        self._obs_note_count += 1
        return True

    def on_interaction_snapshot(
        self,
        snapshot: InteractionSnapshot,
        *,
        timestamp_s: float | None = None,
    ) -> None:
        """Forward snapshots to the existing telemetry tracker for stroke/anomaly tracking."""
        if self._tracker.is_trial_active:
            self._tracker.on_snapshot(snapshot, timestamp_s=self._now(timestamp_s))
        if snapshot.state.value != "committed":
            self._last_committed_sample = None

    def on_committed_sample(
        self,
        sample: CharacterSample,
        *,
        timestamp_s: float | None = None,
        roi_aspect_ratio: float | None = None,
    ) -> RunnerViewState:
        """Predict a committed sample and finalize or await a rewrite for its target."""
        if self._state not in (RunnerState.WARM_UP, RunnerState.FORMAL_CODES):
            return self.view
        if self._awaiting_rewrite or sample is self._last_committed_sample:
            return self.view
        if not self._tracker.is_trial_active:
            raise RuntimeError("No current character trial is active")
        now = self._now(timestamp_s)
        recognition_sample = (
            preprocess_sample_for_recognition(sample, roi_aspect_ratio=roi_aspect_ratio)
            if roi_aspect_ratio is not None
            else sample
        )
        predictions = self._recognizer.predict_top_k(recognition_sample, k=1)
        if not predictions:
            raise ValueError("Recognizer returned no Top-1 prediction")
        prediction = predictions[0]
        if prediction.label not in self._config.characters.all_labels:
            raise ValueError(
                f"Recognizer returned a label outside the configured classes: {prediction.label!r}"
            )
        self._last_committed_sample = sample
        target = self._current_target()
        is_correct = prediction.label == target
        if is_correct or self._attempt_no >= self._config.experiment.max_attempts_per_char:
            self._finalize_trial(
                sample,
                prediction,
                is_correct=is_correct,
                task_completed=is_correct,
                timestamp_s=now,
            )
            self._advance_after_trial(now)
            return self.view
        self._awaiting_rewrite = True
        self._message = f"Incorrect: {prediction.label}. Press R to rewrite."
        return self.view

    def rewrite_current(
        self,
        *,
        active_stroke: Stroke | None = None,
        timestamp_s: float | None = None,
    ) -> RunnerViewState:
        """Begin a bounded new attempt for the current target and update tracker counters."""
        if self._state not in (RunnerState.WARM_UP, RunnerState.FORMAL_CODES):
            return self.view
        if not self._tracker.is_trial_active:
            return self.view
        if self._attempt_no >= self._config.experiment.max_attempts_per_char:
            self._message = "Maximum attempts reached."
            return self.view
        now = self._now(timestamp_s)
        if active_stroke is not None:
            self._tracker.on_active_stroke_undo(active_stroke, timestamp_s=now)
        self._tracker.on_rewrite(timestamp_s=now)
        self._attempt_no += 1
        self._rewrite_count += 1
        self._awaiting_rewrite = False
        self._last_committed_sample = None
        self._message = "Rewrite the current character."
        return self.view

    def record_backspace(
        self,
        *,
        removed: bool,
        active_stroke: Stroke | None,
        timestamp_s: float | None = None,
    ) -> None:
        """Record one mechanism undo without changing the attempt number."""
        if not removed or self._awaiting_rewrite or not self._tracker.is_trial_active:
            return
        now = self._now(timestamp_s)
        if active_stroke is not None:
            self._tracker.on_active_stroke_undo(active_stroke, timestamp_s=now)
        else:
            self._tracker.on_undo(timestamp_s=now)

    def _finalize_trial(
        self,
        sample: CharacterSample,
        prediction: Prediction,
        *,
        is_correct: bool,
        task_completed: bool,
        timestamp_s: float,
    ) -> TrialRecord:
        record = self._tracker.finish_trial(
            sample=sample,
            predicted_top1=prediction.label,
            confidence=prediction.confidence,
            is_correct=is_correct,
            task_completed=task_completed,
            end_time_s=timestamp_s,
        )
        if record.is_warmup:
            if self._warmup_writer is not None:
                self._warmup_writer.write_trial(record, allow_warmup=True)
        else:
            self._official_writer.write_trial(record)
        self._attempt_no = record.attempt_no
        self._rewrite_count = record.rewrite_count
        self._message = "Correct" if is_correct else "Task Failed"
        return record

    def _advance_after_trial(self, timestamp_s: float) -> None:
        self._awaiting_rewrite = False
        if self._state is RunnerState.WARM_UP:
            self._warmup_index += 1
            block = self._current_block()
            assert block is not None
            if self._warmup_index >= len(block.warmup_chars):
                self._state = RunnerState.FORMAL_CODES
                self._code_index = 0
                self._char_index = 0
        elif self._state is RunnerState.FORMAL_CODES:
            block = self._current_block()
            assert block is not None
            self._char_index += 1
            if self._char_index >= len(block.codes[self._code_index].chars):
                self._code_index += 1
                self._char_index = 0
            if self._code_index >= len(block.codes):
                self._finish_block(timestamp_s)
                return
        if self._state in (RunnerState.WARM_UP, RunnerState.FORMAL_CODES):
            self._attempt_no = 0
            self._rewrite_count = 0
            self._start_trial(timestamp_s)

    def _finish_block(self, timestamp_s: float) -> None:
        assert self._schedule is not None
        self._attempt_no = 0
        self._rewrite_count = 0
        self._obs_false_start = 0
        self._obs_false_end = 0
        self._obs_note_count = 0

        if self._questionnaires_enabled:
            self._pending_borg_post = None
            self._pending_nasa_tlx_done = False
            self._rest_skipped = False
            self._state = RunnerState.POST_BLOCK
            has_next_block = (self._block_index + 1) < len(self._schedule.blocks)
            if has_next_block and self._config.experiment.rest_duration_s > 0.0:
                self._rest_started_at = timestamp_s
                self._rest_remaining_s = float(self._config.experiment.rest_duration_s)
            else:
                self._rest_started_at = None
                self._rest_remaining_s = 0.0
            self._message = "Hoàn tất block — đánh giá Borg sau block và NASA-TLX."
            return

        self._block_index += 1
        if self._block_index >= len(self._schedule.blocks):
            self._state = RunnerState.FINISHED
            self._rest_started_at = None
            self._rest_remaining_s = 0.0
            self._message = "Experiment complete."
            self.close()
            return
        self._state = RunnerState.REST_NEXT_BLOCK
        self._rest_started_at = timestamp_s
        self._rest_remaining_s = float(self._config.experiment.rest_duration_s)
        self._message = "Rest before the next mechanism block."

    def _update_rest_remaining(self, now: float) -> float:
        if self._rest_started_at is None or self._rest_skipped:
            self._rest_remaining_s = 0.0
            return 0.0
        elapsed = max(0.0, now - self._rest_started_at)
        self._rest_remaining_s = max(0.0, float(self._config.experiment.rest_duration_s) - elapsed)
        return self._rest_remaining_s

    def _start_trial(self, timestamp_s: float) -> None:
        target = self._current_target()
        block = self._current_block()
        assert block is not None and self._schedule is not None
        code_index = (
            0 if self._state is RunnerState.WARM_UP else block.codes[self._code_index].code_index
        )
        self._tracker.start_trial(
            self._schedule.participant_id,
            str(self._schedule.order_group),
            block.mechanism,
            code_index,
            target,
            start_time_s=timestamp_s,
            is_warmup=self._state is RunnerState.WARM_UP,
        )
        self._attempt_no = 1
        self._rewrite_count = 0
        self._obs_false_start = 0
        self._obs_false_end = 0
        self._obs_note_count = 0
        self._awaiting_rewrite = False

    def _current_target(self) -> str:
        block = self._current_block()
        if block is None:
            return ""
        if self._state is RunnerState.WARM_UP:
            return block.warmup_chars[self._warmup_index]
        if self._state is RunnerState.FORMAL_CODES:
            return block.codes[self._code_index].chars[self._char_index]
        return ""

    def _current_block(self) -> MechanismBlockSchedule | None:
        if self._schedule is None or self._block_index >= len(self._schedule.blocks):
            return None
        return self._schedule.blocks[self._block_index]

    def _now(self, timestamp_s: float | None) -> float:
        value = self._clock() if timestamp_s is None else timestamp_s
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"timestamp_s must be a non-negative monotonic value, got {value!r}")
        return float(value)

    def close(self) -> None:
        """Close telemetry writers without finalizing an incomplete character."""
        if self._closed:
            return
        self._closed = True
        self._official_writer.close()
        if self._warmup_writer is not None:
            self._warmup_writer.close()
