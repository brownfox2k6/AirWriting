"""Adaptive HCI monitors for Gorilla Arm ergonomic fatigue and personal confusion patterns."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


def _is_valid_positive(value: float) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and (math.isfinite(value) and float(value) > 0.0)
    )


@dataclass(frozen=True)
class FatigueStatus:
    """Ergonomic state snapshot produced by :class:`GorillaArmMonitor`."""

    active_s: float
    rest_s: float
    total_active_s: float
    should_suggest_rest: bool
    prompt_count: int
    message: str


class GorillaArmMonitor:
    """Track continuous raised-hand duration in ROI and emit soft ergonomic rest prompts."""

    def __init__(
        self,
        *,
        warn_after_s: float = 25.0,
        rest_reset_s: float = 2.5,
        max_dt_s: float = 5.0,
    ) -> None:
        if not _is_valid_positive(warn_after_s):
            raise ValueError(f"warn_after_s must be > 0, got {warn_after_s!r}")
        if not _is_valid_positive(rest_reset_s):
            raise ValueError(f"rest_reset_s must be > 0, got {rest_reset_s!r}")
        if not _is_valid_positive(max_dt_s):
            raise ValueError(f"max_dt_s must be > 0, got {max_dt_s!r}")
        self._warn_after_s = float(warn_after_s)
        self._rest_reset_s = float(rest_reset_s)
        self._max_dt_s = float(max_dt_s)
        self._last_timestamp: float | None = None
        self._active_s: float = 0.0
        self._rest_s: float = 0.0
        self._total_active_s: float = 0.0
        self._prompt_active: bool = False
        self._prompt_count: int = 0

    @property
    def status(self) -> FatigueStatus:
        """Return the latest immutable ergonomic status snapshot."""
        msg = (
            f"Bạn đã giơ tay {int(self._active_s)}s — hạ tay nghỉ vài giây"
            if self._prompt_active
            else ""
        )
        return FatigueStatus(
            active_s=self._active_s,
            rest_s=self._rest_s,
            total_active_s=self._total_active_s,
            should_suggest_rest=self._prompt_active,
            prompt_count=self._prompt_count,
            message=msg,
        )

    def update(self, is_hand_present: bool, timestamp_s: float) -> FatigueStatus:
        """Advance fatigue timers using the current hand visibility and frame timestamp."""
        if (
            isinstance(timestamp_s, bool)
            or not isinstance(timestamp_s, (int, float))
            or not (math.isfinite(timestamp_s))
        ):
            return self.status

        ts = float(timestamp_s)
        if self._last_timestamp is None:
            self._last_timestamp = ts
            return self.status
        if ts <= self._last_timestamp:
            return self.status

        dt = min(self._max_dt_s, ts - self._last_timestamp)
        self._last_timestamp = ts

        if is_hand_present:
            self._rest_s = 0.0
            self._active_s += dt
            self._total_active_s += dt
            if not self._prompt_active and self._active_s + 1e-9 >= self._warn_after_s:
                self._prompt_active = True
                self._prompt_count += 1
        else:
            self._rest_s += dt
            if self._rest_s + 1e-9 >= self._rest_reset_s:
                self._active_s = 0.0
                self._prompt_active = False

        return self.status

    def reset(self) -> None:
        """Reset continuous raised-hand timers while preserving configuration thresholds."""
        self._last_timestamp = None
        self._active_s = 0.0
        self._rest_s = 0.0
        self._prompt_active = False


class PersonalConfusionTracker:
    """Session memory of Top-1 → Top-k user corrections to surface adaptive XAI hints."""

    def __init__(self, *, min_repeats: int = 2) -> None:
        if isinstance(min_repeats, bool) or not isinstance(min_repeats, int) or min_repeats < 1:
            raise ValueError(f"min_repeats must be an integer >= 1, got {min_repeats!r}")
        self._min_repeats = min_repeats
        self._counts: dict[tuple[str, str], int] = {}

    def record_correction(self, predicted_label: str, corrected_label: str) -> int:
        """Record one user replacement ``predicted_label -> corrected_label``."""
        pred = predicted_label.strip().upper()
        corr = corrected_label.strip().upper()
        if not pred or not corr or pred == corr:
            return 0
        key = (pred, corr)
        updated = self._counts.get(key, 0) + 1
        self._counts[key] = updated
        return updated

    def pair_count(self, predicted_label: str, corrected_label: str) -> int:
        """Return how many times ``predicted_label`` was corrected to ``corrected_label``."""
        key = (predicted_label.strip().upper(), corrected_label.strip().upper())
        return self._counts.get(key, 0)

    def adaptive_hint_for(
        self,
        predicted_label: str,
        candidate_labels: Sequence[str] = (),
    ) -> str:
        """Return a personalized reminder if ``predicted_label`` matches repeated confusions."""
        pred = predicted_label.strip().upper()
        if not pred:
            return ""

        best_target = ""
        best_count = 0
        for raw_cand in candidate_labels:
            cand = raw_cand.strip().upper()
            if not cand or cand == pred:
                continue
            count = self._counts.get((pred, cand), 0)
            if count > best_count:
                best_count = count
                best_target = cand

        if best_count < self._min_repeats:
            for (src, dst), count in sorted(self._counts.items()):
                if src == pred and count > best_count:
                    best_count = count
                    best_target = dst

        if best_count < self._min_repeats or not best_target:
            return ""
        return (
            f"Gợi ý cá nhân: bạn hay sửa '{pred}' → '{best_target}' ({best_count} lần) "
            "— xem nét đứt để chỉnh tay."
        )

    def reset(self) -> None:
        """Clear all recorded personal confusion pairs."""
        self._counts.clear()
