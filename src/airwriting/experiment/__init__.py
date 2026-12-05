"""Experiment runner, automatic anomaly detection, and telemetry CSV utilities."""

from airwriting.experiment.telemetry import (
    TELEMETRY_CSV_COLUMNS,
    AnomalyDetectionConfig,
    TelemetryCsvWriter,
    TrialRecord,
    TrialTelemetryTracker,
    is_false_end_break,
    is_false_start_stroke,
    is_premature_commit_false_end,
    stroke_duration_s,
    stroke_path_length,
)

__all__ = [
    "AnomalyDetectionConfig",
    "TELEMETRY_CSV_COLUMNS",
    "TelemetryCsvWriter",
    "TrialRecord",
    "TrialTelemetryTracker",
    "is_false_end_break",
    "is_false_start_stroke",
    "is_premature_commit_false_end",
    "stroke_duration_s",
    "stroke_path_length",
]
