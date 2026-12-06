"""PyQt6 UI components for the AirWriting application."""

from airwriting.ui.camera_view import CameraViewWidget, OverlayRenderer
from airwriting.ui.data_collector import DataCollectorWidget, TrajectoryPreviewWidget
from airwriting.ui.dwell_buttons import (
    TOP3_DWELL_SLOTS,
    DwellButtonController,
    DwellButtonId,
    DwellButtonRegion,
    DwellButtonState,
    OutputTextBuffer,
    Top3DwellCandidate,
    Top3DwellController,
    Top3DwellState,
    default_dwell_buttons,
)
from airwriting.ui.main_window import AppMode, MainWindow
from airwriting.ui.prediction_panel import PredictionPanel
from airwriting.ui.threshold_panel import (
    DemoMechanismId,
    MechanismGuide,
    ThresholdPanel,
    build_tuned_config,
    get_mechanism_guide,
)
from airwriting.ui.visual_feedback import (
    STATE_VISUAL_STYLES,
    STROKE_COLOR_PALETTE,
    CursorShape,
    CursorVisualStyle,
    draw_dual_coded_cursor,
    draw_stroke_polyline,
    get_state_style,
    stroke_color,
    stroke_color_rgb,
)
from airwriting.ui.xai_panel import XAIExplainPanel, normalize_strokes_aspect_preserving

__all__ = [
    "AppMode",
    "CameraViewWidget",
    "CursorShape",
    "CursorVisualStyle",
    "DataCollectorWidget",
    "DemoMechanismId",
    "DwellButtonController",
    "DwellButtonId",
    "DwellButtonRegion",
    "DwellButtonState",
    "MainWindow",
    "MechanismGuide",
    "OutputTextBuffer",
    "OverlayRenderer",
    "PredictionPanel",
    "STATE_VISUAL_STYLES",
    "STROKE_COLOR_PALETTE",
    "TOP3_DWELL_SLOTS",
    "ThresholdPanel",
    "Top3DwellCandidate",
    "Top3DwellController",
    "Top3DwellState",
    "TrajectoryPreviewWidget",
    "XAIExplainPanel",
    "build_tuned_config",
    "default_dwell_buttons",
    "draw_dual_coded_cursor",
    "draw_stroke_polyline",
    "get_mechanism_guide",
    "get_state_style",
    "normalize_strokes_aspect_preserving",
    "stroke_color",
    "stroke_color_rgb",
]
