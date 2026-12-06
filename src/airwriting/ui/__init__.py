"""PyQt6 UI components for the AirWriting application."""

from airwriting.ui.camera_view import CameraViewWidget, OverlayRenderer
from airwriting.ui.data_collector import DataCollectorWidget, TrajectoryPreviewWidget
from airwriting.ui.dwell_buttons import (
    DwellButtonController,
    DwellButtonId,
    DwellButtonRegion,
    DwellButtonState,
    OutputTextBuffer,
    default_dwell_buttons,
)
from airwriting.ui.main_window import AppMode, MainWindow
from airwriting.ui.questionnaire_forms import (
    BorgFormWidget,
    NasaTlxFormWidget,
    SusRankingFormWidget,
    SusRankingSubmission,
)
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

__all__ = [
    "AppMode",
    "BorgFormWidget",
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
    "NasaTlxFormWidget",
    "OutputTextBuffer",
    "OverlayRenderer",
    "STATE_VISUAL_STYLES",
    "STROKE_COLOR_PALETTE",
    "SusRankingFormWidget",
    "SusRankingSubmission",
    "ThresholdPanel",
    "TrajectoryPreviewWidget",
    "build_tuned_config",
    "default_dwell_buttons",
    "draw_dual_coded_cursor",
    "draw_stroke_polyline",
    "get_mechanism_guide",
    "get_state_style",
    "stroke_color",
    "stroke_color_rgb",
]
