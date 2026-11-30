"""PyQt6 UI components for the AirWriting application."""

from airwriting.ui.camera_view import CameraViewWidget, OverlayRenderer
from airwriting.ui.main_window import MainWindow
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
    "CameraViewWidget",
    "CursorShape",
    "CursorVisualStyle",
    "MainWindow",
    "OverlayRenderer",
    "STATE_VISUAL_STYLES",
    "STROKE_COLOR_PALETTE",
    "draw_dual_coded_cursor",
    "draw_stroke_polyline",
    "get_state_style",
    "stroke_color",
    "stroke_color_rgb",
]
