"""Centralized Dark Lab Kiosk design tokens and PyQt6 stylesheet."""

from __future__ import annotations

from typing import Final

BG_APP: Final[str] = "#0B1120"
BG_SURFACE: Final[str] = "#111827"
BG_ELEVATED: Final[str] = "#1E293B"
BG_INPUT: Final[str] = "#0F172A"
BORDER_SUBTLE: Final[str] = "#293548"
BORDER_STRONG: Final[str] = "#475569"

TEXT_PRIMARY: Final[str] = "#F8FAFC"
TEXT_SECONDARY: Final[str] = "#CBD5E1"
TEXT_MUTED: Final[str] = "#94A3B8"

ACCENT_INK: Final[str] = "#10D692"
ACCENT_HOVER: Final[str] = "#38BDF8"
ACCENT_WARN: Final[str] = "#F59E0B"
ACCENT_DANGER: Final[str] = "#EF4444"


def build_app_stylesheet() -> str:
    """Return the unified Dark Lab Kiosk QSS stylesheet for the application."""
    return f"""
QMainWindow, QWidget {{
    background-color: {BG_APP};
    color: {TEXT_PRIMARY};
    font-size: 13px;
}}

QFrame {{
    color: {TEXT_PRIMARY};
}}

QScrollArea {{
    background-color: transparent;
    border: none;
}}

QScrollBar:vertical {{
    background: {BG_APP};
    width: 8px;
    margin: 0px;
}}

QScrollBar::handle:vertical {{
    background: {BORDER_STRONG};
    min-height: 24px;
    border-radius: 4px;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QGroupBox {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: bold;
    color: {TEXT_PRIMARY};
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    color: {TEXT_SECONDARY};
    background-color: {BG_APP};
}}

QLabel {{
    background-color: transparent;
    color: {TEXT_PRIMARY};
}}

QPushButton {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: #273549;
    border-color: {ACCENT_HOVER};
}}

QPushButton:pressed {{
    background-color: {BG_INPUT};
}}

QPushButton:checked {{
    background-color: #0C4A6E;
    color: #E0F2FE;
    border: 1px solid {ACCENT_HOVER};
}}

QPushButton:disabled {{
    background-color: {BG_SURFACE};
    color: #64748B;
    border-color: {BORDER_SUBTLE};
}}

QPushButton[role="primary"] {{
    background-color: #065F46;
    color: #ECFDF5;
    border: 1px solid {ACCENT_INK};
}}

QPushButton[role="primary"]:hover {{
    background-color: #047857;
}}

QPushButton[role="primary"]:disabled {{
    background-color: {BG_SURFACE};
    color: #64748B;
    border-color: {BORDER_SUBTLE};
}}

QPushButton[role="danger"] {{
    background-color: #450A0A;
    color: #FEE2E2;
    border: 1px solid {ACCENT_DANGER};
}}

QPushButton[role="danger"]:hover {{
    background-color: #7F1D1D;
}}

QPushButton[role="subtle"] {{
    background-color: transparent;
    color: {TEXT_MUTED};
    border: 1px solid {BORDER_SUBTLE};
    padding: 4px 8px;
    font-size: 11px;
}}

QPushButton[role="subtle"]:hover {{
    color: {TEXT_PRIMARY};
    border-color: {BORDER_STRONG};
}}

QLineEdit, QPlainTextEdit, QComboBox, QDoubleSpinBox {{
    background-color: {BG_INPUT};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: #0284C7;
}}

QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {ACCENT_HOVER};
}}

QLineEdit:disabled {{
    background-color: {BG_SURFACE};
    color: {TEXT_MUTED};
}}

QComboBox QAbstractItemView {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    selection-background-color: #0C4A6E;
}}

QProgressBar {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 5px;
    text-align: center;
    color: {TEXT_PRIMARY};
    min-height: 16px;
}}

QProgressBar::chunk {{
    background-color: {ACCENT_INK};
    border-radius: 4px;
}}

QSlider::groove:horizontal {{
    background: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    height: 6px;
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: {ACCENT_HOVER};
    border: 2px solid {TEXT_PRIMARY};
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
}}

QSlider::sub-page:horizontal {{
    background: #0284C7;
    border-radius: 3px;
}}

QRadioButton, QCheckBox {{
    color: {TEXT_PRIMARY};
    spacing: 6px;
}}

QRadioButton::indicator, QCheckBox::indicator {{
    width: 15px;
    height: 15px;
}}
"""


DARK_THEME_STYLESHEET: Final[str] = build_app_stylesheet()
