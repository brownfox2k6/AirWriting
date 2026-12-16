"""Reusable PyQt6 form widgets for Borg CR10, NASA-TLX, and SUS + ranking."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent, QMouseEvent
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)

from airwriting.experiment.questionnaires import (
    NASA_TLX_SUBSCALES,
    compute_nasa_tlx_total,
    validate_mechanism_ranking,
)

BORG_CR10_SCALE: Final[tuple[tuple[float, str], ...]] = (
    (0.0, "0 — Không mỏi"),
    (0.5, "0.5 — Rất, rất nhẹ"),
    (1.0, "1 — Rất nhẹ"),
    (2.0, "2 — Nhẹ"),
    (3.0, "3 — Vừa phải"),
    (4.0, "4 — Hơi nặng"),
    (5.0, "5 — Nặng / Mệt"),
    (6.0, "6"),
    (7.0, "7 — Rất nặng"),
    (8.0, "8"),
    (9.0, "9 — Cực kỳ nặng"),
    (10.0, "10 — Tối đa"),
)

_BORG_SUBTITLES: Final[dict[float, str]] = {
    0.0: "Không mỏi",
    0.5: "Rất, rất nhẹ",
    1.0: "Rất nhẹ",
    2.0: "Nhẹ",
    3.0: "Vừa phải",
    4.0: "Hơi nặng",
    5.0: "Nặng / Mệt",
    6.0: "Nặng hơn",
    7.0: "Rất nặng",
    8.0: "Rất nặng +",
    9.0: "Cực kỳ nặng",
    10.0: "Tối đa",
}

_NASA_TLX_METADATA: Final[dict[str, tuple[str, str, str, str]]] = {
    "mental": (
        "Áp lực trí óc",
        "Mental Demand",
        "Rất thấp (0)",
        "Rất cao (100)",
    ),
    "physical": (
        "Mỏi thể chất / tay vai",
        "Physical Demand",
        "Rất thấp (0)",
        "Rất cao (100)",
    ),
    "temporal": (
        "Áp lực thời gian",
        "Temporal Demand",
        "Rất thấp (0)",
        "Rất cao (100)",
    ),
    "performance": (
        "Tự đánh giá kết quả",
        "Performance",
        "Tốt (0)",
        "Kém (100)",
    ),
    "effort": (
        "Nỗ lực bỏ ra",
        "Effort",
        "Rất ít (0)",
        "Rất nhiều (100)",
    ),
    "frustration": (
        "Mức độ ức chế / khó chịu",
        "Frustration",
        "Rất thấp (0)",
        "Rất cao (100)",
    ),
}

_NASA_PRESET_VALUES: Final[tuple[int, ...]] = (0, 25, 50, 75, 100)

SUS_QUESTIONS_VI: Final[tuple[str, ...]] = (
    "1. Tôi nghĩ mình muốn sử dụng hệ thống này thường xuyên.",
    "2. Tôi thấy hệ thống này phức tạp một cách không cần thiết.",
    "3. Tôi thấy hệ thống này dễ sử dụng.",
    "4. Tôi nghĩ mình cần sự hỗ trợ kỹ thuật để có thể sử dụng hệ thống này.",
    "5. Tôi thấy các chức năng trong hệ thống được tích hợp rất tốt.",
    "6. Tôi nghĩ hệ thống này còn quá nhiều điểm thiếu nhất quán.",
    "7. Tôi tin rằng hầu hết mọi người sẽ học cách dùng hệ thống này rất nhanh.",
    "8. Tôi thấy hệ thống này rất rườm rà và gượng gạo khi thao tác.",
    "9. Tôi cảm thấy rất tự tin khi sử dụng hệ thống này.",
    "10. Tôi phải học quá nhiều thứ mới trước khi có thể bắt đầu dùng hệ thống.",
)

_MECHANISM_OPTIONS: Final[tuple[tuple[str, str], ...]] = (
    ("M1", "M1 — Dwell-Velocity"),
    ("M2", "M2 — Chụm ngón (Pinch)"),
    ("M3", "M3 — Phím Space"),
)

_SLIDER_QSS = """
QSlider::groove:horizontal {
    height: 8px;
    background: #0F172A;
    border: 1px solid #334155;
    border-radius: 4px;
}
QSlider::sub-page:horizontal {
    background: #0284C7;
    border-radius: 4px;
}
QSlider::handle:horizontal {
    background: #38BDF8;
    border: 2px solid #E0F2FE;
    width: 18px;
    height: 18px;
    margin: -6px 0;
    border-radius: 9px;
}
QSlider::handle:horizontal:hover {
    background: #10D692;
    border-color: #ECFDF5;
}
"""

_LIKERT_RADIO_QSS = """
QRadioButton {
    background-color: #0F172A;
    color: #CBD5E1;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 4px 0px;
    min-width: 36px;
    max-width: 42px;
    min-height: 26px;
    font-size: 13px;
    font-weight: 700;
}
QRadioButton::indicator {
    width: 0px;
    height: 0px;
}
QRadioButton:hover {
    border-color: #38BDF8;
    color: #F8FAFC;
    background-color: #1E293B;
}
QRadioButton:checked {
    background-color: #0C4A6E;
    color: #E0F2FE;
    border: 2px solid #38BDF8;
}
"""


def _apply_status_pill_style(
    label: QLabel,
    kind: Literal["neutral", "warn", "error", "ok"] = "neutral",
) -> None:
    styles = {
        "neutral": (
            "background-color: #1E293B; color: #CBD5E1; border: 1px solid #334155; "
            "border-radius: 6px; padding: 6px 10px; font-size: 12px;"
        ),
        "warn": (
            "background-color: #451A03; color: #FDE68A; border: 1px solid #F59E0B; "
            "border-radius: 6px; padding: 6px 10px; font-size: 12px; font-weight: 600;"
        ),
        "error": (
            "background-color: #450A0A; color: #FECACA; border: 1px solid #EF4444; "
            "border-radius: 6px; padding: 6px 10px; font-size: 12px; font-weight: 600;"
        ),
        "ok": (
            "background-color: #064E3B; color: #A7F3D0; border: 1px solid #10D692; "
            "border-radius: 6px; padding: 6px 10px; font-size: 12px; font-weight: 600;"
        ),
    }
    label.setStyleSheet(styles[kind])


def _make_progress_bar(maximum: int) -> QProgressBar:
    bar = QProgressBar()
    bar.setRange(0, maximum)
    bar.setValue(0)
    bar.setTextVisible(False)
    bar.setFixedHeight(6)
    bar.setStyleSheet(
        "QProgressBar { background-color: #0F172A; border: 1px solid #334155; "
        "border-radius: 3px; } "
        "QProgressBar::chunk { background-color: #10D692; border-radius: 3px; }"
    )
    return bar


class _ClickJumpSlider(QSlider):
    """Horizontal 0–100 slider supporting click-to-jump and drag snapped to steps of 5."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, cast(Any, parent))
        self.setRange(0, 100)
        self.setSingleStep(5)
        self.setPageStep(10)
        self.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.setTickInterval(10)
        self.setValue(50)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(28)
        self.setStyleSheet(_SLIDER_QSS)

    def _value_for_pos_x(self, pos_x: float) -> int:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        style = self.style()
        if style is not None:
            groove = style.subControlRect(
                QStyle.ComplexControl.CC_Slider,
                opt,
                QStyle.SubControl.SC_SliderGroove,
                self,
            )
            handle = style.subControlRect(
                QStyle.ComplexControl.CC_Slider,
                opt,
                QStyle.SubControl.SC_SliderHandle,
                self,
            )
            span_min = groove.left() + handle.width() / 2.0
            span_max = groove.right() - handle.width() / 2.0
            span = max(1.0, span_max - span_min)
            ratio = min(1.0, max(0.0, (pos_x - span_min) / span))
        else:
            ratio = min(1.0, max(0.0, pos_x / max(1.0, float(self.width()))))
        raw = self.minimum() + ratio * (self.maximum() - self.minimum())
        snapped = round(raw / 5.0) * 5
        return max(self.minimum(), min(self.maximum(), int(snapped)))

    def mousePressEvent(self, ev: QMouseEvent | None) -> None:
        if ev is not None and ev.button() == Qt.MouseButton.LeftButton:
            self.sliderPressed.emit()
            self.setValue(self._value_for_pos_x(ev.position().x()))
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent | None) -> None:
        if ev is not None and (ev.buttons() & Qt.MouseButton.LeftButton):
            self.setValue(self._value_for_pos_x(ev.position().x()))
            ev.accept()
            return
        super().mouseMoveEvent(ev)


@dataclass(frozen=True)
class SusRankingSubmission:
    """Payload emitted by ``SusRankingFormWidget.submitted`` when all fields are valid."""

    sus_answers: tuple[int, ...]
    rank_1st: str
    rank_2nd: str
    rank_3rd: str
    comment: str


class BorgFormWidget(QWidget):
    """Borg CR10 (0–10) fatigue rating widget with mandatory selection before submit."""

    submitted = pyqtSignal(float, arguments=["score"])

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        title: str = "Đánh giá mức độ mỏi tay (Borg CR10)",
        prompt: str = "Vui lòng chọn mức độ mỏi tay hiện tại của bạn trước khi tiếp tục:",
    ) -> None:
        super().__init__(cast(Any, parent))
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        card = QFrame(self)
        card.setObjectName("borgFormCard")
        card.setStyleSheet(
            "QFrame#borgFormCard { background-color: #111827; border: 1px solid #293548; "
            "border-radius: 10px; }"
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        title_label = QLabel(title, card)
        title_label.setWordWrap(True)
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #F8FAFC;")
        prompt_label = QLabel(prompt, card)
        prompt_label.setWordWrap(True)
        prompt_label.setStyleSheet("color: #CBD5E1; font-size: 13px;")
        legend_label = QLabel(
            "Nhẹ: 0–2 (Xanh)  ·  Trung bình: 3–5 (Vàng)  ·  Nặng: 6–10 (Đỏ)  ·  "
            "Phím nhanh: 0–9 + Enter",
            card,
        )
        legend_label.setWordWrap(True)
        legend_label.setStyleSheet("color: #94A3B8; font-size: 11px;")
        layout.addWidget(title_label)
        layout.addWidget(prompt_label)
        layout.addWidget(legend_label)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._scale_buttons: dict[float, QPushButton] = {}
        self._selected_value: float | None = None

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        for idx, (score, _legacy_text) in enumerate(BORG_CR10_SCALE):
            subtitle = _BORG_SUBTITLES.get(score, "")
            btn = QPushButton(f"{score:g}\n{subtitle}", card)
            btn.setCheckable(True)
            btn.setMinimumHeight(54)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(self._button_stylesheet_for_score(score))
            self._group.addButton(btn, idx)
            self._scale_buttons[score] = btn
            btn.clicked.connect(lambda _checked, val=score: self._on_score_picked(val))
            grid.addWidget(btn, idx // 4, idx % 4)
        layout.addLayout(grid)

        self._selection_label = QLabel("Chưa chọn mức mỏi tay (bắt buộc chọn 1 mức).", card)
        self._selection_label.setWordWrap(True)
        _apply_status_pill_style(self._selection_label, "warn")
        layout.addWidget(self._selection_label)

        self._submit_btn = QPushButton("Tiếp tục", card)
        self._submit_btn.setProperty("role", "primary")
        self._submit_btn.setMinimumHeight(42)
        self._submit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._submit_btn.setEnabled(False)
        self._submit_btn.clicked.connect(self.submit)
        layout.addWidget(self._submit_btn)

        outer.addWidget(card)

    @staticmethod
    def _button_stylesheet_for_score(score: float) -> str:
        if score <= 2.0:
            checked_bg, border_color, checked_fg = "#064E3B", "#10D692", "#ECFDF5"
        elif score <= 5.0:
            checked_bg, border_color, checked_fg = "#451A03", "#F59E0B", "#FEF3C7"
        else:
            checked_bg, border_color, checked_fg = "#450A0A", "#EF4444", "#FEE2E2"
        return (
            "QPushButton { background-color: #1E293B; color: #E2E8F0; "
            "border: 1px solid #334155; border-radius: 8px; padding: 6px; "
            "font-size: 12px; font-weight: 600; } "
            f"QPushButton:hover {{ border-color: {border_color}; background-color: #273549; }} "
            f"QPushButton:checked {{ background-color: {checked_bg}; color: {checked_fg}; "
            f"border: 2px solid {border_color}; font-weight: 700; }}"
        )

    @property
    def scale_buttons(self) -> dict[float, QPushButton]:
        """Mapping from discrete Borg CR10 score to its selectable button."""
        return dict(self._scale_buttons)

    @property
    def submit_button(self) -> QPushButton:
        """Return the Tiếp tục action button."""
        return self._submit_btn

    def value(self) -> float | None:
        """Return selected Borg CR10 rating, or ``None`` if unanswered."""
        return self._selected_value

    def set_value(self, score: float) -> None:
        """Programmatically select a discrete Borg CR10 score and update form validity."""
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ValueError(f"Unsupported Borg CR10 scale value: {score!r}")
        matched_key = next(
            (key for key in self._scale_buttons if abs(key - float(score)) < 1e-9),
            None,
        )
        if matched_key is None:
            raise ValueError(f"Unsupported Borg CR10 scale value: {score!r}")
        self._scale_buttons[matched_key].setChecked(True)
        self._on_score_picked(matched_key)

    def reset(self) -> None:
        """Clear the selected rating and disable submission."""
        self._group.setExclusive(False)
        for btn in self._scale_buttons.values():
            btn.setChecked(False)
        self._group.setExclusive(True)
        self._selected_value = None
        self._selection_label.setText("Chưa chọn mức mỏi tay (bắt buộc chọn 1 mức).")
        _apply_status_pill_style(self._selection_label, "warn")
        self._submit_btn.setEnabled(False)

    def submit(self) -> bool:
        """Emit ``submitted(value)`` if selected and return True; otherwise return False."""
        if self._selected_value is None:
            return False
        self.submitted.emit(float(self._selected_value))
        return True

    def keyPressEvent(self, a0: QKeyEvent | None) -> None:
        if a0 is not None:
            key = a0.key()
            if Qt.Key.Key_0 <= key <= Qt.Key.Key_9:
                self.set_value(float(key - Qt.Key.Key_0))
                a0.accept()
                return
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._selected_value is not None:
                self.submit()
                a0.accept()
                return
        super().keyPressEvent(a0)

    def _on_score_picked(self, score: float) -> None:
        self._selected_value = float(score)
        subtitle = _BORG_SUBTITLES.get(float(score), "")
        suffix = f" ({subtitle})" if subtitle else ""
        self._selection_label.setText(f"Đã chọn mức mỏi tay: {score:g} / 10{suffix}")
        _apply_status_pill_style(
            self._selection_label,
            "ok" if score <= 2.0 else ("warn" if score <= 5.0 else "error"),
        )
        self._submit_btn.setEnabled(True)


class NasaTlxFormWidget(QWidget):
    """NASA-TLX 6-subscale workload slider form requiring all subscales before submit."""

    submitted = pyqtSignal(dict, arguments=["subscales"])

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        header_card = QFrame(self)
        header_card.setObjectName("nasaHeaderCard")
        header_card.setStyleSheet(
            "QFrame#nasaHeaderCard { background-color: #111827; border: 1px solid #293548; "
            "border-radius: 10px; }"
        )
        header_layout = QVBoxLayout(header_card)
        header_layout.setContentsMargins(14, 12, 14, 12)
        header_layout.setSpacing(6)

        title_label = QLabel("Bảng hỏi tải công việc NASA-TLX (0–100)", header_card)
        title_label.setWordWrap(True)
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #F8FAFC;")
        subtitle_label = QLabel(
            "Nhấp trực tiếp lên thanh trượt, kéo con trỏ hoặc bấm nhanh mức gợi ý (0–100):",
            header_card,
        )
        subtitle_label.setWordWrap(True)
        subtitle_label.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        self._progress_bar = _make_progress_bar(len(NASA_TLX_SUBSCALES))
        header_layout.addWidget(title_label)
        header_layout.addWidget(subtitle_label)
        header_layout.addWidget(self._progress_bar)
        layout.addWidget(header_card)

        self._cards: dict[str, QFrame] = {}
        self._sliders: dict[str, QSlider] = {}
        self._value_labels: dict[str, QLabel] = {}
        self._touched: dict[str, bool] = {key: False for key in NASA_TLX_SUBSCALES}

        for key in NASA_TLX_SUBSCALES:
            title_vi, eng_tag, low_label, high_label = _NASA_TLX_METADATA[key]
            card = QFrame(self)
            card.setObjectName(f"nasaCard_{key}")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(14, 10, 14, 10)
            card_layout.setSpacing(6)

            top_row = QHBoxLayout()
            top_row.setSpacing(8)
            title_col = QLabel(f"{title_vi}  ·  {eng_tag}", card)
            title_col.setWordWrap(True)
            title_col.setStyleSheet("font-size: 13px; font-weight: 700; color: #F8FAFC;")

            val_label = QLabel("Chưa chọn", card)
            val_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            val_label.setMinimumWidth(88)
            top_row.addWidget(title_col, stretch=1)
            top_row.addWidget(val_label)
            card_layout.addLayout(top_row)

            slider_row = QHBoxLayout()
            slider_row.setSpacing(10)
            low_lbl = QLabel(low_label, card)
            low_lbl.setMinimumWidth(92)
            low_lbl.setStyleSheet("color: #94A3B8; font-size: 11px;")
            slider = _ClickJumpSlider(card)
            high_lbl = QLabel(high_label, card)
            high_lbl.setMinimumWidth(92)
            high_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            high_lbl.setStyleSheet("color: #94A3B8; font-size: 11px;")

            slider.valueChanged.connect(lambda val, k=key: self._mark_touched(k, float(val)))
            slider.sliderPressed.connect(lambda k=key: self._mark_touched(k, None))

            slider_row.addWidget(low_lbl)
            slider_row.addWidget(slider, stretch=1)
            slider_row.addWidget(high_lbl)
            card_layout.addLayout(slider_row)

            preset_row = QHBoxLayout()
            preset_row.setSpacing(6)
            preset_caption = QLabel("Chọn nhanh:", card)
            preset_caption.setStyleSheet("color: #64748B; font-size: 11px;")
            preset_row.addWidget(preset_caption)
            for preset in _NASA_PRESET_VALUES:
                chip = QPushButton(str(preset), card)
                chip.setProperty("role", "subtle")
                chip.setMinimumWidth(42)
                chip.setCursor(Qt.CursorShape.PointingHandCursor)
                chip.clicked.connect(lambda _checked=False, k=key, p=preset: self.set_value(k, p))
                preset_row.addWidget(chip)
            preset_row.addStretch(1)
            card_layout.addLayout(preset_row)

            layout.addWidget(card)
            self._cards[key] = card
            self._sliders[key] = slider
            self._value_labels[key] = val_label
            self._style_subscale_card(key, touched=False)

        self._summary_label = QLabel("", self)
        self._summary_label.setWordWrap(True)
        layout.addWidget(self._summary_label)

        self._submit_btn = QPushButton("Tiếp tục", self)
        self._submit_btn.setProperty("role", "primary")
        self._submit_btn.setMinimumHeight(42)
        self._submit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._submit_btn.setEnabled(False)
        self._submit_btn.clicked.connect(self.submit)
        layout.addWidget(self._submit_btn)
        self._refresh_summary()

    def _style_subscale_card(self, key: str, *, touched: bool) -> None:
        card = self._cards[key]
        val_label = self._value_labels[key]
        border = "#10D692" if touched else "#293548"
        bg = "#0F1B2D" if touched else "#111827"
        card.setStyleSheet(
            f"QFrame#nasaCard_{key} {{ background-color: {bg}; border: 1px solid {border}; "
            "border-radius: 8px; }"
        )
        if touched:
            val_label.setStyleSheet(
                "background-color: #064E3B; color: #A7F3D0; border: 1px solid #10D692; "
                "border-radius: 10px; padding: 2px 8px; font-size: 11px; font-weight: 700;"
            )
        else:
            val_label.setStyleSheet(
                "background-color: #451A03; color: #FDE68A; border: 1px solid #F59E0B; "
                "border-radius: 10px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
            )

    @property
    def sliders(self) -> dict[str, QSlider]:
        """Mapping from canonical NASA-TLX subscale key to its ``QSlider``."""
        return dict(self._sliders)

    @property
    def submit_button(self) -> QPushButton:
        """Return the Tiếp tục action button."""
        return self._submit_btn

    def is_complete(self) -> bool:
        """Return True once all 6 subscales have been touched or explicitly set."""
        return all(self._touched.values())

    def values(self) -> dict[str, float] | None:
        """Return all 6 subscale floats in ``[0.0, 100.0]``, or ``None`` if incomplete."""
        if not self.is_complete():
            return None
        return {key: float(self._sliders[key].value()) for key in NASA_TLX_SUBSCALES}

    def set_value(self, key: str, value: float) -> None:
        """Set one NASA-TLX subscale value in ``[0, 100]`` and mark it touched."""
        if key not in self._sliders:
            raise ValueError(f"Unknown NASA-TLX subscale: {key!r}")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not (0 <= value <= 100)
        ):
            raise ValueError(f"NASA-TLX value must be in [0, 100], got {value!r}")
        rounded = round(float(value))
        with QSignalBlocker(self._sliders[key]):
            self._sliders[key].setValue(rounded)
        self._mark_touched(key, float(rounded))

    def set_values(self, subscales: Mapping[str, float]) -> None:
        """Set all 6 subscales atomically from a mapping."""
        compute_nasa_tlx_total(subscales)
        for key in NASA_TLX_SUBSCALES:
            self.set_value(key, subscales[key])

    def reset(self) -> None:
        """Reset all sliders to neutral untouched state and disable submit."""
        for key in NASA_TLX_SUBSCALES:
            with QSignalBlocker(self._sliders[key]):
                self._sliders[key].setValue(50)
            self._touched[key] = False
            self._value_labels[key].setText("Chưa chọn")
            self._style_subscale_card(key, touched=False)
        self._refresh_summary()

    def submit(self) -> bool:
        """Emit ``submitted(values)`` if all 6 subscales are complete."""
        data = self.values()
        if data is None:
            return False
        self.submitted.emit(data)
        return True

    def keyPressEvent(self, a0: QKeyEvent | None) -> None:
        if (
            a0 is not None
            and a0.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and self.is_complete()
        ):
            self.submit()
            a0.accept()
            return
        super().keyPressEvent(a0)

    def _mark_touched(self, key: str, explicit_value: float | None) -> None:
        val = float(self._sliders[key].value()) if explicit_value is None else explicit_value
        self._touched[key] = True
        self._value_labels[key].setText(f"{val:.0f} / 100")
        self._style_subscale_card(key, touched=True)
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        done_count = sum(1 for done in self._touched.values() if done)
        missing_count = len(NASA_TLX_SUBSCALES) - done_count
        self._progress_bar.setValue(done_count)
        if missing_count == 0:
            total = compute_nasa_tlx_total(
                {key: float(self._sliders[key].value()) for key in NASA_TLX_SUBSCALES}
            )
            self._summary_label.setText(
                f"Đã hoàn tất 6/6 thang · Điểm tải NASA-TLX trung bình: {total:.1f} / 100"
            )
            _apply_status_pill_style(self._summary_label, "ok")
            self._submit_btn.setEnabled(True)
        else:
            self._summary_label.setText(f"Còn {missing_count} / 6 thang đánh giá chưa chọn.")
            _apply_status_pill_style(self._summary_label, "warn")
            self._submit_btn.setEnabled(False)


class SusRankingFormWidget(QWidget):
    """Combined 10-item SUS questionnaire, strict M1/M2/M3 ranking, and comment form."""

    submitted = pyqtSignal(object, arguments=["submission"])

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(10)

        header_card = QFrame(self)
        header_card.setObjectName("susHeaderCard")
        header_card.setStyleSheet(
            "QFrame#susHeaderCard { background-color: #111827; border: 1px solid #293548; "
            "border-radius: 10px; }"
        )
        header_layout = QVBoxLayout(header_card)
        header_layout.setContentsMargins(14, 12, 14, 12)
        header_layout.setSpacing(6)

        title_label = QLabel("Bảng hỏi SUS (10 câu) & Xếp hạng ưu tiên cơ chế", header_card)
        title_label.setWordWrap(True)
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #F8FAFC;")
        self._title_label = title_label
        scale_legend = QLabel(
            "Thang 1 → 5:   1 = Rất không đồng ý   ·   3 = Trung lập   ·   5 = Hoàn toàn đồng ý",
            header_card,
        )
        scale_legend.setWordWrap(True)
        scale_legend.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        self._progress_bar = _make_progress_bar(len(SUS_QUESTIONS_VI) + 3)
        header_layout.addWidget(title_label)
        header_layout.addWidget(scale_legend)
        header_layout.addWidget(self._progress_bar)
        root_layout.addWidget(header_card)

        matrix_card = QFrame(self)
        matrix_card.setObjectName("susMatrixCard")
        matrix_card.setStyleSheet(
            "QFrame#susMatrixCard { background-color: #111827; border: 1px solid #293548; "
            "border-radius: 10px; }"
        )
        matrix_layout = QVBoxLayout(matrix_card)
        matrix_layout.setContentsMargins(12, 10, 12, 10)
        matrix_layout.setSpacing(4)

        col_header = QHBoxLayout()
        col_header.setContentsMargins(8, 2, 6, 4)
        col_header.setSpacing(8)
        q_head_lbl = QLabel("Nội dung nhận định", matrix_card)
        q_head_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 700;")
        col_header.addWidget(q_head_lbl, stretch=1)
        anchor_row = QHBoxLayout()
        anchor_row.setSpacing(6)
        for score in range(1, 6):
            num_lbl = QLabel(str(score), matrix_card)
            num_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            num_lbl.setFixedWidth(38)
            num_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 700;")
            anchor_row.addWidget(num_lbl)
        col_header.addLayout(anchor_row)
        matrix_layout.addLayout(col_header)

        self._sus_groups: list[QButtonGroup] = []
        self._sus_buttons: list[dict[int, QRadioButton]] = []
        self._sus_indicators: list[QFrame] = []
        for idx, question_text in enumerate(SUS_QUESTIONS_VI):
            row_frame = QFrame(matrix_card)
            row_bg = "#162032" if idx % 2 == 0 else "#111827"
            row_frame.setStyleSheet(f"QFrame {{ background-color: {row_bg}; border-radius: 6px; }}")
            row_layout = QHBoxLayout(row_frame)
            row_layout.setContentsMargins(6, 6, 6, 6)
            row_layout.setSpacing(8)

            indicator = QFrame(row_frame)
            indicator.setFixedWidth(4)
            indicator.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
            indicator.setStyleSheet("background-color: #334155; border-radius: 2px;")

            q_label = QLabel(question_text, row_frame)
            q_label.setWordWrap(True)
            q_label.setStyleSheet("color: #F1F5F9; font-size: 13px; background: transparent;")

            group = QButtonGroup(self)
            group.setExclusive(True)
            btn_map: dict[int, QRadioButton] = {}
            radios_row = QHBoxLayout()
            radios_row.setSpacing(6)
            for score in range(1, 6):
                radio = QRadioButton(str(score), row_frame)
                radio.setStyleSheet(_LIKERT_RADIO_QSS)
                radio.setCursor(Qt.CursorShape.PointingHandCursor)
                group.addButton(radio, score)
                btn_map[score] = radio
                radio.toggled.connect(lambda _checked: self._refresh_validation())
                radios_row.addWidget(radio)

            row_layout.addWidget(indicator)
            row_layout.addWidget(q_label, stretch=1)
            row_layout.addLayout(radios_row)
            matrix_layout.addWidget(row_frame)
            self._sus_groups.append(group)
            self._sus_buttons.append(btn_map)
            self._sus_indicators.append(indicator)
        root_layout.addWidget(matrix_card)

        rank_card = QFrame(self)
        rank_card.setObjectName("susRankCard")
        rank_card.setStyleSheet(
            "QFrame#susRankCard { background-color: #111827; border: 1px solid #293548; "
            "border-radius: 10px; }"
        )
        rank_card_layout = QVBoxLayout(rank_card)
        rank_card_layout.setContentsMargins(14, 12, 14, 12)
        rank_card_layout.setSpacing(8)

        rank_header = QHBoxLayout()
        rank_title = QLabel(
            "Xếp hạng cơ chế yêu thích (chọn đủ 3 hạng không trùng nhau)",
            rank_card,
        )
        rank_title.setWordWrap(True)
        rank_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #F8FAFC;")
        self._reset_rank_btn = QPushButton("Đặt lại xếp hạng", rank_card)
        self._reset_rank_btn.setProperty("role", "subtle")
        self._reset_rank_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._reset_rank_btn.clicked.connect(self._reset_ranking)
        rank_header.addWidget(rank_title, stretch=1)
        rank_header.addWidget(self._reset_rank_btn)
        rank_card_layout.addLayout(rank_header)

        rank_layout = QHBoxLayout()
        rank_layout.setSpacing(10)
        self._rank_combos: list[QComboBox] = []
        for rank_title_text in ("🥇 Hạng 1 (Tốt nhất):", "🥈 Hạng 2:", "🥉 Hạng 3:"):
            col_layout = QVBoxLayout()
            col_layout.setSpacing(4)
            col_lbl = QLabel(rank_title_text, rank_card)
            col_lbl.setStyleSheet("color: #CBD5E1; font-size: 12px; font-weight: 600;")
            combo = QComboBox(rank_card)
            combo.setMinimumHeight(36)
            combo.setCursor(Qt.CursorShape.PointingHandCursor)
            combo.addItem("-- Chọn cơ chế --", None)
            for mech_id, mech_label in _MECHANISM_OPTIONS:
                combo.addItem(mech_label, mech_id)
            combo.currentIndexChanged.connect(lambda _idx: self._refresh_validation())
            col_layout.addWidget(col_lbl)
            col_layout.addWidget(combo)
            rank_layout.addLayout(col_layout, stretch=1)
            self._rank_combos.append(combo)
        rank_card_layout.addLayout(rank_layout)
        self._rank_card = rank_card
        self._ranking_enabled = True
        root_layout.addWidget(rank_card)

        comment_card = QFrame(self)
        comment_card.setObjectName("susCommentCard")
        comment_card.setStyleSheet(
            "QFrame#susCommentCard { background-color: #111827; border: 1px solid #293548; "
            "border-radius: 10px; }"
        )
        comment_layout = QVBoxLayout(comment_card)
        comment_layout.setContentsMargins(14, 10, 14, 10)
        comment_layout.setSpacing(6)
        comment_lbl = QLabel("Nhận xét thêm (không bắt buộc)", comment_card)
        comment_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #F8FAFC;")
        self._comment_edit = QPlainTextEdit(comment_card)
        self._comment_edit.setPlaceholderText("Ghi nhận cảm nhận, góp ý về 3 cơ chế...")
        self._comment_edit.setMaximumHeight(80)
        comment_layout.addWidget(comment_lbl)
        comment_layout.addWidget(self._comment_edit)
        root_layout.addWidget(comment_card)

        self._validation_label = QLabel("", self)
        self._validation_label.setWordWrap(True)
        root_layout.addWidget(self._validation_label)

        self._submit_btn = QPushButton("Hoàn tất bảng hỏi", self)
        self._submit_btn.setProperty("role", "primary")
        self._submit_btn.setMinimumHeight(42)
        self._submit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._submit_btn.setEnabled(False)
        self._submit_btn.clicked.connect(self.submit)
        root_layout.addWidget(self._submit_btn)

        self._refresh_validation()

    def _reset_ranking(self) -> None:
        for combo in self._rank_combos:
            with QSignalBlocker(combo):
                combo.setCurrentIndex(0)
        self._refresh_validation()

    @property
    def sus_groups(self) -> tuple[QButtonGroup, ...]:
        """Button groups corresponding to the 10 SUS questions."""
        return tuple(self._sus_groups)

    @property
    def rank_combos(self) -> tuple[QComboBox, QComboBox, QComboBox]:
        """Three ``QComboBox`` controls for ``(rank_1st, rank_2nd, rank_3rd)``."""
        return (self._rank_combos[0], self._rank_combos[1], self._rank_combos[2])

    @property
    def reset_ranking_button(self) -> QPushButton:
        """Button that clears all three mechanism ranking dropdowns."""
        return self._reset_rank_btn

    @property
    def comment_edit(self) -> QPlainTextEdit:
        """Free-text comment box."""
        return self._comment_edit

    @property
    def validation_label(self) -> QLabel:
        """Inline Vietnamese status/warning label."""
        return self._validation_label

    @property
    def submit_button(self) -> QPushButton:
        """Return the submit button."""
        return self._submit_btn

    def sus_answers(self) -> tuple[int, ...] | None:
        """Return all 10 SUS scores (1–5) or ``None`` if any question is unanswered."""
        selected = [group.checkedId() for group in self._sus_groups]
        if any(score < 1 for score in selected):
            return None
        return tuple(selected)

    def ranking(self) -> tuple[str, str, str] | None:
        """Return valid ``(rank_1st, rank_2nd, rank_3rd)`` permutation or ``None``."""
        raw = [combo.currentData() for combo in self._rank_combos]
        if any(not isinstance(item, str) for item in raw):
            return None
        r1, r2, r3 = str(raw[0]), str(raw[1]), str(raw[2])
        try:
            return validate_mechanism_ranking(r1, r2, r3)
        except ValueError:
            return None

    def comment(self) -> str:
        """Return the trimmed comment string."""
        return self._comment_edit.toPlainText().strip()

    def is_valid(self) -> bool:
        """Return True when all 10 SUS items (and ranking when enabled) are filled."""
        if not self._ranking_enabled:
            return self.sus_answers() is not None
        return self.sus_answers() is not None and self.ranking() is not None

    @property
    def ranking_enabled(self) -> bool:
        """Whether M1/M2/M3 preference ranking is shown and required."""
        return self._ranking_enabled

    def set_ranking_enabled(self, enabled: bool) -> None:
        """Show or hide the M1/M2/M3 preference ranking card for multi- vs single-mechanism runs."""
        flag = bool(enabled)
        if flag == self._ranking_enabled:
            return
        self._ranking_enabled = flag
        self._rank_card.setVisible(flag)
        self._progress_bar.setMaximum(len(SUS_QUESTIONS_VI) + (3 if flag else 0))
        self._title_label.setText(
            "Bảng hỏi SUS (10 câu) & Xếp hạng ưu tiên cơ chế"
            if flag
            else "Bảng hỏi SUS (10 câu) — Đánh giá trải nghiệm M2 (Chụm ngón)"
        )
        self._comment_edit.setPlaceholderText(
            "Ghi nhận cảm nhận, góp ý về 3 cơ chế..."
            if flag
            else "Ghi nhận cảm nhận, góp ý về cơ chế M2 (Chụm ngón)..."
        )
        self._refresh_validation()

    def set_sus_answer(self, item_1_based: int, score: int) -> None:
        """Programmatically select a Likert score (1–5) for question ``1..10``."""
        if (
            isinstance(item_1_based, bool)
            or not isinstance(item_1_based, int)
            or not (1 <= item_1_based <= 10)
        ):
            raise ValueError(f"item_1_based must be in 1..10, got {item_1_based!r}")
        if isinstance(score, bool) or not isinstance(score, int) or not (1 <= score <= 5):
            raise ValueError(f"SUS score must be an integer in 1..5, got {score!r}")
        self._sus_buttons[item_1_based - 1][score].setChecked(True)

    def set_ranking(self, rank_1st: str, rank_2nd: str, rank_3rd: str) -> None:
        """Programmatically select ``rank_1st, rank_2nd, rank_3rd`` in the 3 dropdowns."""
        for combo, mech in zip(self._rank_combos, (rank_1st, rank_2nd, rank_3rd), strict=True):
            index = combo.findData(mech)
            if index < 0:
                raise ValueError(f"Unknown mechanism option: {mech!r}")
            combo.setCurrentIndex(index)

    def set_comment(self, text: str) -> None:
        """Set qualitative participant feedback text."""
        self._comment_edit.setPlainText(text)

    def reset(self) -> None:
        """Clear all SUS answers, reset rankings and comment, and disable submission."""
        for group, btn_map in zip(self._sus_groups, self._sus_buttons, strict=True):
            group.setExclusive(False)
            for radio in btn_map.values():
                with QSignalBlocker(radio):
                    radio.setChecked(False)
            group.setExclusive(True)
        for combo in self._rank_combos:
            with QSignalBlocker(combo):
                combo.setCurrentIndex(0)
        self._comment_edit.clear()
        self._refresh_validation()

    def submit(self) -> bool:
        """Emit ``submitted(SusRankingSubmission)`` if valid and return True."""
        answers = self.sus_answers()
        if self._ranking_enabled:
            ranks = self.ranking()
            if answers is None or ranks is None:
                return False
            rank_1st, rank_2nd, rank_3rd = ranks
        else:
            if answers is None:
                return False
            rank_1st, rank_2nd, rank_3rd = ("M2", "", "")
        payload = SusRankingSubmission(
            sus_answers=answers,
            rank_1st=rank_1st,
            rank_2nd=rank_2nd,
            rank_3rd=rank_3rd,
            comment=self.comment(),
        )
        self.submitted.emit(payload)
        return True

    def _refresh_validation(self) -> None:
        for group, indicator in zip(self._sus_groups, self._sus_indicators, strict=True):
            answered = group.checkedId() >= 1
            ind_color = "#10D692" if answered else "#334155"
            indicator.setStyleSheet(f"background-color: {ind_color}; border-radius: 2px;")

        answers = self.sus_answers()
        answered_count = sum(1 for group in self._sus_groups if group.checkedId() >= 1)
        unanswered = len(self._sus_groups) - answered_count
        if not self._ranking_enabled:
            self._progress_bar.setValue(answered_count)
            if unanswered > 0:
                self._validation_label.setText(f"Còn {unanswered} / 10 câu hỏi SUS chưa chọn.")
                _apply_status_pill_style(self._validation_label, "warn")
                self._submit_btn.setEnabled(False)
                return
            assert answers is not None
            self._validation_label.setText(
                "Đã nhập đủ dữ liệu hợp lệ. Bấm 'Hoàn tất bảng hỏi' để gửi."
            )
            _apply_status_pill_style(self._validation_label, "ok")
            self._submit_btn.setEnabled(True)
            return

        raw_ranks = [combo.currentData() for combo in self._rank_combos]
        chosen_ranks = [item for item in raw_ranks if isinstance(item, str)]
        counts: dict[str, int] = {}
        for item in chosen_ranks:
            counts[item] = counts.get(item, 0) + 1
        has_duplicates = any(cnt > 1 for cnt in counts.values())

        for combo, raw in zip(self._rank_combos, raw_ranks, strict=True):
            if isinstance(raw, str) and counts.get(raw, 0) > 1:
                combo.setStyleSheet("QComboBox { border: 2px solid #EF4444; }")
            elif isinstance(raw, str):
                combo.setStyleSheet("QComboBox { border: 1px solid #10D692; }")
            else:
                combo.setStyleSheet("")

        unique_ranks = len(set(chosen_ranks))
        self._progress_bar.setValue(answered_count + unique_ranks)

        if has_duplicates:
            self._validation_label.setText(
                "Cảnh báo: Không được chọn trùng cơ chế ở các hạng ưu tiên!"
            )
            _apply_status_pill_style(self._validation_label, "error")
            self._submit_btn.setEnabled(False)
            return
        if unanswered > 0:
            self._validation_label.setText(f"Còn {unanswered} / 10 câu hỏi SUS chưa chọn.")
            _apply_status_pill_style(self._validation_label, "warn")
            self._submit_btn.setEnabled(False)
            return
        if len(chosen_ranks) < 3:
            self._validation_label.setText(
                "Vui lòng chọn đủ xếp hạng ưu tiên Hạng 1, Hạng 2, Hạng 3."
            )
            _apply_status_pill_style(self._validation_label, "warn")
            self._submit_btn.setEnabled(False)
            return

        assert answers is not None
        self._validation_label.setText("Đã nhập đủ dữ liệu hợp lệ. Bấm 'Hoàn tất bảng hỏi' để gửi.")
        _apply_status_pill_style(self._validation_label, "ok")
        self._submit_btn.setEnabled(True)
