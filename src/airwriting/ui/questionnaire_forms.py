"""Reusable PyQt6 form widgets for Borg CR10, NASA-TLX, and SUS + ranking."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, cast

from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from airwriting.experiment.questionnaires import (
    NASA_TLX_SUBSCALES,
    compute_nasa_tlx_total,
    compute_sus_score,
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

_NASA_TLX_METADATA: Final[dict[str, tuple[str, str, str]]] = {
    "mental": ("Tải trí óc (Mental Demand)", "Rất thấp (0)", "Rất cao (100)"),
    "physical": ("Tải thể chất (Physical Demand)", "Rất thấp (0)", "Rất cao (100)"),
    "temporal": ("Áp lực thời gian (Temporal Demand)", "Rất thấp (0)", "Rất cao (100)"),
    "performance": ("Mức độ tự hài lòng kết quả (Performance)", "Tốt (0)", "Kém (100)"),
    "effort": ("Nỗ lực bỏ ra (Effort)", "Rất ít (0)", "Rất nhiều (100)"),
    "frustration": ("Mức độ ức chế / khó chịu (Frustration)", "Rất thấp (0)", "Rất cao (100)"),
}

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
    ("M2", "M2 — Cử chỉ 1/2 ngón"),
    ("M3", "M3 — Phím Space"),
)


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
        layout = QVBoxLayout(self)
        title_label = QLabel(title)
        title_label.setWordWrap(True)
        title_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        prompt_label = QLabel(prompt)
        prompt_label.setWordWrap(True)
        layout.addWidget(title_label)
        layout.addWidget(prompt_label)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._scale_buttons: dict[float, QPushButton] = {}
        self._selected_value: float | None = None

        grid = QGridLayout()
        for idx, (score, label_text) in enumerate(BORG_CR10_SCALE):
            btn = QPushButton(label_text)
            btn.setCheckable(True)
            btn.setMinimumHeight(34)
            self._group.addButton(btn, idx)
            self._scale_buttons[score] = btn
            btn.clicked.connect(lambda _checked, val=score: self._on_score_picked(val))
            grid.addWidget(btn, idx // 3, idx % 3)
        layout.addLayout(grid)

        self._selection_label = QLabel("Chưa chọn mức mỏi tay (bắt buộc chọn 1 mức).")
        self._selection_label.setWordWrap(True)
        layout.addWidget(self._selection_label)

        self._submit_btn = QPushButton("Tiếp tục")
        self._submit_btn.setEnabled(False)
        self._submit_btn.clicked.connect(self.submit)
        layout.addWidget(self._submit_btn)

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
        self._submit_btn.setEnabled(False)

    def submit(self) -> bool:
        """Emit ``submitted(value)`` if selected and return True; otherwise return False."""
        if self._selected_value is None:
            return False
        self.submitted.emit(float(self._selected_value))
        return True

    def _on_score_picked(self, score: float) -> None:
        self._selected_value = float(score)
        self._selection_label.setText(f"Đã chọn mức mỏi tay: {score:g} / 10")
        self._submit_btn.setEnabled(True)


class NasaTlxFormWidget(QWidget):
    """NASA-TLX 6-subscale workload slider form requiring all subscales before submit."""

    submitted = pyqtSignal(dict, arguments=["subscales"])

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        layout = QVBoxLayout(self)
        title_label = QLabel("Bảng hỏi tải công việc NASA-TLX (0–100)")
        title_label.setWordWrap(True)
        title_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        subtitle_label = QLabel("Kéo cả 6 thanh đánh giá bên dưới để mở nút Tiếp tục:")
        subtitle_label.setWordWrap(True)
        layout.addWidget(title_label)
        layout.addWidget(subtitle_label)

        self._sliders: dict[str, QSlider] = {}
        self._value_labels: dict[str, QLabel] = {}
        self._touched: dict[str, bool] = {key: False for key in NASA_TLX_SUBSCALES}

        for key in NASA_TLX_SUBSCALES:
            title_vi, low_label, high_label = _NASA_TLX_METADATA[key]
            box = QGroupBox(title_vi)
            box_layout = QVBoxLayout(box)

            slider_row = QHBoxLayout()
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setSingleStep(5)
            slider.setPageStep(10)
            slider.setValue(50)

            val_label = QLabel("Chưa nhập")
            val_label.setMinimumWidth(88)
            val_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            slider.valueChanged.connect(lambda val, k=key: self._mark_touched(k, float(val)))
            slider.sliderPressed.connect(lambda k=key: self._mark_touched(k, None))

            slider_row.addWidget(QLabel(low_label))
            slider_row.addWidget(slider, stretch=1)
            slider_row.addWidget(QLabel(high_label))
            slider_row.addWidget(val_label)
            box_layout.addLayout(slider_row)
            layout.addWidget(box)

            self._sliders[key] = slider
            self._value_labels[key] = val_label

        self._summary_label = QLabel("")
        self._summary_label.setWordWrap(True)
        layout.addWidget(self._summary_label)

        self._submit_btn = QPushButton("Tiếp tục")
        self._submit_btn.setEnabled(False)
        self._submit_btn.clicked.connect(self.submit)
        layout.addWidget(self._submit_btn)
        self._refresh_summary()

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
            self._value_labels[key].setText("Chưa nhập")
        self._refresh_summary()

    def submit(self) -> bool:
        """Emit ``submitted(values)`` if all 6 subscales are complete."""
        data = self.values()
        if data is None:
            return False
        self.submitted.emit(data)
        return True

    def _mark_touched(self, key: str, explicit_value: float | None) -> None:
        val = float(self._sliders[key].value()) if explicit_value is None else explicit_value
        self._touched[key] = True
        self._value_labels[key].setText(f"{val:.0f} / 100")
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        missing_count = sum(1 for done in self._touched.values() if not done)
        if missing_count == 0:
            total = compute_nasa_tlx_total(
                {key: float(self._sliders[key].value()) for key in NASA_TLX_SUBSCALES}
            )
            self._summary_label.setText(f"Điểm tải NASA-TLX trung bình: {total:.1f} / 100")
            self._submit_btn.setEnabled(True)
        else:
            self._summary_label.setText(f"Còn {missing_count} / 6 thang đánh giá chưa chọn.")
            self._submit_btn.setEnabled(False)


class SusRankingFormWidget(QWidget):
    """Combined 10-item SUS questionnaire, strict M1/M2/M3 ranking, and comment form."""

    submitted = pyqtSignal(object, arguments=["submission"])

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        root_layout = QVBoxLayout(self)
        title_label = QLabel("Bảng hỏi SUS (10 câu) & Xếp hạng ưu tiên cơ chế")
        title_label.setWordWrap(True)
        title_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        root_layout.addWidget(title_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)

        self._sus_groups: list[QButtonGroup] = []
        self._sus_buttons: list[dict[int, QRadioButton]] = []
        for question_text in SUS_QUESTIONS_VI:
            q_box = QGroupBox(question_text)
            q_layout = QHBoxLayout(q_box)
            group = QButtonGroup(self)
            group.setExclusive(True)
            btn_map: dict[int, QRadioButton] = {}
            q_layout.addWidget(QLabel("Không đồng ý"))
            for score in range(1, 6):
                radio = QRadioButton(str(score))
                group.addButton(radio, score)
                btn_map[score] = radio
                radio.toggled.connect(lambda _checked: self._refresh_validation())
                q_layout.addWidget(radio)
            q_layout.addWidget(QLabel("Hoàn toàn đồng ý"))
            content_layout.addWidget(q_box)
            self._sus_groups.append(group)
            self._sus_buttons.append(btn_map)

        rank_box = QGroupBox("Xếp hạng cơ chế yêu thích (chọn đủ 3 hạng khác nhau)")
        rank_layout = QHBoxLayout(rank_box)
        self._rank_combos: list[QComboBox] = []
        for rank_title in ("Hạng 1 (Tốt nhất):", "Hạng 2:", "Hạng 3:"):
            col_layout = QVBoxLayout()
            col_layout.addWidget(QLabel(rank_title))
            combo = QComboBox()
            combo.addItem("-- Chọn cơ chế --", None)
            for mech_id, mech_label in _MECHANISM_OPTIONS:
                combo.addItem(mech_label, mech_id)
            combo.currentIndexChanged.connect(lambda _idx: self._refresh_validation())
            col_layout.addWidget(combo)
            rank_layout.addLayout(col_layout)
            self._rank_combos.append(combo)
        content_layout.addWidget(rank_box)

        comment_box = QGroupBox("Nhận xét thêm (không bắt buộc)")
        comment_layout = QVBoxLayout(comment_box)
        self._comment_edit = QPlainTextEdit()
        self._comment_edit.setPlaceholderText("Ghi nhận cảm nhận, góp ý về 3 cơ chế...")
        self._comment_edit.setMaximumHeight(80)
        comment_layout.addWidget(self._comment_edit)
        content_layout.addWidget(comment_box)

        scroll.setWidget(content)
        root_layout.addWidget(scroll, stretch=1)

        self._validation_label = QLabel("")
        self._validation_label.setWordWrap(True)
        root_layout.addWidget(self._validation_label)

        self._submit_btn = QPushButton("Hoàn tất bảng hỏi")
        self._submit_btn.setEnabled(False)
        self._submit_btn.clicked.connect(self.submit)
        root_layout.addWidget(self._submit_btn)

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
        """Return True when all 10 SUS items and a non-duplicate M1/M2/M3 ranking are filled."""
        return self.sus_answers() is not None and self.ranking() is not None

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
        ranks = self.ranking()
        if answers is None or ranks is None:
            return False
        payload = SusRankingSubmission(
            sus_answers=answers,
            rank_1st=ranks[0],
            rank_2nd=ranks[1],
            rank_3rd=ranks[2],
            comment=self.comment(),
        )
        self.submitted.emit(payload)
        return True

    def _refresh_validation(self) -> None:
        answers = self.sus_answers()
        unanswered = sum(1 for group in self._sus_groups if group.checkedId() < 1)
        raw_ranks = [combo.currentData() for combo in self._rank_combos]
        chosen_ranks = [item for item in raw_ranks if isinstance(item, str)]
        has_duplicates = len(chosen_ranks) != len(set(chosen_ranks))

        if has_duplicates:
            self._validation_label.setText(
                "Cảnh báo: Không được chọn trùng cơ chế ở các hạng ưu tiên!"
            )
            self._submit_btn.setEnabled(False)
            return
        if unanswered > 0:
            self._validation_label.setText(f"Còn {unanswered} / 10 câu hỏi SUS chưa chọn.")
            self._submit_btn.setEnabled(False)
            return
        if len(chosen_ranks) < 3:
            self._validation_label.setText(
                "Vui lòng chọn đủ xếp hạng ưu tiên Hạng 1, Hạng 2, Hạng 3."
            )
            self._submit_btn.setEnabled(False)
            return

        assert answers is not None
        sus_score = compute_sus_score(answers)
        self._validation_label.setText(
            f"Đã nhập đủ dữ liệu hợp lệ (SUS dự kiến: {sus_score:.1f} / 100)."
        )
        self._submit_btn.setEnabled(True)
