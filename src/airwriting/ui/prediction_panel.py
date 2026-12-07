"""PyQt6 Top-3 live recognition panel with low-confidence warning & quick candidate selection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont, QKeyEvent
from PyQt6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from airwriting.recognition.base import Prediction


class PredictionPanel(QWidget):
    """Displays Top-3 recognition candidates with confidence %, warning < threshold, & selection."""

    candidate_selected = pyqtSignal(str, arguments=["label"])
    candidate_rank_selected = pyqtSignal(int, arguments=["rank_index"])

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.7,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(cast(Any, parent))
        self._confidence_threshold: float = float(confidence_threshold)
        self._predictions: tuple[Prediction, ...] = ()
        self._selected_index: int | None = None
        self._is_low_confidence: bool = False
        self._can_replace: bool = False
        self._hovered_rank: int | None = None
        self._dwell_progress: float = 0.0

        self.warning_label = QLabel("", parent=self)
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet(
            "background-color: #451a03; color: #fde68a; border: 1px solid #f59e0b; "
            "border-radius: 4px; padding: 4px 6px; font-weight: bold;"
        )
        self.warning_label.setVisible(False)

        self._status_label = QLabel("Viết và Commit ký tự để xem Top-3 nhận diện.", parent=self)
        self._status_label.setWordWrap(True)

        buttons: list[QPushButton] = []
        card_font = QFont()
        card_font.setPointSize(11)
        card_font.setBold(True)
        for idx in range(3):
            btn = QPushButton(f"{idx + 1}: —", parent=self)
            btn.setFont(card_font)
            btn.setMinimumHeight(44)
            btn.setEnabled(False)
            btn.clicked.connect(lambda _checked=False, rank=idx: self.select_rank(rank))
            buttons.append(btn)
        self._candidate_buttons: tuple[QPushButton, QPushButton, QPushButton] = (
            buttons[0],
            buttons[1],
            buttons[2],
        )

        self._build_layout()

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        group = QGroupBox("Nhận diện sống Top-3 (Phím 1/2/3 hoặc Dwell 0.5s)", parent=self)
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(6)
        for btn in self._candidate_buttons:
            cards_row.addWidget(btn)

        layout.addWidget(self.warning_label)
        layout.addLayout(cards_row)
        layout.addWidget(self._status_label)
        root.addWidget(group)

    @property
    def predictions(self) -> tuple[Prediction, ...]:
        return self._predictions

    @property
    def selected_index(self) -> int | None:
        return self._selected_index

    @property
    def confidence_threshold(self) -> float:
        return self._confidence_threshold

    @property
    def is_low_confidence(self) -> bool:
        return self._is_low_confidence

    @property
    def is_warning_visible(self) -> bool:
        return not self.warning_label.isHidden()

    @property
    def can_replace(self) -> bool:
        return self._can_replace

    @property
    def candidate_buttons(self) -> tuple[QPushButton, QPushButton, QPushButton]:
        return self._candidate_buttons

    def set_confidence_threshold(self, threshold: float) -> None:
        """Update the `[0.0, 1.0]` low-confidence warning threshold and refresh card styling."""
        self._confidence_threshold = float(threshold)
        self._recompute_warning()
        self._refresh_cards()

    def set_predictions(
        self,
        predictions: Sequence[Prediction],
        *,
        selected_index: int = 0,
        can_replace: bool = True,
    ) -> None:
        """Display up to 3 ranked predictions and highlight low-confidence alternatives."""
        self._predictions = tuple(predictions)[:3]
        self._hovered_rank = None
        self._dwell_progress = 0.0
        if not self._predictions:
            self._selected_index = None
            self._can_replace = False
            self._is_low_confidence = False
            self.warning_label.setVisible(False)
            self._status_label.setText("Viết và Commit ký tự để xem Top-3 nhận diện.")
            self._refresh_cards()
            return

        self._selected_index = selected_index if 0 <= selected_index < len(self._predictions) else 0
        self._can_replace = can_replace
        self._recompute_warning()
        top1 = self._predictions[0]
        self._status_label.setText(
            f"Top-1: {top1.label} ({top1.confidence:.0f}%) — "
            "Chọn Top-2/Top-3 để thay thế ký tự vừa chèn."
        )
        self._refresh_cards()

    def set_selected_rank(self, rank_index: int) -> None:
        """Highlight ``rank_index`` without emitting selection signals."""
        if 0 <= rank_index < len(self._predictions):
            self._selected_index = rank_index
            self._refresh_cards()

    def set_can_replace(self, enabled: bool) -> None:
        """Enable or disable replacement interactions for the currently displayed Top-3."""
        self._can_replace = enabled and bool(self._predictions)
        if not self._can_replace:
            self._hovered_rank = None
            self._dwell_progress = 0.0
        self._refresh_cards()

    def set_dwell_progress(self, hovered_rank: int | None, progress: float) -> None:
        """Mirror touchless Dwell charging progress onto the matching candidate card."""
        if hovered_rank == self._hovered_rank and abs(progress - self._dwell_progress) < 0.02:
            return
        self._hovered_rank = hovered_rank
        self._dwell_progress = min(1.0, max(0.0, progress))
        self._refresh_cards()

    def select_rank(self, rank_index: int) -> Prediction | None:
        """Select candidate at ``rank_index`` and emit selection signals when replacement active."""
        if not self._can_replace or not (0 <= rank_index < len(self._predictions)):
            return None
        chosen = self._predictions[rank_index]
        self._selected_index = rank_index
        self._status_label.setText(
            f"Đã chọn Top-{rank_index + 1}: {chosen.label} ({chosen.confidence:.0f}%)"
        )
        self._refresh_cards()
        self.candidate_rank_selected.emit(rank_index)
        self.candidate_selected.emit(chosen.label)
        return chosen

    def handle_shortcut_key(self, key: int) -> bool:
        """Handle keys ``1``, ``2``, ``3`` to pick Top-1..Top-3 candidates."""
        mapping: dict[int, int] = {
            int(Qt.Key.Key_1): 0,
            int(Qt.Key.Key_2): 1,
            int(Qt.Key.Key_3): 2,
        }
        rank = mapping.get(key)
        if rank is None:
            return False
        return self.select_rank(rank) is not None

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is not None and not event.isAutoRepeat() and self.handle_shortcut_key(event.key()):
            event.accept()
            return
        super().keyPressEvent(event)

    def clear(self) -> None:
        """Clear displayed predictions and hide warning state."""
        self.set_predictions((), can_replace=False)

    def _recompute_warning(self) -> None:
        threshold_pct = self._confidence_threshold * 100.0
        self._is_low_confidence = (
            bool(self._predictions) and self._predictions[0].confidence < threshold_pct
        )
        if self._is_low_confidence:
            self.warning_label.setText(
                f"Độ tin cậy thấp (< {threshold_pct:.0f}%) — Chọn nhanh Top-2 / Top-3!"
            )
            self.warning_label.setVisible(True)
        else:
            self.warning_label.setVisible(False)

    def _refresh_cards(self) -> None:
        for idx, btn in enumerate(self._candidate_buttons):
            if idx >= len(self._predictions):
                btn.setText(f"{idx + 1}: —")
                btn.setEnabled(False)
                btn.setStyleSheet("")
                continue

            pred = self._predictions[idx]
            dwell_suffix = ""
            if self._hovered_rank == idx and self._dwell_progress > 0.0:
                dwell_suffix = f" · {self._dwell_progress * 100:.0f}%"
            btn.setText(f"{idx + 1}: {pred.label}\n{pred.confidence:.0f}%{dwell_suffix}")
            btn.setEnabled(self._can_replace)

            if self._selected_index == idx:
                btn.setStyleSheet(
                    "background-color: #064e3b; color: #ecfdf5; "
                    "border: 2px solid #10d692; border-radius: 6px;"
                )
            elif self._is_low_confidence and idx > 0 and self._can_replace:
                btn.setStyleSheet(
                    "background-color: #451a03; color: #fef3c7; "
                    "border: 2px solid #f59e0b; border-radius: 6px;"
                )
            else:
                btn.setStyleSheet(
                    "background-color: #1e293b; color: #e2e8f0; "
                    "border: 1px solid #475569; border-radius: 6px;"
                )
