"""Mechanism selector identifiers, quick-start guides, and live ThresholdPanel widget."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, cast

from PyQt6.QtCore import QSignalBlocker, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from airwriting.config import AppConfig, validate_config


class DemoMechanismId(StrEnum):
    """Supported interaction mechanisms hot-swappable in Demo Mode."""

    M1 = "M1"
    M2 = "M2"
    M3 = "M3"

    @property
    def label(self) -> str:
        labels = {
            DemoMechanismId.M1: "M1 — Dwell-Velocity",
            DemoMechanismId.M2: "M2 — Chụm ngón (Pinch-to-Ink)",
            DemoMechanismId.M3: "M3 — Phím Space",
        }
        return labels[self]

    @property
    def short_label(self) -> str:
        labels = {
            DemoMechanismId.M1: "M1 Giữ",
            DemoMechanismId.M2: "M2 Chụm ngón",
            DemoMechanismId.M3: "M3 Space",
        }
        return labels[self]


@dataclass(frozen=True)
class MechanismGuide:
    """Concise action legend shown dynamically for the active mechanism."""

    mechanism_id: DemoMechanismId
    title: str
    pen_down: str
    pen_up: str
    commit: str
    single_line_hint: str = ""

    def formatted_summary(self) -> str:
        """Render a readable multi-line instruction card in Vietnamese."""
        return (
            f"{self.mechanism_id.label}\n"
            f"• Hạ bút: {self.pen_down}\n"
            f"• Nhấc bút: {self.pen_up}\n"
            f"• Chốt ký tự: {self.commit}"
        )

    def compact_hint(self) -> str:
        """Render a 1-line compact gesture hint suitable for the minimal Demo header."""
        if self.single_line_hint:
            return self.single_line_hint
        return f"{self.pen_down} • {self.pen_up} • {self.commit}"


_MECHANISM_GUIDES: dict[DemoMechanismId, MechanismGuide] = {
    DemoMechanismId.M1: MechanismGuide(
        mechanism_id=DemoMechanismId.M1,
        title="M1 — Dwell-Velocity (1 ngón không chạm)",
        pen_down="Giữ đầu ngón trỏ ổn định ~0.45s trong vòng nạp.",
        pen_up="Dừng đầu ngón ~0.45s ở cuối nét để nhấc bút.",
        commit="Chờ hết timeout (~1.1s) hoặc hạ tay ra ngoài Active ROI.",
        single_line_hint="Giữ yên ~0.45s viết/nhấc bút • Chờ ~1.10s hoặc rời ROI để chốt",
    ),
    DemoMechanismId.M2: MechanismGuide(
        mechanism_id=DemoMechanismId.M2,
        title="Chụm ngón không chạm (Pinch-to-Ink)",
        pen_down="Chụm đầu ngón cái và ngón trỏ để hạ bút viết.",
        pen_up="Mở nhẹ ngón cái và ngón trỏ để nhấc bút, di chuyển an toàn.",
        commit=(
            "Ngưng ~0.30s sau khi nhấc bút, hạ tay khỏi khung ROI "
            "(hoặc xòe 5 ngón ~0.45s để chốt nhanh)."
        ),
        single_line_hint="Chụm viết • Mở nhấc bút • Ngưng ~0.30s hoặc hạ tay để chốt",
    ),
    DemoMechanismId.M3: MechanismGuide(
        mechanism_id=DemoMechanismId.M3,
        title="M3 — Phím Space đối chứng vật lý",
        pen_down="Nhấn và giữ phím Space khi đầu ngón trỏ nằm trong ROI.",
        pen_up="Nhả phím Space để nhấc bút và chuyển sang nét tiếp theo.",
        commit="Nhấn phím Enter (hoặc chờ timeout nếu đã bật).",
        single_line_hint="Giữ Space viết • Nhả phím nhấc bút • Enter chốt chữ",
    ),
}


def get_mechanism_guide(
    mechanism_id: DemoMechanismId,
    config: AppConfig | None = None,
) -> MechanismGuide:
    """Return the quick-start instruction guide for ``mechanism_id`` matching ``config``."""
    if config is None:
        return _MECHANISM_GUIDES[mechanism_id]
    if mechanism_id is DemoMechanismId.M1:
        m1 = config.m1_dwell
        return MechanismGuide(
            mechanism_id=DemoMechanismId.M1,
            title="M1 — Dwell-Velocity (1 ngón không chạm)",
            pen_down=f"Giữ đầu ngón trỏ ổn định ~{m1.dwell_start_s:.2f}s trong vòng nạp.",
            pen_up=f"Dừng đầu ngón ~{m1.dwell_end_s:.2f}s ở cuối nét để nhấc bút.",
            commit=(
                f"Chờ hết timeout (~{m1.commit_timeout_s:.2f}s) hoặc hạ tay ra ngoài Active ROI."
            ),
            single_line_hint=(
                f"Giữ yên ~{m1.dwell_start_s:.2f}s viết/nhấc bút • "
                f"Chờ ~{m1.commit_timeout_s:.2f}s hoặc rời ROI để chốt"
            ),
        )
    if mechanism_id is DemoMechanismId.M2:
        m2 = config.m2_gesture
        return MechanismGuide(
            mechanism_id=DemoMechanismId.M2,
            title="Chụm ngón không chạm (Pinch-to-Ink)",
            pen_down="Chụm đầu ngón cái và ngón trỏ để hạ bút viết.",
            pen_up="Mở nhẹ ngón cái và ngón trỏ để nhấc bút, di chuyển an toàn.",
            commit=(
                f"Ngưng ~{m2.commit_timeout_s:.2f}s sau khi nhấc bút, hạ tay khỏi khung ROI "
                f"(hoặc xòe 5 ngón ~{m2.commit_hold_s:.2f}s)."
            ),
            single_line_hint=(
                f"Chụm viết • Mở nhấc bút • Ngưng ~{m2.commit_timeout_s:.2f}s hoặc hạ tay để chốt"
            ),
        )
    return _MECHANISM_GUIDES[DemoMechanismId.M3]


def build_tuned_config(
    base: AppConfig,
    *,
    dwell_start_s: float | None = None,
    dwell_end_s: float | None = None,
    dwell_radius: float | None = None,
    m1_commit_timeout_s: float | None = None,
    m2_debounce_s: float | None = None,
    m2_commit_hold_s: float | None = None,
    m2_commit_timeout_s: float | None = None,
    one_euro_enabled: bool | None = None,
    one_euro_min_cutoff: float | None = None,
    one_euro_beta: float | None = None,
) -> AppConfig:
    """Return a validated copy of ``base`` with updated M1/M2/One-Euro thresholds."""
    m1 = replace(
        base.m1_dwell,
        dwell_start_s=base.m1_dwell.dwell_start_s if dwell_start_s is None else dwell_start_s,
        dwell_end_s=base.m1_dwell.dwell_end_s if dwell_end_s is None else dwell_end_s,
        dwell_radius=base.m1_dwell.dwell_radius if dwell_radius is None else dwell_radius,
        commit_timeout_s=(
            base.m1_dwell.commit_timeout_s if m1_commit_timeout_s is None else m1_commit_timeout_s
        ),
    )
    m2 = replace(
        base.m2_gesture,
        debounce_s=base.m2_gesture.debounce_s if m2_debounce_s is None else m2_debounce_s,
        commit_hold_s=(
            base.m2_gesture.commit_hold_s if m2_commit_hold_s is None else m2_commit_hold_s
        ),
        commit_timeout_s=(
            base.m2_gesture.commit_timeout_s if m2_commit_timeout_s is None else m2_commit_timeout_s
        ),
    )
    oe = replace(
        base.one_euro,
        enabled=base.one_euro.enabled if one_euro_enabled is None else one_euro_enabled,
        min_cutoff=(
            base.one_euro.min_cutoff if one_euro_min_cutoff is None else one_euro_min_cutoff
        ),
        beta=base.one_euro.beta if one_euro_beta is None else one_euro_beta,
    )
    tuned = replace(base, m1_dwell=m1, m2_gesture=m2, one_euro=oe)
    validate_config(tuned)
    return tuned


class ThresholdPanel(QWidget):
    """Collapsible live threshold tuning panel for M1, M2, and One Euro Filter."""

    config_changed = pyqtSignal(object, arguments=["config"])
    save_requested = pyqtSignal(arguments=[])
    reset_requested = pyqtSignal(arguments=[])

    def __init__(self, config: AppConfig, *, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        self._base_config = config

        self.dwell_start_spin = self._make_spin(0.05, 5.00, 0.05, decimals=2, suffix=" s")
        self.dwell_end_spin = self._make_spin(0.05, 5.00, 0.05, decimals=2, suffix=" s")
        self.dwell_radius_spin = self._make_spin(0.005, 0.25, 0.005, decimals=3)
        self.m1_timeout_spin = self._make_spin(0.10, 10.00, 0.05, decimals=2, suffix=" s")

        self.m2_debounce_spin = self._make_spin(0.00, 0.50, 0.01, decimals=2, suffix=" s")
        self.m2_commit_hold_spin = self._make_spin(0.05, 1.00, 0.05, decimals=2, suffix=" s")
        self.m2_commit_timeout_spin = self._make_spin(0.30, 3.00, 0.05, decimals=2, suffix=" s")

        self.one_euro_enabled_check = QCheckBox("Bật lọc mượt One Euro", parent=self)
        self.one_euro_min_cutoff_spin = self._make_spin(0.05, 10.00, 0.05, decimals=2)
        self.one_euro_beta_spin = self._make_spin(0.00, 5.00, 0.01, decimals=2)

        self.save_button = QPushButton("Lưu cấu hình", parent=self)
        self.reset_button = QPushButton("Khôi phục mặc định", parent=self)

        self._build_layout()
        self.set_config(config)
        self._connect_signals()

    @staticmethod
    def _make_spin(
        minimum: float,
        maximum: float,
        step: float,
        *,
        decimals: int = 2,
        suffix: str = "",
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        if suffix:
            spin.setSuffix(suffix)
        return spin

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        m1_group = QGroupBox("Ngưỡng M1 (Dwell-Velocity)", parent=self)
        m1_form = QFormLayout(m1_group)
        m1_form.addRow("Hạ bút (dwell_start):", self.dwell_start_spin)
        m1_form.addRow("Nhấc bút (dwell_end):", self.dwell_end_spin)
        m1_form.addRow("Bán kính (dwell_radius):", self.dwell_radius_spin)
        m1_form.addRow("Chờ chốt (commit_timeout):", self.m1_timeout_spin)

        m2_group = QGroupBox("Ngưỡng M2 (Chụm ngón / Tự chốt)", parent=self)
        m2_form = QFormLayout(m2_group)
        m2_form.addRow("Chống rung (debounce):", self.m2_debounce_spin)
        m2_form.addRow("Tự chốt sau nghỉ (commit_timeout):", self.m2_commit_timeout_spin)
        m2_form.addRow("Giữ xòe chốt (commit_hold):", self.m2_commit_hold_spin)

        oe_group = QGroupBox("Bộ lọc mượt One Euro", parent=self)
        oe_form = QFormLayout(oe_group)
        oe_form.addRow(self.one_euro_enabled_check)
        oe_form.addRow("Cắt tần số (min_cutoff):", self.one_euro_min_cutoff_spin)
        oe_form.addRow("Đáp ứng tốc độ (beta):", self.one_euro_beta_spin)

        actions = QHBoxLayout()
        actions.setSpacing(6)
        actions.addWidget(self.save_button)
        actions.addWidget(self.reset_button)

        root.addWidget(m1_group)
        root.addWidget(m2_group)
        root.addWidget(oe_group)
        root.addLayout(actions)

    def _connect_signals(self) -> None:
        for spin in (
            self.dwell_start_spin,
            self.dwell_end_spin,
            self.dwell_radius_spin,
            self.m1_timeout_spin,
            self.m2_debounce_spin,
            self.m2_commit_timeout_spin,
            self.m2_commit_hold_spin,
            self.one_euro_min_cutoff_spin,
            self.one_euro_beta_spin,
        ):
            spin.valueChanged.connect(self._on_control_changed)
        self.one_euro_enabled_check.toggled.connect(self._on_control_changed)
        self.save_button.clicked.connect(self.save_requested.emit)
        self.reset_button.clicked.connect(self.reset_requested.emit)

    def current_config(self) -> AppConfig:
        """Build a validated ``AppConfig`` from the current widget values."""
        return build_tuned_config(
            self._base_config,
            dwell_start_s=self.dwell_start_spin.value(),
            dwell_end_s=self.dwell_end_spin.value(),
            dwell_radius=self.dwell_radius_spin.value(),
            m1_commit_timeout_s=self.m1_timeout_spin.value(),
            m2_debounce_s=self.m2_debounce_spin.value(),
            m2_commit_hold_s=self.m2_commit_hold_spin.value(),
            m2_commit_timeout_s=self.m2_commit_timeout_spin.value(),
            one_euro_enabled=self.one_euro_enabled_check.isChecked(),
            one_euro_min_cutoff=self.one_euro_min_cutoff_spin.value(),
            one_euro_beta=self.one_euro_beta_spin.value(),
        )

    def set_config(self, config: AppConfig) -> None:
        """Populate panel controls from ``config`` without emitting ``config_changed``."""
        self._base_config = config
        blockers = [
            QSignalBlocker(widget)
            for widget in (
                self.dwell_start_spin,
                self.dwell_end_spin,
                self.dwell_radius_spin,
                self.m1_timeout_spin,
                self.m2_debounce_spin,
                self.m2_commit_timeout_spin,
                self.m2_commit_hold_spin,
                self.one_euro_enabled_check,
                self.one_euro_min_cutoff_spin,
                self.one_euro_beta_spin,
            )
        ]
        try:
            self.dwell_start_spin.setValue(config.m1_dwell.dwell_start_s)
            self.dwell_end_spin.setValue(config.m1_dwell.dwell_end_s)
            self.dwell_radius_spin.setValue(config.m1_dwell.dwell_radius)
            self.m1_timeout_spin.setValue(config.m1_dwell.commit_timeout_s)
            self.m2_debounce_spin.setValue(config.m2_gesture.debounce_s)
            self.m2_commit_timeout_spin.setValue(config.m2_gesture.commit_timeout_s)
            self.m2_commit_hold_spin.setValue(config.m2_gesture.commit_hold_s)
            self.one_euro_enabled_check.setChecked(config.one_euro.enabled)
            self.one_euro_min_cutoff_spin.setValue(config.one_euro.min_cutoff)
            self.one_euro_beta_spin.setValue(config.one_euro.beta)
        finally:
            del blockers

    def _on_control_changed(self) -> None:
        tuned = self.current_config()
        self._base_config = tuned
        self.config_changed.emit(tuned)
