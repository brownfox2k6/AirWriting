"""Lab sample catalog, prefix autocomplete, touchless Dwell controller, and Demo Mode panel."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from airwriting.ui.dwell_buttons import (
    DwellButtonController,
    DwellButtonRegion,
    DwellButtonState,
)

DEFAULT_LAB_CATALOG_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3] / "config" / "lab_catalog.json"
)
_CODE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[0-9A-Z]{4}\Z")
_REQUIRED_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {"code", "name", "category", "location", "safety_note"}
)

LAB_DWELL_X_MIN: Final[float] = 0.78
LAB_DWELL_X_MAX: Final[float] = 0.98
LAB_DWELL_ZONE_X_MIN: Final[float] = 0.76
LAB_DWELL_LEFT_X_MIN: Final[float] = 0.02
LAB_DWELL_LEFT_X_MAX: Final[float] = 0.22
LAB_DWELL_LEFT_ZONE_X_MAX: Final[float] = 0.24
LAB_AUTOCOMPLETE_SLOTS: Final[tuple[tuple[str, float, float], ...]] = (
    ("lab_sug_0", 0.18, 0.36),
    ("lab_sug_1", 0.40, 0.58),
    ("lab_sug_2", 0.62, 0.80),
)
LAB_NEW_LOOKUP_BUTTON_ID: Final[str] = "lab_new_lookup"
LAB_NEW_LOOKUP_Y_MIN: Final[float] = 0.62
LAB_NEW_LOOKUP_Y_MAX: Final[float] = 0.80


def _is_finite_number(value: float) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _truncate_label(text: str, max_len: int = 12) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


@dataclass(frozen=True)
class LabSampleRecord:
    """Immutable metadata record for one 4-character lab/workshop sample code."""

    code: str
    name: str
    category: str
    location: str
    safety_note: str

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or _CODE_PATTERN.match(self.code) is None:
            raise ValueError(
                f"Lab sample code must be exactly 4 uppercase [0-9A-Z] chars, got {self.code!r}"
            )
        object.__setattr__(self, "name", _require_non_empty_str(self.name, "name"))
        object.__setattr__(self, "category", _require_non_empty_str(self.category, "category"))
        object.__setattr__(self, "location", _require_non_empty_str(self.location, "location"))
        object.__setattr__(
            self,
            "safety_note",
            _require_non_empty_str(self.safety_note, "safety_note"),
        )


class LabCatalog:
    """Validated in-memory catalog supporting prefix autocomplete and exact 4-char lookup."""

    def __init__(self, records: Sequence[LabSampleRecord]) -> None:
        if not records:
            raise ValueError("LabCatalog requires at least one LabSampleRecord")
        seen: dict[str, LabSampleRecord] = {}
        for item in records:
            if not isinstance(item, LabSampleRecord):
                raise ValueError(f"Expected LabSampleRecord, got {item!r}")
            if item.code in seen:
                raise ValueError(f"Duplicate lab sample code: {item.code!r}")
            seen[item.code] = item

        self._by_code: dict[str, LabSampleRecord] = dict(sorted(seen.items()))
        self._records: tuple[LabSampleRecord, ...] = tuple(self._by_code.values())

    @classmethod
    def from_json(cls, path: Path | str | None = None) -> LabCatalog:
        """Load and validate a ``LabCatalog`` from ``config/lab_catalog.json`` (or ``path``)."""
        source = DEFAULT_LAB_CATALOG_PATH if path is None else Path(path)
        raw = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(raw, Mapping):
            if set(raw.keys()) != {"samples"}:
                raise ValueError(
                    f"Lab catalog JSON object must contain only key 'samples', got {sorted(raw)}"
                )
            entries = raw["samples"]
        elif isinstance(raw, list):
            entries = raw
        else:
            raise ValueError("Lab catalog JSON root must be a list or {'samples': [...]} object")

        if not isinstance(entries, list) or not entries:
            raise ValueError("Lab catalog 'samples' must be a non-empty list")

        records: list[LabSampleRecord] = []
        for idx, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Catalog entry #{idx} must be a JSON object")
            keys = set(entry.keys())
            if keys != _REQUIRED_RECORD_KEYS:
                missing = sorted(_REQUIRED_RECORD_KEYS - keys)
                unknown = sorted(keys - _REQUIRED_RECORD_KEYS)
                raise ValueError(
                    f"Catalog entry #{idx} schema mismatch: missing={missing}, unknown={unknown}"
                )
            records.append(
                LabSampleRecord(
                    code=entry["code"],
                    name=entry["name"],
                    category=entry["category"],
                    location=entry["location"],
                    safety_note=entry["safety_note"],
                )
            )
        return cls(records)

    @property
    def records(self) -> tuple[LabSampleRecord, ...]:
        """All validated catalog records sorted deterministically by code."""
        return self._records

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, code: object) -> bool:
        if not isinstance(code, str):
            return False
        return code.strip().upper() in self._by_code

    def suggest_by_prefix(self, prefix: str, limit: int = 3) -> list[LabSampleRecord]:
        """Return up to ``limit`` catalog records whose 4-char code starts with ``prefix``."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"limit must be a non-negative integer, got {limit!r}")
        if not isinstance(prefix, str):
            raise ValueError(f"prefix must be a string, got {prefix!r}")
        normalized = prefix.strip().upper()
        if not normalized or limit == 0:
            return []
        matches = [rec for rec in self._records if rec.code.startswith(normalized)]
        return matches[:limit]

    def lookup_exact(self, code: str) -> LabSampleRecord | None:
        """Return the matching ``LabSampleRecord`` for an exact 4-char ``code``, else ``None``."""
        if not isinstance(code, str):
            return None
        normalized = code.strip().upper()
        if len(normalized) != 4:
            return None
        return self._by_code.get(normalized)


@dataclass(frozen=True)
class LabLookupDwellState:
    """Immutable per-frame touchless Dwell state for right-edge Lab Autocomplete / New Lookup."""

    button_state: DwellButtonState | None
    suggestions: tuple[LabSampleRecord, ...] = ()
    has_new_lookup_button: bool = False
    triggered_code: str | None = None
    triggered_new_lookup: bool = False
    suppress_ink: bool = False


class LabLookupDwellController:
    """Touchless right-edge Dwell (~0.5s) controller for Lab Autocomplete & 'Tra mã mới'."""

    def __init__(
        self,
        *,
        dwell_duration_s: float = 0.5,
        cooldown_s: float = 0.25,
        dock_side: Literal["right", "left"] = "right",
    ) -> None:
        if not _is_finite_number(dwell_duration_s) or dwell_duration_s <= 0.0:
            raise ValueError(f"dwell_duration_s must be positive, got {dwell_duration_s}")
        if not _is_finite_number(cooldown_s) or cooldown_s < 0.0:
            raise ValueError(f"cooldown_s must be non-negative, got {cooldown_s}")
        if dock_side not in ("right", "left"):
            raise ValueError(f"dock_side must be 'right' or 'left', got {dock_side!r}")
        self._dwell_duration_s: float = float(dwell_duration_s)
        self._cooldown_s: float = float(cooldown_s)
        self._dock_side: Literal["right", "left"] = dock_side
        self._suggestions: tuple[LabSampleRecord, ...] = ()
        self._has_new_lookup_button: bool = False
        self._controller: DwellButtonController | None = None
        self._id_to_code: dict[str, str] = {}
        self._zone_y_min: float = 0.0
        self._zone_y_max: float = 0.0
        self._last_trigger_point: tuple[float, float] | None = None
        self._last_trigger_region: DwellButtonRegion | None = None
        self._post_trigger_suppress_region: DwellButtonRegion | None = None
        self._await_exit_before_arm: bool = False

    @property
    def dock_side(self) -> Literal["right", "left"]:
        """Active ROI dock edge (``'right'`` for right-handed, ``'left'`` for left-handed)."""
        return self._dock_side

    def _horizontal_bounds(self) -> tuple[float, float, float, float]:
        if self._dock_side == "left":
            return (
                LAB_DWELL_LEFT_X_MIN,
                LAB_DWELL_LEFT_X_MAX,
                0.0,
                LAB_DWELL_LEFT_ZONE_X_MAX,
            )
        return (LAB_DWELL_X_MIN, LAB_DWELL_X_MAX, LAB_DWELL_ZONE_X_MIN, 1.0)

    def set_dock_side(self, dock_side: Literal["right", "left"]) -> LabLookupDwellState:
        """Switch the dock edge between ``'right'`` and ``'left'``, rebuilding active cards."""
        if dock_side not in ("right", "left"):
            raise ValueError(f"dock_side must be 'right' or 'left', got {dock_side!r}")
        if dock_side == self._dock_side:
            return self.current_idle_state()
        self._dock_side = dock_side
        if self._suggestions:
            return self.set_suggestions(self._suggestions)
        if self._has_new_lookup_button:
            return self.set_new_lookup_only()
        self._post_trigger_suppress_region = None
        return self.current_idle_state()

    @property
    def is_active(self) -> bool:
        """Return True when right-edge Lab Autocomplete or 'Tra mã mới' Dwell cards are active."""
        return self._controller is not None

    @property
    def needs_update(self) -> bool:
        """Return True when cards are active or a post-trigger suppress-ink guard is pending."""
        return self._controller is not None or self._post_trigger_suppress_region is not None

    @property
    def suggestions(self) -> tuple[LabSampleRecord, ...]:
        return self._suggestions

    @property
    def has_new_lookup_button(self) -> bool:
        return self._has_new_lookup_button

    @property
    def dwell_duration_s(self) -> float:
        return self._dwell_duration_s

    def set_suggestions(self, suggestions: Sequence[LabSampleRecord]) -> LabLookupDwellState:
        """Activate up to 3 touchless Autocomplete Dwell cards along the active dock edge."""
        trimmed = tuple(suggestions)[: len(LAB_AUTOCOMPLETE_SLOTS)]
        if not trimmed:
            return self.clear()

        x_min, x_max, _, _ = self._horizontal_bounds()
        regions: list[DwellButtonRegion] = []
        id_to_code: dict[str, str] = {}
        for idx, record in enumerate(trimmed):
            slot_id, y_min, y_max = LAB_AUTOCOMPLETE_SLOTS[idx]
            regions.append(
                DwellButtonRegion(
                    button_id=slot_id,
                    label=f"{record.code}\n{_truncate_label(record.name)}",
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                )
            )
            id_to_code[slot_id] = record.code

        self._suggestions = trimmed
        self._has_new_lookup_button = False
        self._id_to_code = id_to_code
        self._zone_y_min = max(0.0, min(r.y_min for r in regions) - 0.02)
        self._zone_y_max = min(1.0, max(r.y_max for r in regions) + 0.02)
        self._controller = DwellButtonController(
            regions,
            dwell_duration_s=self._dwell_duration_s,
            cooldown_s=self._cooldown_s,
            button_zone_y_min=self._zone_y_min,
            button_zone_y_max=self._zone_y_max,
        )
        self._last_trigger_point = None
        self._last_trigger_region = None
        self._post_trigger_suppress_region = None
        self._await_exit_before_arm = False
        return self.current_idle_state()

    def set_new_lookup_only(self) -> LabLookupDwellState:
        """Activate the single touchless 'Tra mã mới' Dwell button after a 4-char lookup."""
        x_min, x_max, _, _ = self._horizontal_bounds()
        region = DwellButtonRegion(
            button_id=LAB_NEW_LOOKUP_BUTTON_ID,
            label="Tra mã mới",
            x_min=x_min,
            y_min=LAB_NEW_LOOKUP_Y_MIN,
            x_max=x_max,
            y_max=LAB_NEW_LOOKUP_Y_MAX,
        )
        self._suggestions = ()
        self._has_new_lookup_button = True
        self._id_to_code = {}
        self._zone_y_min = max(0.0, region.y_min - 0.02)
        self._zone_y_max = min(1.0, region.y_max + 0.02)
        self._controller = DwellButtonController(
            (region,),
            dwell_duration_s=self._dwell_duration_s,
            cooldown_s=self._cooldown_s,
            button_zone_y_min=self._zone_y_min,
            button_zone_y_max=self._zone_y_max,
        )
        self._post_trigger_suppress_region = self._last_trigger_region
        self._await_exit_before_arm = self._last_trigger_point is not None and region.contains(
            self._last_trigger_point[0],
            self._last_trigger_point[1],
        )
        self._last_trigger_point = None
        self._last_trigger_region = None
        return self.current_idle_state()

    def clear(self, *, preserve_post_trigger_guard: bool = False) -> LabLookupDwellState:
        """Disable all Lab Lookup Dwell cards so the right ROI edge no longer suppresses ink."""
        kept_guard = self._last_trigger_region if preserve_post_trigger_guard else None
        self._suggestions = ()
        self._has_new_lookup_button = False
        self._controller = None
        self._id_to_code = {}
        self._zone_y_min = 0.0
        self._zone_y_max = 0.0
        self._last_trigger_point = None
        self._last_trigger_region = None
        self._post_trigger_suppress_region = kept_guard
        self._await_exit_before_arm = False
        return LabLookupDwellState(button_state=None, suppress_ink=False)

    def current_idle_state(self) -> LabLookupDwellState:
        """Return a static display snapshot when no pointer frame is being processed."""
        if self._controller is None:
            return LabLookupDwellState(button_state=None, suppress_ink=False)
        return LabLookupDwellState(
            button_state=DwellButtonState(regions=self._controller.regions),
            suggestions=self._suggestions,
            has_new_lookup_button=self._has_new_lookup_button,
            suppress_ink=False,
        )

    def code_for_button_id(self, button_id: str) -> str | None:
        """Resolve an autocomplete Dwell region id to its 4-character sample code."""
        return self._id_to_code.get(button_id)

    def _point_in_post_trigger_guard(self, point: tuple[float, float] | None) -> bool:
        if self._post_trigger_suppress_region is None or point is None:
            return False
        x, y = point
        return (
            _is_finite_number(x)
            and _is_finite_number(y)
            and (self._post_trigger_suppress_region.contains(x, y))
        )

    def is_point_in_button_zone(self, point: tuple[float, float] | None) -> bool:
        """Return True iff Lab Dwell is active (or holding post-trigger guard) at ``point``."""
        if point is None:
            return False
        x, y = point
        if not (_is_finite_number(x) and _is_finite_number(y)):
            return False
        if self._point_in_post_trigger_guard(point):
            return True
        if self._controller is None:
            return False
        if self._controller.hit_test(point) is not None:
            return True
        _, _, zone_x_min, zone_x_max = self._horizontal_bounds()
        return zone_x_min <= x <= zone_x_max and self._zone_y_min <= y <= self._zone_y_max

    def update(
        self,
        point: tuple[float, float] | None,
        *,
        timestamp_s: float,
    ) -> LabLookupDwellState:
        """Advance touchless right-edge Lab Lookup Dwell state for one frame."""
        in_post_trigger_guard = self._point_in_post_trigger_guard(point)
        if self._post_trigger_suppress_region is not None and not in_post_trigger_guard:
            self._post_trigger_suppress_region = None

        if self._controller is None:
            return LabLookupDwellState(button_state=None, suppress_ink=in_post_trigger_guard)

        in_right_zone = in_post_trigger_guard or self.is_point_in_button_zone(point)
        if self._await_exit_before_arm:
            hit = self._controller.hit_test(point)
            if hit is not None:
                return LabLookupDwellState(
                    button_state=DwellButtonState(
                        regions=self._controller.regions,
                        hovered_id=hit.button_id,
                        progress=0.0,
                        suppress_ink=True,
                    ),
                    suggestions=self._suggestions,
                    has_new_lookup_button=self._has_new_lookup_button,
                    suppress_ink=True,
                )
            self._await_exit_before_arm = False

        raw_state = self._controller.update(point, timestamp_s=timestamp_s)
        scoped_button_state = DwellButtonState(
            regions=raw_state.regions,
            hovered_id=raw_state.hovered_id,
            progress=raw_state.progress,
            triggered_id=raw_state.triggered_id,
            latched_id=raw_state.latched_id,
            suppress_ink=in_right_zone,
        )

        triggered_code: str | None = None
        triggered_new_lookup = False
        if raw_state.triggered_id is not None:
            self._last_trigger_point = point
            self._last_trigger_region = next(
                (r for r in raw_state.regions if r.button_id == raw_state.triggered_id),
                None,
            )
            if raw_state.triggered_id == LAB_NEW_LOOKUP_BUTTON_ID:
                triggered_new_lookup = True
            else:
                triggered_code = self._id_to_code.get(raw_state.triggered_id)

        return LabLookupDwellState(
            button_state=scoped_button_state,
            suggestions=self._suggestions,
            has_new_lookup_button=self._has_new_lookup_button,
            triggered_code=triggered_code,
            triggered_new_lookup=triggered_new_lookup,
            suppress_ink=in_right_zone,
        )


class LabLookupPanel(QWidget):
    """Demo Mode panel for 4-char lab sample lookup, prefix Autocomplete, and result details."""

    suggestion_selected = pyqtSignal(str, arguments=["code"])
    new_lookup_requested = pyqtSignal(arguments=[])

    def __init__(
        self,
        catalog: LabCatalog | None = None,
        *,
        touchless_only: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(cast(Any, parent))
        self._catalog: LabCatalog = catalog if catalog is not None else LabCatalog.from_json()
        self._touchless_only: bool = bool(touchless_only)
        self._current_query: str = ""
        self._suggestions: tuple[LabSampleRecord, ...] = ()
        self._matched_record: LabSampleRecord | None = None
        self._is_not_found: bool = False
        self._hovered_button_id: str | None = None
        self._dwell_progress: float = 0.0

        slot_font = QFont()
        slot_font.setPointSize(16)
        slot_font.setBold(True)
        slots: list[QLabel] = []
        for _ in range(4):
            slot = QLabel("_", parent=self)
            slot.setFont(slot_font)
            slot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            slot.setMinimumSize(38, 42)
            slots.append(slot)
        self._code_slots: tuple[QLabel, QLabel, QLabel, QLabel] = (
            slots[0],
            slots[1],
            slots[2],
            slots[3],
        )

        self.status_label = QLabel(
            "Viết mã 4 ký tự (0-9, A-Z) trong khung ROI để tra cứu.",
            parent=self,
        )
        self.status_label.setWordWrap(True)

        suggestion_buttons: list[QPushButton] = []
        sug_font = QFont()
        sug_font.setPointSize(9)
        sug_font.setBold(True)
        for idx in range(len(LAB_AUTOCOMPLETE_SLOTS)):
            btn = QPushButton("", parent=self)
            btn.setFont(sug_font)
            btn.setMinimumHeight(34)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setVisible(False)
            btn.clicked.connect(lambda _checked=False, i=idx: self.select_suggestion_index(i))
            suggestion_buttons.append(btn)
        self._suggestion_buttons: tuple[QPushButton, QPushButton, QPushButton] = (
            suggestion_buttons[0],
            suggestion_buttons[1],
            suggestion_buttons[2],
        )

        self.result_card = QFrame(parent=self)
        self.result_card.setFrameShape(QFrame.Shape.StyledPanel)
        self.result_card.setStyleSheet(
            "QFrame { background-color: #064e3b; border: 2px solid #10b981; "
            "border-radius: 6px; padding: 6px; } "
            "QLabel { color: #ecfdf5; background: transparent; border: none; }"
        )
        self.result_card.setVisible(False)

        code_font = QFont()
        code_font.setPointSize(11)
        code_font.setBold(True)
        self.result_code_label = QLabel("", parent=self.result_card)
        self.result_code_label.setFont(code_font)

        name_font = QFont()
        name_font.setPointSize(10)
        name_font.setBold(True)
        self.result_name_label = QLabel("", parent=self.result_card)
        self.result_name_label.setFont(name_font)
        self.result_name_label.setWordWrap(True)

        self.result_category_label = QLabel("", parent=self.result_card)
        self.result_category_label.setWordWrap(True)

        self.result_location_label = QLabel("", parent=self.result_card)
        self.result_location_label.setWordWrap(True)
        self.result_location_label.setStyleSheet("color: #6ee7b7; font-weight: bold;")

        self.result_safety_label = QLabel("", parent=self.result_card)
        self.result_safety_label.setWordWrap(True)
        self.result_safety_label.setStyleSheet(
            "background-color: #451a03; color: #fde68a; border: 1px solid #f59e0b; "
            "border-radius: 4px; padding: 4px 6px;"
        )

        result_layout = QVBoxLayout(self.result_card)
        result_layout.setContentsMargins(6, 6, 6, 6)
        result_layout.setSpacing(4)
        result_layout.addWidget(self.result_code_label)
        result_layout.addWidget(self.result_name_label)
        result_layout.addWidget(self.result_category_label)
        result_layout.addWidget(self.result_location_label)
        result_layout.addWidget(self.result_safety_label)

        self.not_found_label = QLabel("", parent=self)
        self.not_found_label.setWordWrap(True)
        self.not_found_label.setStyleSheet(
            "background-color: #450a0a; color: #fecaca; border: 1px solid #ef4444; "
            "border-radius: 6px; padding: 6px; font-weight: bold;"
        )
        self.not_found_label.setVisible(False)

        self.new_lookup_button = QPushButton("Tra mã mới", parent=self)
        self.new_lookup_button.setMinimumHeight(34)
        self.new_lookup_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_lookup_button.setVisible(False)
        self.new_lookup_button.clicked.connect(self.new_lookup_requested.emit)

        self._build_layout()

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        group = QGroupBox("Tra cứu mã mẫu phòng Lab", parent=self)
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        slots_row = QHBoxLayout()
        slots_row.setSpacing(6)
        for slot in self._code_slots:
            slots_row.addWidget(slot)
        layout.addLayout(slots_row)

        layout.addWidget(self.status_label)
        if not self._touchless_only:
            for btn in self._suggestion_buttons:
                layout.addWidget(btn)
        layout.addWidget(self.result_card)
        layout.addWidget(self.not_found_label)
        if not self._touchless_only:
            layout.addWidget(self.new_lookup_button)
        root.addWidget(group)
        self._refresh_code_slots("")

    @property
    def code_slot_labels(self) -> tuple[QLabel, QLabel, QLabel, QLabel]:
        """Four read-only slot labels rendering the active 4-char lab sample code."""
        return self._code_slots

    @property
    def touchless_only(self) -> bool:
        return self._touchless_only

    @property
    def catalog(self) -> LabCatalog:
        return self._catalog

    @property
    def current_query(self) -> str:
        return self._current_query

    @property
    def suggestions(self) -> tuple[LabSampleRecord, ...]:
        return self._suggestions

    @property
    def matched_record(self) -> LabSampleRecord | None:
        return self._matched_record

    @property
    def is_not_found(self) -> bool:
        return self._is_not_found

    @property
    def suggestion_buttons(self) -> tuple[QPushButton, QPushButton, QPushButton]:
        return self._suggestion_buttons

    def _refresh_code_slots(self, cleaned: str) -> None:
        chars = cleaned[:4]
        for idx, slot in enumerate(self._code_slots):
            if idx < len(chars):
                slot_text, fg_color, border = chars[idx], "#38bdf8", "2px solid #38bdf8"
            elif idx == len(chars):
                slot_text, fg_color, border = "_", "#cbd5e1", "2px dashed #f59e0b"
            else:
                slot_text, fg_color, border = "_", "#64748b", "1px solid #334155"
            slot.setText(slot_text)
            slot.setStyleSheet(
                f"background-color: #0f172a; color: {fg_color}; "
                f"border: {border}; border-radius: 6px; padding: 2px;"
            )

    def set_query(self, query: str) -> LabSampleRecord | None:
        """Sync panel state to the current Demo Mode output text buffer."""
        cleaned = query.strip().upper()
        self._current_query = cleaned
        self._hovered_button_id = None
        self._dwell_progress = 0.0
        self._refresh_code_slots(cleaned)

        if not cleaned:
            self._suggestions = ()
            self._matched_record = None
            self._is_not_found = False
            self.status_label.setText("Viết mã 4 ký tự (0-9, A-Z) trong khung ROI để tra cứu.")
            self.result_card.setVisible(False)
            self.not_found_label.setVisible(False)
            self.new_lookup_button.setVisible(False)
            self._refresh_buttons()
            return None

        if len(cleaned) < 4:
            self._suggestions = tuple(self._catalog.suggest_by_prefix(cleaned, limit=3))
            self._matched_record = None
            self._is_not_found = False
            self.result_card.setVisible(False)
            self.not_found_label.setVisible(False)
            self.new_lookup_button.setVisible(False)
            if self._suggestions:
                if self._touchless_only:
                    self.status_label.setText(
                        f"Tiền tố '{cleaned}': giữ tay 0.5s vào gợi ý ở mép phải camera."
                    )
                else:
                    self.status_label.setText(
                        f"Gợi ý khớp tiền tố '{cleaned}' (Dwell 0.5s ở mép phải hoặc click):"
                    )
            else:
                self.status_label.setText(
                    f"Chưa có mã khớp '{cleaned}' — viết tiếp hoặc giữ 'Xóa ký tự'."
                )
            self._refresh_buttons()
            return None

        # Full 4+ characters: evaluate exact catalog match.
        self._suggestions = ()
        record = self._catalog.lookup_exact(cleaned)
        if record is not None:
            self._matched_record = record
            self._is_not_found = False
            self.status_label.setText(f"Đã tra cứu xong mã {record.code}:")
            self.result_code_label.setText(f"Mã mẫu: {record.code}")
            self.result_name_label.setText(f"Tên mẫu: {record.name}")
            self.result_category_label.setText(f"Phân loại: {record.category}")
            self.result_location_label.setText(f"Vị trí tủ/kệ: {record.location}")
            self.result_safety_label.setText(f"Lưu ý an toàn: {record.safety_note}")
            self.result_card.setVisible(True)
            self.not_found_label.setVisible(False)
            self.new_lookup_button.setVisible(not self._touchless_only)
        else:
            self._matched_record = None
            self._is_not_found = True
            self.status_label.setText(f"Mã đã nhập: {cleaned}")
            self.not_found_label.setText(
                f"Không tìm thấy mã trong danh mục ({cleaned}). "
                "Chọn Top-2/Top-3 ở đáy camera, 'Xóa ký tự' hoặc 'Tra mã mới'."
            )
            self.result_card.setVisible(False)
            self.not_found_label.setVisible(True)
            self.new_lookup_button.setVisible(not self._touchless_only)

        self._refresh_buttons()
        return self._matched_record

    def select_suggestion_index(self, index: int) -> LabSampleRecord | None:
        """Emit ``suggestion_selected`` for suggestion slot ``index`` (0..2)."""
        if not (0 <= index < len(self._suggestions)):
            return None
        record = self._suggestions[index]
        self.suggestion_selected.emit(record.code)
        return record

    def set_dwell_progress(self, hovered_button_id: str | None, progress: float) -> None:
        """Mirror right-edge touchless Dwell progress onto the matching panel button."""
        clamped = min(1.0, max(0.0, progress))
        if (
            hovered_button_id == self._hovered_button_id
            and abs(clamped - self._dwell_progress) < 0.02
        ):
            return
        self._hovered_button_id = hovered_button_id
        self._dwell_progress = clamped
        self._refresh_buttons()

    def reset(self) -> None:
        """Clear query, suggestions, and result card back to idle state."""
        self.set_query("")

    def _refresh_buttons(self) -> None:
        if self._touchless_only:
            for btn in self._suggestion_buttons:
                btn.setVisible(False)
            self.new_lookup_button.setVisible(False)
            return
        for idx, btn in enumerate(self._suggestion_buttons):
            if idx >= len(self._suggestions):
                btn.setVisible(False)
                btn.setText("")
                btn.setStyleSheet("")
                continue

            rec = self._suggestions[idx]
            slot_id = LAB_AUTOCOMPLETE_SLOTS[idx][0]
            is_hovered = self._hovered_button_id == slot_id
            suffix = f" · {self._dwell_progress * 100:.0f}%" if is_hovered else ""
            btn.setText(f"{rec.code} — {rec.name}{suffix}")
            btn.setVisible(True)
            if is_hovered:
                btn.setStyleSheet(
                    "background-color: #1e3a5f; color: #f8fafc; "
                    "border: 2px solid #f59e0b; border-radius: 6px; "
                    "text-align: left; padding: 4px 8px;"
                )
            else:
                btn.setStyleSheet(
                    "background-color: #1e293b; color: #e2e8f0; "
                    "border: 1px solid #38bdf8; border-radius: 6px; "
                    "text-align: left; padding: 4px 8px;"
                )

        if not self.new_lookup_button.isHidden():
            is_nl_hovered = self._hovered_button_id == LAB_NEW_LOOKUP_BUTTON_ID
            suffix = f" · {self._dwell_progress * 100:.0f}%" if is_nl_hovered else ""
            self.new_lookup_button.setText(f"Tra mã mới{suffix}")
            if is_nl_hovered:
                self.new_lookup_button.setStyleSheet(
                    "background-color: #451a03; color: #fef3c7; "
                    "border: 2px solid #f59e0b; border-radius: 6px; font-weight: bold;"
                )
            else:
                self.new_lookup_button.setStyleSheet(
                    "background-color: #0f172a; color: #e2e8f0; "
                    "border: 1px solid #94a3b8; border-radius: 6px; font-weight: bold;"
                )
