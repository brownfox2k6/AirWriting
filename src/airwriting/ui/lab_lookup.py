"""Lab chemical/sample catalog, alias/fuzzy lookup, incompatibility engine, Dwell & panel."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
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
_CODE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[0-9A-Z]{2,12}\Z")
_ALIAS_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[0-9A-Z]{2,20}\Z")
_REQUIRED_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {"code", "name", "category", "location", "safety_note"}
)
_OPTIONAL_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "hazard_level",
        "ppe_required",
        "quick_sop",
        "aliases",
        "formula",
        "cas_number",
        "molar_mass",
        "physical_state",
        "ghs_hazards",
        "storage",
        "incompatible_with",
        "first_aid",
        "spill_disposal",
        "reactivity_groups",
    }
)
HazardLevel = Literal["safe", "caution", "danger"]
VALID_HAZARD_LEVELS: Final[frozenset[str]] = frozenset({"safe", "caution", "danger"})
VALID_REACTIVITY_GROUPS: Final[frozenset[str]] = frozenset(
    {
        "strong_acid",
        "weak_acid",
        "strong_base",
        "oxidizer",
        "flammable_organic",
        "ammonia",
        "hypochlorite",
        "nitrile",
        "heavy_metal",
        "halogenated_solvent",
    }
)

INCOMPATIBILITY_RULES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "strong_acid",
        "strong_base",
        "Axit mạnh + Bazơ mạnh → phản ứng trung hòa tỏa nhiệt mạnh, dễ bắn hóa chất.",
    ),
    (
        "strong_acid",
        "hypochlorite",
        "Axit mạnh + Hypoclorit (Javel) → giải phóng khí Clo (Cl₂) cực độc.",
    ),
    (
        "strong_acid",
        "ammonia",
        "Axit mạnh + Amoniac → tỏa nhiệt mạnh và tạo khói kích ứng đường hô hấp.",
    ),
    (
        "strong_acid",
        "nitrile",
        "Axit mạnh + Acetonitrile → nguy cơ thủy phân sinh hơi độc HCN khi nóng.",
    ),
    (
        "oxidizer",
        "flammable_organic",
        "Chất oxy hóa mạnh + Dung môi dễ cháy → nguy cơ cháy nổ dữ dội.",
    ),
    (
        "oxidizer",
        "ammonia",
        "Chất oxy hóa mạnh + Amoniac → phản ứng tỏa nhiệt mạnh, nguy cơ nổ.",
    ),
    (
        "oxidizer",
        "weak_acid",
        "Chất oxy hóa mạnh + Axit hữu cơ → có thể bốc cháy hoặc phân hủy mạnh.",
    ),
    (
        "strong_base",
        "halogenated_solvent",
        "Kiềm mạnh + Dung môi clo hóa (CHCl₃) → tỏa nhiệt, nguy cơ sinh khí độc phosgene.",
    ),
    (
        "hypochlorite",
        "ammonia",
        "Hypoclorit (Javel) + Amoniac → tạo khí Chloramine cực độc.",
    ),
    (
        "hypochlorite",
        "flammable_organic",
        "Hypoclorit + Dung môi hữu cơ → phản ứng tỏa nhiệt, sinh sản phẩm clo hóa/cháy.",
    ),
)
_INCOMPATIBILITY_MAP: Final[dict[frozenset[str], str]] = {
    frozenset({g1, g2}): reason for g1, g2, reason in INCOMPATIBILITY_RULES
}

_CONFUSABLE_PAIRS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("0", "O"),
        ("O", "0"),
        ("1", "I"),
        ("I", "1"),
        ("1", "L"),
        ("L", "1"),
        ("5", "S"),
        ("S", "5"),
        ("2", "Z"),
        ("Z", "2"),
        ("8", "B"),
        ("B", "8"),
    }
)

LAB_DWELL_X_MIN: Final[float] = 0.86
LAB_DWELL_X_MAX: Final[float] = 0.99
LAB_DWELL_ZONE_X_MIN: Final[float] = 0.85
LAB_DWELL_LEFT_X_MIN: Final[float] = 0.01
LAB_DWELL_LEFT_X_MAX: Final[float] = 0.14
LAB_DWELL_LEFT_ZONE_X_MAX: Final[float] = 0.15
LAB_AUTOCOMPLETE_SLOTS: Final[tuple[tuple[str, float, float], ...]] = (
    ("lab_sug_0", 0.16, 0.32),
    ("lab_sug_1", 0.35, 0.51),
    ("lab_sug_2", 0.54, 0.70),
)
LAB_COPY_BUTTON_ID: Final[str] = "lab_copy"
LAB_COPY_Y_MIN: Final[float] = 0.73
LAB_COPY_Y_MAX: Final[float] = 0.84
LAB_ACTION_COPY_Y_MIN: Final[float] = 0.34
LAB_ACTION_COPY_Y_MAX: Final[float] = 0.52
LAB_NEW_LOOKUP_BUTTON_ID: Final[str] = "lab_new_lookup"
LAB_NEW_LOOKUP_Y_MIN: Final[float] = 0.58
LAB_NEW_LOOKUP_Y_MAX: Final[float] = 0.76


class LabDossierTab(StrEnum):
    """Progressive disclosure tabs inside the Kiosk Chemical Dossier Overlay."""

    OVERVIEW = "overview"
    SAFETY = "safety"
    FIRST_AID = "first_aid"


LAB_TAB_OVERVIEW_ID: Final[str] = "lab_tab_overview"
LAB_TAB_SAFETY_ID: Final[str] = "lab_tab_safety"
LAB_TAB_FIRST_AID_ID: Final[str] = "lab_tab_first_aid"
LAB_DOSSIER_TAB_SLOTS: Final[tuple[tuple[str, LabDossierTab, str, float, float], ...]] = (
    (LAB_TAB_OVERVIEW_ID, LabDossierTab.OVERVIEW, "1. Tổng quan", 0.16, 0.30),
    (LAB_TAB_SAFETY_ID, LabDossierTab.SAFETY, "2. An toàn", 0.33, 0.47),
    (LAB_TAB_FIRST_AID_ID, LabDossierTab.FIRST_AID, "3. Sơ cứu", 0.50, 0.64),
)
LAB_DOSSIER_NEW_LOOKUP_Y_MIN: Final[float] = 0.68
LAB_DOSSIER_NEW_LOOKUP_Y_MAX: Final[float] = 0.82
LAB_TAB_BY_ID: Final[dict[str, LabDossierTab]] = {
    slot_id: tab for slot_id, tab, _, _, _ in LAB_DOSSIER_TAB_SLOTS
}
MAX_SESSION_HISTORY: Final[int] = 5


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


def _optional_trimmed_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {value!r}")
    return value.strip()


def _optional_str_tuple(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple of strings, got {value!r}")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} items must be non-empty strings, got {item!r}")
        cleaned.append(item.strip())
    return tuple(cleaned)


def _damerau_levenshtein(a: str, b: str) -> int:
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, dp[i - 2][j - 2] + 1)
            dp[i][j] = best
    return dp[la][lb]


def _is_pure_confusable_match(query: str, target: str) -> bool:
    if len(query) < 4 or len(query) != len(target) or query == target:
        return False
    diffs = [(ca, cb) for ca, cb in zip(query, target, strict=True) if ca != cb]
    return 1 <= len(diffs) <= 2 and all(pair in _CONFUSABLE_PAIRS for pair in diffs)


@dataclass(frozen=True)
class LabSampleRecord:
    """Immutable metadata & SDS record for one lab/workshop catalog entry."""

    code: str
    name: str
    category: str
    location: str
    safety_note: str
    hazard_level: HazardLevel = "caution"
    ppe_required: str = ""
    quick_sop: str = ""
    aliases: tuple[str, ...] = ()
    formula: str = ""
    cas_number: str = ""
    molar_mass: str = ""
    physical_state: str = ""
    ghs_hazards: tuple[str, ...] = ()
    storage: str = ""
    incompatible_with: str = ""
    first_aid: str = ""
    spill_disposal: str = ""
    reactivity_groups: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or _CODE_PATTERN.match(self.code) is None:
            raise ValueError(
                f"Lab sample code must be 2-12 uppercase [0-9A-Z] chars, got {self.code!r}"
            )
        object.__setattr__(self, "name", _require_non_empty_str(self.name, "name"))
        object.__setattr__(self, "category", _require_non_empty_str(self.category, "category"))
        object.__setattr__(self, "location", _require_non_empty_str(self.location, "location"))
        object.__setattr__(
            self,
            "safety_note",
            _require_non_empty_str(self.safety_note, "safety_note"),
        )
        if not isinstance(self.hazard_level, str) or self.hazard_level not in VALID_HAZARD_LEVELS:
            raise ValueError(
                f"hazard_level must be one of {sorted(VALID_HAZARD_LEVELS)}, "
                f"got {self.hazard_level!r}"
            )
        object.__setattr__(
            self,
            "ppe_required",
            _optional_trimmed_str(self.ppe_required, "ppe_required"),
        )
        object.__setattr__(
            self,
            "quick_sop",
            _optional_trimmed_str(self.quick_sop, "quick_sop"),
        )

        raw_aliases = _optional_str_tuple(self.aliases, "aliases")
        seen_aliases: set[str] = set()
        normalized_aliases: list[str] = []
        for alias in raw_aliases:
            if _ALIAS_PATTERN.match(alias) is None:
                raise ValueError(f"Alias must be 2-20 uppercase [0-9A-Z] chars, got {alias!r}")
            if alias == self.code:
                raise ValueError(f"Alias {alias!r} duplicates record code {self.code!r}")
            if alias in seen_aliases:
                raise ValueError(f"Duplicate alias {alias!r} in record {self.code!r}")
            seen_aliases.add(alias)
            normalized_aliases.append(alias)
        object.__setattr__(self, "aliases", tuple(normalized_aliases))

        for field_name in (
            "formula",
            "cas_number",
            "molar_mass",
            "physical_state",
            "storage",
            "incompatible_with",
            "first_aid",
            "spill_disposal",
        ):
            object.__setattr__(
                self,
                field_name,
                _optional_trimmed_str(getattr(self, field_name), field_name),
            )

        object.__setattr__(
            self,
            "ghs_hazards",
            _optional_str_tuple(self.ghs_hazards, "ghs_hazards"),
        )

        raw_groups = _optional_str_tuple(self.reactivity_groups, "reactivity_groups")
        seen_groups: set[str] = set()
        deduped_groups: list[str] = []
        for group in raw_groups:
            if group not in VALID_REACTIVITY_GROUPS:
                raise ValueError(
                    f"reactivity_groups entry must be one of {sorted(VALID_REACTIVITY_GROUPS)}, "
                    f"got {group!r}"
                )
            if group not in seen_groups:
                seen_groups.add(group)
                deduped_groups.append(group)
        object.__setattr__(self, "reactivity_groups", tuple(deduped_groups))


@dataclass(frozen=True)
class IncompatibilityAlert:
    """Cross-chemical incompatibility detected between current lookup and session history."""

    other_code: str
    other_name: str
    reason: str


def check_incompatibility(
    target: LabSampleRecord,
    history: Sequence[LabSampleRecord],
) -> tuple[IncompatibilityAlert, ...]:
    """Return cross-chemical incompatibility alerts between ``target`` and ``history``."""
    if not target.reactivity_groups or not history:
        return ()
    alerts: list[IncompatibilityAlert] = []
    seen_codes: set[str] = set()
    for other in history:
        if other.code == target.code or other.code in seen_codes or not other.reactivity_groups:
            continue
        reasons: list[str] = []
        for g1 in target.reactivity_groups:
            for g2 in other.reactivity_groups:
                rule = _INCOMPATIBILITY_MAP.get(frozenset({g1, g2}))
                if rule is not None and rule not in reasons:
                    reasons.append(rule)
        if reasons:
            seen_codes.add(other.code)
            alerts.append(
                IncompatibilityAlert(
                    other_code=other.code,
                    other_name=other.name,
                    reason=" ".join(reasons),
                )
            )
    return tuple(alerts)


class LabCatalog:
    """Validated in-memory catalog supporting code/alias lookup, prefix autocomplete & fuzzy."""

    def __init__(self, records: Sequence[LabSampleRecord]) -> None:
        if not records:
            raise ValueError("LabCatalog requires at least one LabSampleRecord")
        seen: dict[str, LabSampleRecord] = {}
        by_alias: dict[str, LabSampleRecord] = {}
        for item in records:
            if not isinstance(item, LabSampleRecord):
                raise ValueError(f"Expected LabSampleRecord, got {item!r}")
            if item.code in seen:
                raise ValueError(f"Duplicate lab sample code: {item.code!r}")
            if item.code in by_alias:
                raise ValueError(
                    f"Code {item.code!r} collides with alias of {by_alias[item.code].code!r}"
                )
            seen[item.code] = item
            for alias in item.aliases:
                if alias in seen:
                    raise ValueError(
                        f"Alias {alias!r} of {item.code!r} collides with existing code"
                    )
                if alias in by_alias:
                    raise ValueError(
                        f"Duplicate alias {alias!r} across "
                        f"{by_alias[alias].code!r} and {item.code!r}"
                    )
                by_alias[alias] = item

        self._by_code: dict[str, LabSampleRecord] = dict(sorted(seen.items()))
        self._by_alias: dict[str, LabSampleRecord] = by_alias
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
            allowed_keys = _REQUIRED_RECORD_KEYS | _OPTIONAL_RECORD_KEYS
            if not (_REQUIRED_RECORD_KEYS <= keys <= allowed_keys):
                missing = sorted(_REQUIRED_RECORD_KEYS - keys)
                unknown = sorted(keys - allowed_keys)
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
                    hazard_level=entry.get("hazard_level", "caution"),
                    ppe_required=entry.get("ppe_required", ""),
                    quick_sop=entry.get("quick_sop", ""),
                    aliases=tuple(entry.get("aliases", ())),
                    formula=entry.get("formula", ""),
                    cas_number=entry.get("cas_number", ""),
                    molar_mass=entry.get("molar_mass", ""),
                    physical_state=entry.get("physical_state", ""),
                    ghs_hazards=tuple(entry.get("ghs_hazards", ())),
                    storage=entry.get("storage", ""),
                    incompatible_with=entry.get("incompatible_with", ""),
                    first_aid=entry.get("first_aid", ""),
                    spill_disposal=entry.get("spill_disposal", ""),
                    reactivity_groups=tuple(entry.get("reactivity_groups", ())),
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
        normalized = code.strip().upper()
        return normalized in self._by_code or normalized in self._by_alias

    def lookup_exact(self, code: str) -> LabSampleRecord | None:
        """Return matching ``LabSampleRecord`` by exact ``code`` or ``alias``, else ``None``."""
        if not isinstance(code, str):
            return None
        normalized = code.strip().upper()
        if not normalized:
            return None
        return self._by_code.get(normalized) or self._by_alias.get(normalized)

    def has_longer_prefix_match(self, query: str) -> bool:
        """Return True when ``query`` matches an entry AND another entry strictly extends it."""
        if not isinstance(query, str):
            return False
        normalized = query.strip().upper()
        if not normalized:
            return False
        exact = self.lookup_exact(normalized)
        if exact is None:
            return False
        for rec in self._records:
            if rec.code == exact.code:
                continue
            if rec.code.startswith(normalized) or any(
                alias.startswith(normalized) for alias in rec.aliases
            ):
                return True
        return False

    def suggest_by_prefix(self, prefix: str, limit: int = 3) -> list[LabSampleRecord]:
        """Return up to ``limit`` catalog records matching ``prefix`` on code (or aliases)."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"limit must be a non-negative integer, got {limit!r}")
        if not isinstance(prefix, str):
            raise ValueError(f"prefix must be a string, got {prefix!r}")
        normalized = prefix.strip().upper()
        if not normalized or limit == 0:
            return []

        code_matches = [rec for rec in self._records if rec.code.startswith(normalized)]
        matches: list[LabSampleRecord] = list(code_matches)
        seen_codes: set[str] = {rec.code for rec in code_matches}

        if len(normalized) >= 3 or not code_matches:
            for rec in self._records:
                if rec.code in seen_codes:
                    continue
                if any(alias.startswith(normalized) for alias in rec.aliases):
                    matches.append(rec)
                    seen_codes.add(rec.code)

        exact = self.lookup_exact(normalized)
        if exact is not None and self.has_longer_prefix_match(normalized):
            matches = [exact] + [rec for rec in matches if rec.code != exact.code]

        return matches[:limit]

    def suggest_fuzzy(self, query: str, limit: int = 3) -> list[LabSampleRecord]:
        """Return up to ``limit`` near-match records for recognition typos / confusable chars."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"limit must be a non-negative integer, got {limit!r}")
        if not isinstance(query, str):
            raise ValueError(f"query must be a string, got {query!r}")
        normalized = query.strip().upper()
        if len(normalized) < 3 or limit == 0:
            return []

        scored: list[tuple[tuple[int, int, int, str], LabSampleRecord]] = []
        for rec in self._records:
            best_key: tuple[int, int, int, str] | None = None
            for candidate in (rec.code, *rec.aliases):
                len_diff = abs(len(candidate) - len(normalized))
                if len_diff > 1:
                    continue
                if _is_pure_confusable_match(normalized, candidate):
                    key = (0, len_diff, len(rec.code), rec.code)
                elif _damerau_levenshtein(normalized, candidate) == 1:
                    key = (1, len_diff, len(rec.code), rec.code)
                else:
                    continue
                if best_key is None or key < best_key:
                    best_key = key
            if best_key is not None:
                scored.append((best_key, rec))

        scored.sort(key=lambda item: item[0])
        return [rec for _, rec in scored[:limit]]


@dataclass(frozen=True)
class LabLookupDwellState:
    """Immutable per-frame touchless Dwell state for outer-edge Lab Autocomplete / Dossier Tabs."""

    button_state: DwellButtonState | None
    suggestions: tuple[LabSampleRecord, ...] = ()
    has_new_lookup_button: bool = False
    has_copy_button: bool = False
    triggered_code: str | None = None
    triggered_new_lookup: bool = False
    triggered_copy: bool = False
    suppress_ink: bool = False
    active_tab: LabDossierTab | None = None
    triggered_tab: LabDossierTab | None = None
    is_dossier_mode: bool = False


class LabLookupDwellController:
    """Touchless outer-edge Dwell (~0.5s) controller for Autocomplete, Dossier Tabs & Actions."""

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
        self._exact_match_code: str | None = None
        self._has_new_lookup_button: bool = False
        self._has_copy_button: bool = False
        self._include_copy_with_suggestions: bool = False
        self._is_dossier_mode: bool = False
        self._active_tab: LabDossierTab | None = None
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

    @property
    def active_tab(self) -> LabDossierTab | None:
        return self._active_tab

    @property
    def is_dossier_mode(self) -> bool:
        return self._is_dossier_mode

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
        if self._is_dossier_mode:
            return self.set_dossier_tabs(active_tab=self._active_tab or LabDossierTab.OVERVIEW)
        if self._suggestions:
            return self.set_suggestions(
                self._suggestions,
                include_copy=self._include_copy_with_suggestions,
                exact_match_code=self._exact_match_code,
            )
        if self._has_copy_button or self._has_new_lookup_button:
            return self.set_action_buttons(
                show_copy=self._has_copy_button,
                show_new_lookup=self._has_new_lookup_button,
            )
        self._post_trigger_suppress_region = None
        return self.current_idle_state()

    @property
    def is_active(self) -> bool:
        """Return True when side-edge Autocomplete, Dossier Tabs, or Action cards are active."""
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
    def has_copy_button(self) -> bool:
        return self._has_copy_button

    @property
    def dwell_duration_s(self) -> float:
        return self._dwell_duration_s

    def set_suggestions(
        self,
        suggestions: Sequence[LabSampleRecord],
        *,
        include_copy: bool = False,
        exact_match_code: str | None = None,
    ) -> LabLookupDwellState:
        """Activate up to 3 touchless Autocomplete Dwell cards (and optional Copy) at outer edge."""
        trimmed = tuple(suggestions)[: len(LAB_AUTOCOMPLETE_SLOTS)]
        if not trimmed:
            return self.clear()

        x_min, x_max, _, _ = self._horizontal_bounds()
        regions: list[DwellButtonRegion] = []
        id_to_code: dict[str, str] = {}
        for idx, record in enumerate(trimmed):
            slot_id, y_min, y_max = LAB_AUTOCOMPLETE_SLOTS[idx]
            prefix = (
                "✓ " if exact_match_code is not None and record.code == exact_match_code else ""
            )
            regions.append(
                DwellButtonRegion(
                    button_id=slot_id,
                    label=f"{prefix}{record.code}\n{_truncate_label(record.name)}",
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                )
            )
            id_to_code[slot_id] = record.code

        if include_copy:
            regions.append(
                DwellButtonRegion(
                    button_id=LAB_COPY_BUTTON_ID,
                    label="📋 Sao chép",
                    x_min=x_min,
                    y_min=LAB_COPY_Y_MIN,
                    x_max=x_max,
                    y_max=LAB_COPY_Y_MAX,
                )
            )

        self._suggestions = trimmed
        self._exact_match_code = exact_match_code
        self._has_new_lookup_button = False
        self._has_copy_button = bool(include_copy)
        self._include_copy_with_suggestions = bool(include_copy)
        self._is_dossier_mode = False
        self._active_tab = None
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

    def set_dossier_tabs(
        self,
        active_tab: LabDossierTab = LabDossierTab.OVERVIEW,
    ) -> LabLookupDwellState:
        """Activate touchless 3-tab Progressive Disclosure + 'Tra mới' cards at outer edge."""
        if not isinstance(active_tab, LabDossierTab):
            active_tab = LabDossierTab(active_tab)

        x_min, x_max, _, _ = self._horizontal_bounds()
        regions: list[DwellButtonRegion] = []
        for slot_id, _tab, label, y_min, y_max in LAB_DOSSIER_TAB_SLOTS:
            regions.append(
                DwellButtonRegion(
                    button_id=slot_id,
                    label=label,
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                )
            )
        regions.append(
            DwellButtonRegion(
                button_id=LAB_NEW_LOOKUP_BUTTON_ID,
                label="↻ Tra mới",
                x_min=x_min,
                y_min=LAB_DOSSIER_NEW_LOOKUP_Y_MIN,
                x_max=x_max,
                y_max=LAB_DOSSIER_NEW_LOOKUP_Y_MAX,
            )
        )

        self._suggestions = ()
        self._exact_match_code = None
        self._has_copy_button = False
        self._has_new_lookup_button = True
        self._include_copy_with_suggestions = False
        self._is_dossier_mode = True
        self._active_tab = active_tab
        self._id_to_code = {}
        self._zone_y_min = max(0.0, min(r.y_min for r in regions) - 0.02)
        self._zone_y_max = min(1.0, max(r.y_max for r in regions) + 0.02)
        self._controller = DwellButtonController(
            tuple(regions),
            dwell_duration_s=self._dwell_duration_s,
            cooldown_s=self._cooldown_s,
            button_zone_y_min=self._zone_y_min,
            button_zone_y_max=self._zone_y_max,
        )
        self._post_trigger_suppress_region = self._last_trigger_region
        self._await_exit_before_arm = self._last_trigger_point is not None and any(
            region.contains(self._last_trigger_point[0], self._last_trigger_point[1])
            for region in regions
        )
        self._last_trigger_point = None
        self._last_trigger_region = None
        return self.current_idle_state()

    def set_active_tab(self, active_tab: LabDossierTab) -> LabLookupDwellState:
        """Update the highlighted active dossier tab without resetting Dwell tracking."""
        if not isinstance(active_tab, LabDossierTab):
            active_tab = LabDossierTab(active_tab)
        if not self._is_dossier_mode:
            return self.set_dossier_tabs(active_tab=active_tab)
        self._active_tab = active_tab
        return self.current_idle_state()

    def set_action_buttons(
        self,
        *,
        show_copy: bool = True,
        show_new_lookup: bool = True,
    ) -> LabLookupDwellState:
        """Activate outer-edge Copy and/or 'Tra mới' Dwell buttons."""
        if not show_copy and not show_new_lookup:
            return self.clear()
        x_min, x_max, _, _ = self._horizontal_bounds()
        regions: list[DwellButtonRegion] = []
        if show_copy:
            regions.append(
                DwellButtonRegion(
                    button_id=LAB_COPY_BUTTON_ID,
                    label="📋 Sao chép",
                    x_min=x_min,
                    y_min=LAB_ACTION_COPY_Y_MIN,
                    x_max=x_max,
                    y_max=LAB_ACTION_COPY_Y_MAX,
                )
            )
        if show_new_lookup:
            regions.append(
                DwellButtonRegion(
                    button_id=LAB_NEW_LOOKUP_BUTTON_ID,
                    label="↻ Tra mới",
                    x_min=x_min,
                    y_min=LAB_NEW_LOOKUP_Y_MIN,
                    x_max=x_max,
                    y_max=LAB_NEW_LOOKUP_Y_MAX,
                )
            )

        self._suggestions = ()
        self._exact_match_code = None
        self._has_copy_button = bool(show_copy)
        self._has_new_lookup_button = bool(show_new_lookup)
        self._include_copy_with_suggestions = False
        self._is_dossier_mode = False
        self._active_tab = None
        self._id_to_code = {}
        self._zone_y_min = max(0.0, min(r.y_min for r in regions) - 0.02)
        self._zone_y_max = min(1.0, max(r.y_max for r in regions) + 0.02)
        self._controller = DwellButtonController(
            tuple(regions),
            dwell_duration_s=self._dwell_duration_s,
            cooldown_s=self._cooldown_s,
            button_zone_y_min=self._zone_y_min,
            button_zone_y_max=self._zone_y_max,
        )
        self._post_trigger_suppress_region = self._last_trigger_region
        self._await_exit_before_arm = self._last_trigger_point is not None and any(
            region.contains(self._last_trigger_point[0], self._last_trigger_point[1])
            for region in regions
        )
        self._last_trigger_point = None
        self._last_trigger_region = None
        return self.current_idle_state()

    def set_new_lookup_only(self) -> LabLookupDwellState:
        """Activate the single touchless 'Tra mới' Dwell button after a lookup."""
        return self.set_action_buttons(show_copy=False, show_new_lookup=True)

    def clear(self, *, preserve_post_trigger_guard: bool = False) -> LabLookupDwellState:
        """Disable all Lab Lookup Dwell cards so the side edge no longer suppresses ink."""
        kept_guard = self._last_trigger_region if preserve_post_trigger_guard else None
        self._suggestions = ()
        self._exact_match_code = None
        self._has_new_lookup_button = False
        self._has_copy_button = False
        self._include_copy_with_suggestions = False
        self._is_dossier_mode = False
        self._active_tab = None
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
            has_copy_button=self._has_copy_button,
            suppress_ink=False,
            active_tab=self._active_tab,
            is_dossier_mode=self._is_dossier_mode,
        )

    def code_for_button_id(self, button_id: str) -> str | None:
        """Resolve an autocomplete Dwell region id to its sample code."""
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
        """Advance touchless outer-edge Lab Lookup Dwell state for one frame."""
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
                    has_copy_button=self._has_copy_button,
                    suppress_ink=True,
                    active_tab=self._active_tab,
                    is_dossier_mode=self._is_dossier_mode,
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
        triggered_copy = False
        triggered_tab: LabDossierTab | None = None
        if raw_state.triggered_id is not None:
            self._last_trigger_point = point
            self._last_trigger_region = next(
                (r for r in raw_state.regions if r.button_id == raw_state.triggered_id),
                None,
            )
            if raw_state.triggered_id == LAB_NEW_LOOKUP_BUTTON_ID:
                triggered_new_lookup = True
            elif raw_state.triggered_id == LAB_COPY_BUTTON_ID:
                triggered_copy = True
            elif raw_state.triggered_id in LAB_TAB_BY_ID:
                triggered_tab = LAB_TAB_BY_ID[raw_state.triggered_id]
                self._active_tab = triggered_tab
            else:
                triggered_code = self._id_to_code.get(raw_state.triggered_id)

        return LabLookupDwellState(
            button_state=scoped_button_state,
            suggestions=self._suggestions,
            has_new_lookup_button=self._has_new_lookup_button,
            has_copy_button=self._has_copy_button,
            triggered_code=triggered_code,
            triggered_new_lookup=triggered_new_lookup,
            triggered_copy=triggered_copy,
            suppress_ink=in_right_zone,
            active_tab=self._active_tab,
            triggered_tab=triggered_tab,
            is_dossier_mode=self._is_dossier_mode,
        )


class LabLookupPanel(QWidget):
    """Demo Mode panel for flexible-length lab chemical lookup, history, and safety preview."""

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
        self._should_open_dossier: bool = False
        self._is_not_found: bool = False
        self._is_fuzzy_suggestions: bool = False
        self._hovered_button_id: str | None = None
        self._dwell_progress: float = 0.0
        self._session_history: tuple[LabSampleRecord, ...] = ()
        self._incompatibility_alerts: tuple[IncompatibilityAlert, ...] = ()

        query_font = QFont()
        query_font.setPointSize(24)
        query_font.setBold(True)
        self.query_display_label = QLabel("Viết trong khung...", parent=self)
        self.query_display_label.setFont(query_font)
        self.query_display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.query_display_label.setWordWrap(True)
        self.query_display_label.setMinimumHeight(56)

        self.status_label = QLabel(
            "Đưa tay vào khung để viết",
            parent=self,
        )
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #94a3b8; font-size: 12px;")

        preview_labels: list[QLabel] = []
        preview_font = QFont()
        preview_font.setPointSize(11)
        preview_font.setBold(True)
        for _ in range(len(LAB_AUTOCOMPLETE_SLOTS)):
            lbl = QLabel("", parent=self)
            lbl.setFont(preview_font)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(
                "background-color: #1e293b; color: #e2e8f0; "
                "border: 1px solid #334155; border-radius: 6px; padding: 6px 8px;"
            )
            lbl.setVisible(False)
            preview_labels.append(lbl)
        self._suggestion_preview_labels: tuple[QLabel, QLabel, QLabel] = (
            preview_labels[0],
            preview_labels[1],
            preview_labels[2],
        )

        suggestion_buttons: list[QPushButton] = []
        sug_font = QFont()
        sug_font.setPointSize(10)
        sug_font.setBold(True)
        for idx in range(len(LAB_AUTOCOMPLETE_SLOTS)):
            btn = QPushButton("", parent=self)
            btn.setFont(sug_font)
            btn.setMinimumHeight(36)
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
            "QFrame { background-color: #064e3b; border: 2px solid #10d692; "
            "border-radius: 8px; padding: 8px; } "
            "QLabel { color: #ecfdf5; background: transparent; border: none; }"
        )
        self.result_card.setVisible(False)

        code_font = QFont()
        code_font.setPointSize(13)
        code_font.setBold(True)
        self.result_code_label = QLabel("", parent=self.result_card)
        self.result_code_label.setFont(code_font)

        self.result_hazard_badge = QLabel("", parent=self.result_card)
        self.result_hazard_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)

        name_font = QFont()
        name_font.setPointSize(13)
        name_font.setBold(True)
        self.result_name_label = QLabel("", parent=self.result_card)
        self.result_name_label.setFont(name_font)
        self.result_name_label.setWordWrap(True)

        self.result_category_label = QLabel("", parent=self.result_card)
        self.result_category_label.setWordWrap(True)
        self.result_category_label.setStyleSheet("color: #cbd5e1; font-size: 11px;")

        self.result_location_label = QLabel("", parent=self.result_card)
        self.result_location_label.setWordWrap(True)
        self.result_location_label.setStyleSheet(
            "color: #6ee7b7; font-size: 12px; font-weight: bold;"
        )

        self.result_ppe_label = QLabel("", parent=self.result_card)
        self.result_ppe_label.setWordWrap(True)
        self.result_ppe_label.setStyleSheet("color: #93c5fd; font-size: 11px; font-weight: 600;")
        self.result_ppe_label.setVisible(False)

        self.result_sop_label = QLabel("", parent=self.result_card)
        self.result_sop_label.setWordWrap(True)
        self.result_sop_label.setStyleSheet("color: #e2e8f0; font-size: 11px;")
        self.result_sop_label.setVisible(False)

        self.result_safety_label = QLabel("", parent=self.result_card)
        self.result_safety_label.setWordWrap(True)
        self.result_safety_label.setStyleSheet(
            "background-color: #451a03; color: #fde68a; border: 1px solid #f59e0b; "
            "border-radius: 6px; padding: 5px 7px; font-size: 11px;"
        )

        result_top = QHBoxLayout()
        result_top.setContentsMargins(0, 0, 0, 0)
        result_top.setSpacing(6)
        result_top.addWidget(self.result_code_label, stretch=1)
        result_top.addWidget(self.result_hazard_badge)

        result_layout = QVBoxLayout(self.result_card)
        result_layout.setContentsMargins(6, 5, 6, 5)
        result_layout.setSpacing(4)
        result_layout.addLayout(result_top)
        result_layout.addWidget(self.result_name_label)
        result_layout.addWidget(self.result_category_label)
        result_layout.addWidget(self.result_location_label)
        result_layout.addWidget(self.result_ppe_label)
        result_layout.addWidget(self.result_sop_label)
        result_layout.addWidget(self.result_safety_label)

        self.not_found_label = QLabel("", parent=self)
        self.not_found_label.setWordWrap(True)
        self.not_found_label.setStyleSheet(
            "background-color: #1e293b; color: #cbd5e1; border: 1px solid #475569; "
            "border-radius: 6px; padding: 8px; font-size: 12px;"
        )
        self.not_found_label.setVisible(False)

        self.new_lookup_button = QPushButton("↻ Tra mới", parent=self)
        self.new_lookup_button.setMinimumHeight(34)
        self.new_lookup_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_lookup_button.setVisible(False)
        self.new_lookup_button.clicked.connect(self.new_lookup_requested.emit)

        self.history_container = QFrame(parent=self)
        self.history_container.setFrameShape(QFrame.Shape.StyledPanel)
        self.history_container.setStyleSheet(
            "QFrame { background-color: #0f172a; border: 1px solid #334155; "
            "border-radius: 6px; padding: 4px; }"
        )
        self.history_container.setVisible(False)

        self.history_title_label = QLabel("Nhật ký phiên:", parent=self.history_container)
        self.history_title_label.setStyleSheet(
            "color: #94a3b8; font-size: 11px; font-weight: bold; "
            "background: transparent; border: none;"
        )
        self.history_label = QLabel("", parent=self.history_container)
        self.history_label.setWordWrap(True)
        self.history_label.setStyleSheet(
            "color: #e2e8f0; font-size: 11px; font-weight: 600; "
            "background: transparent; border: none;"
        )
        self.history_alert_label = QLabel("", parent=self.history_container)
        self.history_alert_label.setWordWrap(True)
        self.history_alert_label.setStyleSheet(
            "background-color: #450a0a; color: #fecaca; border: 1px solid #ef4444; "
            "border-radius: 4px; padding: 4px 6px; font-size: 11px; font-weight: bold;"
        )
        self.history_alert_label.setVisible(False)

        history_layout = QVBoxLayout(self.history_container)
        history_layout.setContentsMargins(6, 4, 6, 4)
        history_layout.setSpacing(3)
        history_layout.addWidget(self.history_title_label)
        history_layout.addWidget(self.history_label)
        history_layout.addWidget(self.history_alert_label)

        self._build_layout()

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        group = QGroupBox("Tra cứu hóa chất phòng Lab", parent=self)
        layout = QVBoxLayout(group)
        layout.setSpacing(8)

        layout.addWidget(self.query_display_label)
        layout.addWidget(self.status_label)
        if self._touchless_only:
            for lbl in self._suggestion_preview_labels:
                layout.addWidget(lbl)
        else:
            for btn in self._suggestion_buttons:
                layout.addWidget(btn)
        layout.addWidget(self.result_card)
        layout.addWidget(self.not_found_label)
        if not self._touchless_only:
            layout.addWidget(self.new_lookup_button)
        layout.addWidget(self.history_container)
        root.addWidget(group)
        self._refresh_query_display("")

    @property
    def suggestion_preview_labels(self) -> tuple[QLabel, QLabel, QLabel]:
        """Read-only prefix suggestion labels shown in touchless Kiosk mode."""
        return self._suggestion_preview_labels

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
    def should_open_dossier(self) -> bool:
        return self._should_open_dossier

    @property
    def is_not_found(self) -> bool:
        return self._is_not_found

    @property
    def is_fuzzy_suggestions(self) -> bool:
        return self._is_fuzzy_suggestions

    @property
    def session_history(self) -> tuple[LabSampleRecord, ...]:
        return self._session_history

    @property
    def incompatibility_alerts(self) -> tuple[IncompatibilityAlert, ...]:
        return self._incompatibility_alerts

    @property
    def suggestion_buttons(self) -> tuple[QPushButton, QPushButton, QPushButton]:
        return self._suggestion_buttons

    def set_session_history(
        self,
        records: Sequence[LabSampleRecord],
        incompatibilities: Sequence[IncompatibilityAlert] = (),
    ) -> None:
        """Update read-only recent chemical lookup history and cross-incompatibility summary."""
        trimmed = tuple(records)[:MAX_SESSION_HISTORY]
        self._session_history = trimmed
        self._incompatibility_alerts = tuple(incompatibilities)
        if not trimmed:
            self.history_label.clear()
            self.history_alert_label.clear()
            self.history_alert_label.setVisible(False)
            self.history_container.setVisible(False)
            return

        icon_map: dict[HazardLevel, str] = {
            "danger": "🔴",
            "caution": "▲",
            "safe": "●",
        }
        chips = [f"{icon_map[rec.hazard_level]} {rec.code}" for rec in trimmed]
        self.history_label.setText("  ·  ".join(chips))
        if self._incompatibility_alerts:
            codes = ", ".join(alert.other_code for alert in self._incompatibility_alerts)
            self.history_alert_label.setText(
                f"⚠ Tương kỵ với {codes}: {self._incompatibility_alerts[0].reason}"
            )
            self.history_alert_label.setVisible(True)
        else:
            self.history_alert_label.clear()
            self.history_alert_label.setVisible(False)
        self.history_container.setVisible(True)

    def _populate_result_card(self, record: LabSampleRecord) -> None:
        self._apply_hazard_style(record.hazard_level)
        formula_suffix = f" ({record.formula})" if record.formula and record.formula != "—" else ""
        self.result_code_label.setText(f"✓ {record.code}{formula_suffix}")
        self.result_name_label.setText(record.name)
        self.result_category_label.setText(record.category)
        self.result_location_label.setText(f"📍 {record.location}")
        if record.ppe_required:
            self.result_ppe_label.setText(f"🧤 PPE: {record.ppe_required}")
            self.result_ppe_label.setVisible(True)
        else:
            self.result_ppe_label.clear()
            self.result_ppe_label.setVisible(False)
        if record.quick_sop:
            self.result_sop_label.setText(f"▸ Thao tác: {record.quick_sop}")
            self.result_sop_label.setVisible(True)
        else:
            self.result_sop_label.clear()
            self.result_sop_label.setVisible(False)
        self.result_safety_label.setText(f"⚠ {record.safety_note}")

    def _refresh_query_display(
        self,
        cleaned: str,
        *,
        state: Literal["idle", "typing", "matched", "free"] = "idle",
    ) -> None:
        if not cleaned:
            self.query_display_label.setText("Viết trong khung...")
            self.query_display_label.setStyleSheet(
                "background-color: #0f172a; color: #64748b; "
                "border: 1px dashed #334155; border-radius: 8px; "
                "padding: 10px 8px; font-size: 16px; font-weight: 600;"
            )
            return

        border_map = {
            "idle": "#334155",
            "typing": "#38bdf8",
            "matched": "#10d692",
            "free": "#64748b",
        }
        fg_map = {
            "idle": "#94a3b8",
            "typing": "#f8fafc",
            "matched": "#6ee7b7",
            "free": "#f8fafc",
        }
        font_size = 24 if len(cleaned) <= 6 else (20 if len(cleaned) <= 10 else 16)
        self.query_display_label.setText(cleaned)
        self.query_display_label.setStyleSheet(
            f"background-color: #0f172a; color: {fg_map[state]}; "
            f"border: 2px solid {border_map[state]}; border-radius: 8px; "
            f"padding: 8px 10px; font-size: {font_size}px; font-weight: bold; "
            "letter-spacing: 3px;"
        )

    def set_query(
        self,
        query: str,
        *,
        force_open_code: str | None = None,
    ) -> LabSampleRecord | None:
        """Sync panel state to the current Demo Mode output text buffer (flexible length)."""
        cleaned = query.strip().upper()
        self._current_query = cleaned
        self._hovered_button_id = None
        self._dwell_progress = 0.0

        if not cleaned:
            self._suggestions = ()
            self._matched_record = None
            self._should_open_dossier = False
            self._is_not_found = False
            self._is_fuzzy_suggestions = False
            self._refresh_query_display("", state="idle")
            self.status_label.setText("Đưa tay vào khung để viết")
            self.status_label.setVisible(True)
            self.result_card.setVisible(False)
            self.not_found_label.setVisible(False)
            self.new_lookup_button.setVisible(False)
            self._refresh_buttons()
            return None

        if force_open_code is not None:
            forced = self._catalog.lookup_exact(force_open_code)
            if forced is not None:
                self._suggestions = ()
                self._matched_record = forced
                self._should_open_dossier = True
                self._is_not_found = False
                self._is_fuzzy_suggestions = False
                self._refresh_query_display(cleaned, state="matched")
                self.status_label.setVisible(False)
                self._populate_result_card(forced)
                self.result_card.setVisible(True)
                self.not_found_label.setVisible(False)
                self.new_lookup_button.setVisible(not self._touchless_only)
                self._refresh_buttons()
                return forced

        record = self._catalog.lookup_exact(cleaned)
        if record is not None:
            ambiguous = self._catalog.has_longer_prefix_match(cleaned)
            self._populate_result_card(record)
            self._matched_record = record
            self._is_not_found = False
            self._is_fuzzy_suggestions = False
            if not ambiguous:
                self._suggestions = ()
                self._should_open_dossier = True
                self._refresh_query_display(cleaned, state="matched")
                self.status_label.setVisible(False)
                self.result_card.setVisible(True)
                self.not_found_label.setVisible(False)
                self.new_lookup_button.setVisible(not self._touchless_only)
            else:
                self._suggestions = tuple(self._catalog.suggest_by_prefix(cleaned, limit=3))
                self._should_open_dossier = False
                self._refresh_query_display(cleaned, state="typing")
                self.status_label.setText("Khớp mã (chọn ô 1 để mở hồ sơ) hoặc viết tiếp:")
                self.status_label.setVisible(True)
                self.result_card.setVisible(True)
                self.not_found_label.setVisible(False)
                self.new_lookup_button.setVisible(False)
            self._refresh_buttons()
            return record

        suggestions = tuple(self._catalog.suggest_by_prefix(cleaned, limit=3))
        if suggestions:
            self._suggestions = suggestions
            self._matched_record = None
            self._should_open_dossier = False
            self._is_not_found = False
            self._is_fuzzy_suggestions = False
            self._refresh_query_display(cleaned, state="typing")
            self.status_label.setText("Gợi ý mã khớp (chọn ở vành đai bên):")
            self.status_label.setVisible(True)
            self.result_card.setVisible(False)
            self.not_found_label.setVisible(False)
            self.new_lookup_button.setVisible(False)
            self._refresh_buttons()
            return None

        # Non-matching text: check fuzzy near-matches for typos before free-form fallback
        fuzzy = tuple(self._catalog.suggest_fuzzy(cleaned, limit=3))
        self._suggestions = fuzzy
        self._matched_record = None
        self._should_open_dossier = False
        self._is_not_found = True
        self._is_fuzzy_suggestions = bool(fuzzy)
        self._refresh_query_display(cleaned, state="free")
        self.status_label.setVisible(False)
        self.result_card.setVisible(False)
        if fuzzy:
            self.not_found_label.setText(
                f"Không có trong danh mục ({len(self._catalog)} mã Lab) · "
                "Gợi ý gần giống ở vành đai bên:"
            )
        else:
            self.not_found_label.setText(
                f"Viết tự do · Không có trong danh mục ({len(self._catalog)} mã Lab)"
            )
        self.not_found_label.setVisible(True)
        self.new_lookup_button.setVisible(not self._touchless_only)
        self._refresh_buttons()
        return None

    def select_suggestion_index(self, index: int) -> LabSampleRecord | None:
        """Emit ``suggestion_selected`` for suggestion slot ``index`` (0..2)."""
        if not (0 <= index < len(self._suggestions)):
            return None
        record = self._suggestions[index]
        self.suggestion_selected.emit(record.code)
        return record

    def set_dwell_progress(self, hovered_button_id: str | None, progress: float) -> None:
        """Mirror outer-edge touchless Dwell progress onto the matching panel items."""
        clamped = min(1.0, max(0.0, progress))
        if (
            hovered_button_id == self._hovered_button_id
            and abs(clamped - self._dwell_progress) < 0.02
        ):
            return
        self._hovered_button_id = hovered_button_id
        self._dwell_progress = clamped
        self._refresh_buttons()

    def _apply_hazard_style(self, hazard_level: HazardLevel) -> None:
        style_map: dict[HazardLevel, tuple[str, str, str, str, str, str]] = {
            "danger": (
                "#2d0a12",
                "#ef4444",
                "🔴 NGUY HIỂM",
                "#991b1b",
                "#fecaca",
                "#ef4444",
            ),
            "caution": (
                "#271705",
                "#f59e0b",
                "▲ LƯU Ý",
                "#78350f",
                "#fde68a",
                "#f59e0b",
            ),
            "safe": (
                "#064e3b",
                "#10d692",
                "● AN TOÀN",
                "#065f46",
                "#a7f3d0",
                "#10d692",
            ),
        }
        card_bg, card_border, badge_text, badge_bg, badge_fg, badge_border = style_map[hazard_level]
        self.result_card.setStyleSheet(
            f"QFrame {{ background-color: {card_bg}; border: 2px solid {card_border}; "
            "border-radius: 8px; padding: 6px; } "
            "QLabel { color: #f8fafc; background: transparent; border: none; }"
        )
        self.result_hazard_badge.setText(badge_text)
        self.result_hazard_badge.setStyleSheet(
            f"background-color: {badge_bg}; color: {badge_fg}; "
            f"border: 1px solid {badge_border}; border-radius: 10px; "
            "padding: 2px 8px; font-size: 10px; font-weight: bold;"
        )

    def reset(self) -> None:
        """Clear query, suggestions, and result card back to idle state."""
        self.set_query("")

    def _suggestion_prefix_tag(self, record: LabSampleRecord) -> str:
        if self._matched_record is not None and record.code == self._matched_record.code:
            return "✓ "
        if self._is_fuzzy_suggestions:
            return "≈ "
        return ""

    def _refresh_buttons(self) -> None:
        if self._touchless_only:
            for btn in self._suggestion_buttons:
                btn.setVisible(False)
            self.new_lookup_button.setVisible(False)
            for idx, lbl in enumerate(self._suggestion_preview_labels):
                if idx < len(self._suggestions):
                    rec = self._suggestions[idx]
                    slot_id = LAB_AUTOCOMPLETE_SLOTS[idx][0]
                    is_hovered = self._hovered_button_id == slot_id
                    prefix = self._suggestion_prefix_tag(rec)
                    lbl.setText(f"{prefix}{rec.code} — {rec.name}")
                    lbl.setVisible(True)
                    if is_hovered:
                        lbl.setStyleSheet(
                            "background-color: #1e3a5f; color: #f8fafc; "
                            "border: 2px solid #f59e0b; border-radius: 6px; padding: 6px 8px;"
                        )
                    else:
                        lbl.setStyleSheet(
                            "background-color: #1e293b; color: #e2e8f0; "
                            "border: 1px solid #38bdf8; border-radius: 6px; padding: 6px 8px;"
                        )
                else:
                    lbl.setVisible(False)
                    lbl.setText("")
            return

        for lbl in self._suggestion_preview_labels:
            lbl.setVisible(False)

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
            prefix = self._suggestion_prefix_tag(rec)
            btn.setText(f"{prefix}{rec.code} — {rec.name}{suffix}")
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
            self.new_lookup_button.setText(f"↻ Tra mới{suffix}")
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
