"""Unit tests for the Lab Sample Lookup catalog, prefix autocomplete, and touchless Dwell."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from airwriting.ui.lab_lookup import (
    DEFAULT_LAB_CATALOG_PATH,
    LabCatalog,
    LabSampleRecord,
)

_CODE_PATTERN = re.compile(r"^[0-9A-Z]{4}\Z")


def test_default_lab_catalog_json_contains_15_to_20_valid_unique_4_char_codes() -> None:
    """Default config/lab_catalog.json must hold 15-20 valid, diverse, unique 4-char codes."""
    assert DEFAULT_LAB_CATALOG_PATH.is_file()
    catalog = LabCatalog.from_json(DEFAULT_LAB_CATALOG_PATH)

    assert 15 <= len(catalog) <= 20
    codes = [record.code for record in catalog.records]
    assert len(set(codes)) == len(codes)

    digits_seen: set[str] = set()
    letters_seen: set[str] = set()
    for record in catalog.records:
        assert _CODE_PATTERN.match(record.code), f"Invalid lab code: {record.code!r}"
        assert record.name.strip()
        assert record.category.strip()
        assert record.location.strip()
        assert record.safety_note.strip()
        for ch in record.code:
            if ch.isdigit():
                digits_seen.add(ch)
            else:
                letters_seen.add(ch)

    # Ensure diverse coverage across digits and letters (0-9, A-Z).
    assert len(digits_seen) >= 8
    assert len(letters_seen) >= 15

    # Example codes from Issue #39 spec are present for immediate Demo Mode walkthroughs.
    for expected_code in ("A3K8", "C5T2", "0B7M", "Z4Q9", "H1P6", "L8V3", "W2N5"):
        assert catalog.lookup_exact(expected_code) is not None


def test_lab_catalog_suggest_by_prefix_and_lookup_exact_behavior() -> None:
    """suggest_by_prefix returns deterministic prefix matches; lookup_exact matches 4 chars."""
    catalog = LabCatalog.from_json()

    # Prefix 'A' returns up to 3 deterministic matches starting with 'A'.
    a_suggestions = catalog.suggest_by_prefix("A", limit=3)
    assert 1 <= len(a_suggestions) <= 3
    assert all(rec.code.startswith("A") for rec in a_suggestions)
    assert [rec.code for rec in a_suggestions] == sorted(rec.code for rec in a_suggestions)

    # Case-insensitive & whitespace-tolerant lookup.
    a3_suggestions = catalog.suggest_by_prefix(" a3 ", limit=3)
    assert a3_suggestions
    assert any(rec.code == "A3K8" for rec in a3_suggestions)
    assert all(rec.code.startswith("A3") for rec in a3_suggestions)

    # Respects custom limit and empty/unknown prefixes.
    assert len(catalog.suggest_by_prefix("A", limit=1)) == 1
    assert catalog.suggest_by_prefix("A", limit=0) == []
    assert catalog.suggest_by_prefix("") == []
    assert catalog.suggest_by_prefix("   ") == []
    assert catalog.suggest_by_prefix("QQ") == []

    # Exact lookup requires full 4-char match.
    rec = catalog.lookup_exact("a3k8")
    assert rec is not None
    assert rec.code == "A3K8"
    assert catalog.lookup_exact("A3K") is None
    assert catalog.lookup_exact("A3K89") is None
    assert catalog.lookup_exact("ZZZZ") is None


def test_lab_catalog_rejects_invalid_records_duplicates_and_bad_json(tmp_path: Path) -> None:
    """Validation rejects non-4-char codes, illegal chars, duplicates, and malformed schemas."""
    with pytest.raises(ValueError):
        LabSampleRecord(
            code="A3K",
            name="Short",
            category="Cat",
            location="Shelf 1",
            safety_note="Note",
        )
    with pytest.raises(ValueError):
        LabSampleRecord(
            code="a3k8",
            name="Lowercase",
            category="Cat",
            location="Shelf 1",
            safety_note="Note",
        )
    with pytest.raises(ValueError):
        LabSampleRecord(
            code="A3-8",
            name="Symbol",
            category="Cat",
            location="Shelf 1",
            safety_note="Note",
        )
    with pytest.raises(ValueError):
        LabSampleRecord(
            code="A3K8",
            name="   ",
            category="Cat",
            location="Shelf 1",
            safety_note="Note",
        )

    dup_record = LabSampleRecord(
        code="A3K8",
        name="Ethanol",
        category="Solvent",
        location="F1",
        safety_note="Flammable",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        LabCatalog([dup_record, dup_record])

    catalog = LabCatalog([dup_record])
    with pytest.raises(ValueError):
        catalog.suggest_by_prefix("A", limit=-1)
    with pytest.raises(ValueError):
        catalog.suggest_by_prefix("A", limit=True)

    bad_json_path = tmp_path / "bad_catalog.json"
    bad_json_path.write_text(json.dumps({"samples": [{"code": "A3K8"}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        LabCatalog.from_json(bad_json_path)

    empty_json_path = tmp_path / "empty_catalog.json"
    empty_json_path.write_text(json.dumps({"samples": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        LabCatalog.from_json(empty_json_path)


def test_lab_dwell_controller_autocomplete_trigger_latch_and_right_strip_suppress_ink() -> None:
    """Autocomplete Dwell cards trigger at ~0.5s, latch once, and only suppress right-edge ink."""
    from airwriting.ui.dwell_buttons import TOP3_DWELL_ZONE_Y_MIN, default_dwell_buttons
    from airwriting.ui.lab_lookup import (
        LAB_DWELL_ZONE_X_MIN,
        LabLookupDwellController,
    )

    catalog = LabCatalog.from_json()
    suggestions = catalog.suggest_by_prefix("A", limit=3)
    assert len(suggestions) == 3

    ctrl = LabLookupDwellController(dwell_duration_s=0.5, cooldown_s=0.25)
    assert ctrl.is_active is False
    idle = ctrl.update((0.88, 0.27), timestamp_s=0.0)
    assert idle.suppress_ink is False
    assert idle.triggered_code is None

    state0 = ctrl.set_suggestions(suggestions)
    assert ctrl.is_active is True
    assert state0.button_state is not None
    assert len(state0.button_state.regions) == 3

    # Verify zero spatial overlap with top Undo/Clear/Copy buttons and bottom Top-3 zone.
    top_max_y = max(r.y_max for r in default_dwell_buttons())
    for region in state0.button_state.regions:
        assert region.x_min >= LAB_DWELL_ZONE_X_MIN
        assert region.y_min > top_max_y + 0.02
        assert region.y_max < TOP3_DWELL_ZONE_Y_MIN - 0.02

    # Main writing canvas (x < 0.76) MUST NOT suppress ink even while cards are visible.
    writing_state = ctrl.update((0.50, 0.50), timestamp_s=0.10)
    assert writing_state.suppress_ink is False
    assert writing_state.triggered_code is None

    # Hover on suggestion #0 center for 0.25s -> progress 0.5, suppress_ink=True, no trigger yet.
    r0 = state0.button_state.regions[0]
    cx, cy = (r0.x_min + r0.x_max) / 2.0, (r0.y_min + r0.y_max) / 2.0
    s_enter = ctrl.update((cx, cy), timestamp_s=1.00)
    assert s_enter.suppress_ink is True
    assert s_enter.triggered_code is None
    assert s_enter.button_state is not None and s_enter.button_state.progress == 0.0

    s_half = ctrl.update((cx, cy), timestamp_s=1.25)
    assert s_half.suppress_ink is True
    assert s_half.triggered_code is None
    assert s_half.button_state is not None and abs(s_half.button_state.progress - 0.5) < 1e-6

    # Reach 0.50s -> triggers exact code once; holding longer stays latched without re-firing.
    s_fire = ctrl.update((cx, cy), timestamp_s=1.50)
    assert s_fire.suppress_ink is True
    assert s_fire.triggered_code == suggestions[0].code
    assert s_fire.triggered_new_lookup is False

    s_hold = ctrl.update((cx, cy), timestamp_s=2.10)
    assert s_hold.suppress_ink is True
    assert s_hold.triggered_code is None


def test_lab_dwell_controller_new_lookup_button_and_hold_through_guard() -> None:
    """New-lookup Dwell triggers at ~0.5s and guards against accidental hold-through from slot 2."""
    from airwriting.ui.lab_lookup import (
        LAB_NEW_LOOKUP_BUTTON_ID,
        LabLookupDwellController,
    )

    catalog = LabCatalog.from_json()
    suggestions = catalog.suggest_by_prefix("A", limit=3)
    ctrl = LabLookupDwellController(dwell_duration_s=0.5, cooldown_s=0.25)
    s0 = ctrl.set_suggestions(suggestions)
    assert s0.button_state is not None

    # Trigger slot 2 (bottom-most suggestion, shares y-range with 'Tra mã mới').
    r2 = s0.button_state.regions[2]
    cx, cy = (r2.x_min + r2.x_max) / 2.0, (r2.y_min + r2.y_max) / 2.0
    ctrl.update((cx, cy), timestamp_s=1.00)
    fired = ctrl.update((cx, cy), timestamp_s=1.50)
    assert fired.triggered_code == suggestions[2].code

    # Switch to 'Tra mã mới' mode immediately while finger stays at (cx, cy) -> MUST NOT misfire!
    nl_state = ctrl.set_new_lookup_only()
    assert nl_state.has_new_lookup_button is True
    assert nl_state.button_state is not None
    assert nl_state.button_state.regions[0].button_id == LAB_NEW_LOOKUP_BUTTON_ID

    held = ctrl.update((cx, cy), timestamp_s=1.60)
    assert held.suppress_ink is True
    assert held.triggered_new_lookup is False
    still_held = ctrl.update((cx, cy), timestamp_s=2.40)
    assert still_held.suppress_ink is True
    assert still_held.triggered_new_lookup is False

    # Move finger away, then re-enter and hold 0.5s -> triggers 'Tra mã mới' cleanly!
    ctrl.update((0.50, 0.50), timestamp_s=2.50)
    ctrl.update((cx, cy), timestamp_s=2.60)
    nl_fired = ctrl.update((cx, cy), timestamp_s=3.10)
    assert nl_fired.suppress_ink is True
    assert nl_fired.triggered_new_lookup is True
    assert nl_fired.triggered_code is None

    # Clearing disables controller and stops suppressing ink anywhere.
    cleared = ctrl.clear()
    assert ctrl.is_active is False
    assert cleared.suppress_ink is False
    assert ctrl.update((cx, cy), timestamp_s=3.50).suppress_ink is False


def test_experiment_package_has_no_dependency_on_lab_lookup() -> None:
    """Lab sample lookup must stay 100% isolated from the Experiment Runner package."""
    import ast

    exp_dir = Path(__file__).resolve().parents[1] / "src" / "airwriting" / "experiment"
    for py_file in sorted(exp_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        imports = [
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        ] + [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        ]
        assert not any("lab_lookup" in mod for mod in imports), f"{py_file} imports lab_lookup"


def test_lab_catalog_membership_bare_list_json_and_unknown_key_rejection(tmp_path: Path) -> None:
    """Catalog supports `in` membership, bare-list JSON roots, and rejects unknown root keys."""
    sample = {
        "code": "X1Y2",
        "name": "Test Reagent",
        "category": "Solvent",
        "location": "Cabinet A1",
        "safety_note": "Wear gloves.",
    }
    list_path = tmp_path / "list_catalog.json"
    list_path.write_text(json.dumps([sample]), encoding="utf-8")
    catalog = LabCatalog.from_json(list_path)
    assert "X1Y2" in catalog
    assert "x1y2" in catalog
    assert "ZZZZ" not in catalog
    assert 123 not in catalog

    unknown_root_path = tmp_path / "unknown_root.json"
    unknown_root_path.write_text(json.dumps({"samples": [sample], "extra": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="samples"):
        LabCatalog.from_json(unknown_root_path)


def test_lab_dwell_post_trigger_suppress_ink_and_stale_trigger_cleanup() -> None:
    """Post-trigger suppress_ink holds until exit; stale trigger points never cause lockouts."""
    from airwriting.ui.lab_lookup import LabLookupDwellController

    with pytest.raises(ValueError):
        LabLookupDwellController(dwell_duration_s=0.0)
    with pytest.raises(ValueError):
        LabLookupDwellController(dwell_duration_s=float("nan"))
    with pytest.raises(ValueError):
        LabLookupDwellController(dwell_duration_s=True)
    with pytest.raises(ValueError):
        LabLookupDwellController(cooldown_s=-0.1)

    catalog = LabCatalog.from_json()
    suggestions = catalog.suggest_by_prefix("A", limit=3)
    ctrl = LabLookupDwellController(dwell_duration_s=0.5, cooldown_s=0.25)

    # Trigger slot 0 (y: 0.18..0.36), then switch to 'Tra mã mới' (y: 0.62..0.80):
    # hovering inside slot 0 on the next frame MUST keep suppress_ink=True until finger exits.
    s0 = ctrl.set_suggestions(suggestions)
    assert s0.button_state is not None
    r0 = s0.button_state.regions[0]
    x0, y0 = (r0.x_min + r0.x_max) / 2.0, (r0.y_min + r0.y_max) / 2.0
    ctrl.update((x0, y0), timestamp_s=1.00)
    assert ctrl.update((x0, y0), timestamp_s=1.50).triggered_code == suggestions[0].code

    ctrl.set_new_lookup_only()
    post_frame = ctrl.update((x0, y0), timestamp_s=1.55)
    assert post_frame.suppress_ink is True
    assert post_frame.triggered_new_lookup is False

    # Leaving old slot 0 releases the post-trigger guard so main writing canvas stays free.
    exited = ctrl.update((0.40, 0.40), timestamp_s=1.60)
    assert exited.suppress_ink is False
    assert ctrl.update((x0, y0), timestamp_s=1.65).suppress_ink is False

    # Trigger 'Tra mã mới' and call clear(preserve_post_trigger_guard=True):
    # hovering inside vanished 'Tra mã mới' keeps suppress_ink=True until finger exits.
    nl_region = ctrl.current_idle_state().button_state
    assert nl_region is not None
    r_nl = nl_region.regions[0]
    nx, ny = (r_nl.x_min + r_nl.x_max) / 2.0, (r_nl.y_min + r_nl.y_max) / 2.0
    ctrl.update((nx, ny), timestamp_s=2.00)
    assert ctrl.update((nx, ny), timestamp_s=2.50).triggered_new_lookup is True

    ctrl.clear(preserve_post_trigger_guard=True)
    assert ctrl.is_active is False
    assert ctrl.needs_update is True
    assert ctrl.update((nx, ny), timestamp_s=2.55).suppress_ink is True
    assert ctrl.update((0.40, 0.40), timestamp_s=2.60).suppress_ink is False
    assert ctrl.needs_update is False

    # Stale trigger point after slot 2 -> backspace (set_suggestions) -> set_new_lookup_only
    # must NOT spuriously lock out direct entry into 'Tra mã mới'.
    s_again = ctrl.set_suggestions(suggestions)
    assert s_again.button_state is not None
    r2 = s_again.button_state.regions[2]
    x2, y2 = (r2.x_min + r2.x_max) / 2.0, (r2.y_min + r2.y_max) / 2.0
    ctrl.update((x2, y2), timestamp_s=3.00)
    assert ctrl.update((x2, y2), timestamp_s=3.50).triggered_code == suggestions[2].code

    ctrl.set_suggestions(suggestions[:2])
    ctrl.set_new_lookup_only()
    ctrl.update((x2, y2), timestamp_s=4.00)
    assert ctrl.update((x2, y2), timestamp_s=4.50).triggered_new_lookup is True


def test_lab_lookup_panel_touchless_only_renders_4_char_slots_and_zero_buttons(
    qt_app: object,
) -> None:
    """Touchless LabLookupPanel shows 4-char code slots and hides all QPushButtons."""
    from PyQt6.QtWidgets import QPushButton

    from airwriting.ui.lab_lookup import LabLookupPanel

    catalog = LabCatalog.from_json()
    panel = LabLookupPanel(catalog, touchless_only=True)
    panel.show()

    def visible_buttons() -> list[QPushButton]:
        return [btn for btn in panel.findChildren(QPushButton) if not btn.isHidden()]

    assert [lbl.text() for lbl in panel.code_slot_labels] == ["_", "_", "_", "_"]
    assert visible_buttons() == []

    # Prefix 'A3' populates first two slots and keeps buttons hidden (dwell lives on camera)
    panel.set_query("a3")
    assert [lbl.text() for lbl in panel.code_slot_labels] == ["A", "3", "_", "_"]
    assert len(panel.suggestions) >= 1
    assert visible_buttons() == []

    # Matched 4-char code populates all 4 slots and displays result card without buttons
    matched = panel.set_query("A3K8")
    assert matched is not None
    assert [lbl.text() for lbl in panel.code_slot_labels] == ["A", "3", "K", "8"]
    assert not panel.result_card.isHidden()
    assert visible_buttons() == []

    # Unknown 4-char code shows not-found banner cleanly with zero buttons
    assert panel.set_query("ZZZZ") is None
    assert [lbl.text() for lbl in panel.code_slot_labels] == ["Z", "Z", "Z", "Z"]
    assert not panel.not_found_label.isHidden()
    assert visible_buttons() == []

    panel.reset()
    assert [lbl.text() for lbl in panel.code_slot_labels] == ["_", "_", "_", "_"]
    assert visible_buttons() == []
    panel.close()


def test_lab_dwell_controller_mirrors_left_right_dock_side_by_handedness() -> None:
    """dock_side='left' moves cards & suppress zone to left ROI edge without blocking right ink."""
    from airwriting.ui.lab_lookup import (
        LAB_DWELL_LEFT_X_MAX,
        LAB_DWELL_LEFT_X_MIN,
        LAB_DWELL_X_MIN,
        LAB_NEW_LOOKUP_BUTTON_ID,
        LabLookupDwellController,
    )

    catalog = LabCatalog.from_json()
    suggestions = catalog.suggest_by_prefix("A", limit=3)

    ctrl = LabLookupDwellController(dwell_duration_s=0.5, dock_side="left")
    assert ctrl.dock_side == "left"
    state_left = ctrl.set_suggestions(suggestions)
    assert state_left.button_state is not None
    for region in state_left.button_state.regions:
        assert LAB_DWELL_LEFT_X_MIN <= region.x_min < region.x_max <= LAB_DWELL_LEFT_X_MAX

    # Right writing edge (x=0.88) stays ink-free when docked left; left strip suppresses ink
    assert ctrl.update((0.88, 0.30), timestamp_s=0.10).suppress_ink is False
    left_r0 = state_left.button_state.regions[0]
    lx, ly = (left_r0.x_min + left_r0.x_max) / 2.0, (left_r0.y_min + left_r0.y_max) / 2.0
    assert ctrl.update((lx, ly), timestamp_s=0.20).suppress_ink is True

    # Switching dynamically to right edge relocates active suggestion cards seamlessly
    state_right = ctrl.set_dock_side("right")
    assert ctrl.dock_side == "right"
    assert state_right.button_state is not None
    for region in state_right.button_state.regions:
        assert region.x_min >= LAB_DWELL_X_MIN

    # 'Tra mã mới' button also mirrors back to left edge when switched back to left
    ctrl.set_new_lookup_only()
    nl_left = ctrl.set_dock_side("left")
    assert nl_left.button_state is not None
    nl_region = nl_left.button_state.regions[0]
    assert nl_region.button_id == LAB_NEW_LOOKUP_BUTTON_ID
    assert LAB_DWELL_LEFT_X_MIN <= nl_region.x_min < nl_region.x_max <= LAB_DWELL_LEFT_X_MAX

    with pytest.raises(ValueError):
        LabLookupDwellController(dock_side="top")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ctrl.set_dock_side("bottom")  # type: ignore[arg-type]
