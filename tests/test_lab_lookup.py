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

_CODE_PATTERN = re.compile(r"^[0-9A-Z]{2,12}\Z")


def test_default_lab_catalog_json_contains_realistic_variable_length_codes() -> None:
    """Default config/lab_catalog.json must hold 40-55 valid, diverse, SDS-rich entries."""
    assert DEFAULT_LAB_CATALOG_PATH.is_file()
    catalog = LabCatalog.from_json(DEFAULT_LAB_CATALOG_PATH)

    assert 40 <= len(catalog) <= 55
    codes = [record.code for record in catalog.records]
    assert len(set(codes)) == len(codes)

    lengths = {len(code) for code in codes}
    assert min(lengths) <= 3
    assert max(lengths) >= 7
    assert len(lengths) >= 4

    digits_seen: set[str] = set()
    letters_seen: set[str] = set()
    for record in catalog.records:
        assert _CODE_PATTERN.match(record.code), f"Invalid lab code: {record.code!r}"
        assert record.name.strip()
        assert record.category.strip()
        assert record.location.strip()
        assert record.safety_note.strip()
        assert record.hazard_level in ("safe", "caution", "danger")
        assert record.ppe_required.strip()
        assert record.quick_sop.strip()
        assert record.aliases
        assert record.formula.strip()
        assert record.physical_state.strip()
        assert record.storage.strip()
        assert record.incompatible_with.strip()
        assert record.first_aid.strip()
        assert record.spill_disposal.strip()
        for ch in record.code:
            if ch.isdigit():
                digits_seen.add(ch)
            else:
                letters_seen.add(ch)

    assert len(digits_seen) >= 8
    assert len(letters_seen) >= 15

    # Realistic chemical, buffer, equipment, and batch sample codes are immediately searchable.
    for expected_code in (
        "ACE99",
        "ACN99",
        "ETH96",
        "PH7",
        "H2O2",
        "H2SO4",
        "NACLO",
        "MEOH",
        "EQBAL01",
        "SMP2026A",
    ):
        assert catalog.lookup_exact(expected_code) is not None


def test_lab_catalog_suggest_by_prefix_and_lookup_exact_behavior() -> None:
    """suggest_by_prefix returns deterministic prefix matches; lookup_exact matches any length."""
    catalog = LabCatalog.from_json()

    # Prefix 'A' returns up to 3 deterministic matches starting with 'A'.
    a_suggestions = catalog.suggest_by_prefix("A", limit=3)
    assert [rec.code for rec in a_suggestions] == ["ACE99", "ACN99", "AGNO3"]

    # Case-insensitive & whitespace-tolerant lookup.
    ac_suggestions = catalog.suggest_by_prefix(" ac ", limit=3)
    assert [rec.code for rec in ac_suggestions] == ["ACE99", "ACN99"]

    # Respects custom limit and empty/unknown prefixes.
    assert len(catalog.suggest_by_prefix("A", limit=1)) == 1
    assert catalog.suggest_by_prefix("A", limit=0) == []
    assert catalog.suggest_by_prefix("") == []
    assert catalog.suggest_by_prefix("   ") == []
    assert catalog.suggest_by_prefix("QQ") == []

    # Exact lookup supports 3-char, 5-char, and 8-char codes alike.
    assert catalog.lookup_exact("ph7") is not None
    rec = catalog.lookup_exact("eth96")
    assert rec is not None
    assert rec.code == "ETH96"
    assert catalog.lookup_exact("SMP2026A") is not None
    assert catalog.lookup_exact("ETH") is None
    assert catalog.lookup_exact("ETH96X") is None
    assert catalog.lookup_exact("ZZZZ") is None


def test_lab_catalog_rejects_invalid_records_duplicates_and_bad_json(tmp_path: Path) -> None:
    """Validation rejects <2 or >12 char codes, illegal chars, duplicates, and bad JSON."""
    with pytest.raises(ValueError):
        LabSampleRecord(
            code="A",
            name="Too Short",
            category="Cat",
            location="Shelf 1",
            safety_note="Note",
        )
    with pytest.raises(ValueError):
        LabSampleRecord(
            code="ABCDEFGHIJKLM",
            name="Too Long",
            category="Cat",
            location="Shelf 1",
            safety_note="Note",
        )
    with pytest.raises(ValueError):
        LabSampleRecord(
            code="eth96",
            name="Lowercase",
            category="Cat",
            location="Shelf 1",
            safety_note="Note",
        )
    with pytest.raises(ValueError):
        LabSampleRecord(
            code="ETH-96",
            name="Symbol",
            category="Cat",
            location="Shelf 1",
            safety_note="Note",
        )
    with pytest.raises(ValueError):
        LabSampleRecord(
            code="ETH96",
            name="Bad Hazard",
            category="Cat",
            location="Shelf 1",
            safety_note="Note",
            hazard_level="extreme",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        LabSampleRecord(
            code="ETH96",
            name="   ",
            category="Cat",
            location="Shelf 1",
            safety_note="Note",
        )

    dup_record = LabSampleRecord(
        code="ETH96",
        name="Ethanol",
        category="Solvent",
        location="F1",
        safety_note="Flammable",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        LabCatalog([dup_record, dup_record])

    catalog = LabCatalog([dup_record])
    with pytest.raises(ValueError):
        catalog.suggest_by_prefix("E", limit=-1)
    with pytest.raises(ValueError):
        catalog.suggest_by_prefix("E", limit=True)

    bad_json_path = tmp_path / "bad_catalog.json"
    bad_json_path.write_text(json.dumps({"samples": [{"code": "ETH96"}]}), encoding="utf-8")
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


def test_lab_lookup_panel_touchless_only_renders_flexible_query_and_zero_buttons(
    qt_app: object,
) -> None:
    """Touchless LabLookupPanel shows flexible-length query & hides all QPushButtons."""
    from PyQt6.QtWidgets import QPushButton

    from airwriting.ui.lab_lookup import LabLookupPanel

    catalog = LabCatalog.from_json()
    panel = LabLookupPanel(catalog, touchless_only=True)
    panel.show()

    def visible_buttons() -> list[QPushButton]:
        return [btn for btn in panel.findChildren(QPushButton) if not btn.isHidden()]

    assert panel.query_display_label.text() == "Viết trong khung..."
    assert visible_buttons() == []

    # Prefix 'AC' displays exact query text and populates preview chips without buttons
    panel.set_query("ac")
    assert panel.query_display_label.text() == "AC"
    assert len(panel.suggestions) == 2
    assert any(not lbl.isHidden() for lbl in panel.suggestion_preview_labels)
    assert visible_buttons() == []

    # Matched 3-char & 5-char realistic codes display result card without buttons
    matched_ph7 = panel.set_query("PH7")
    assert matched_ph7 is not None
    assert panel.query_display_label.text() == "PH7"
    assert not panel.result_card.isHidden()
    assert "AN TOÀN" in panel.result_hazard_badge.text()
    assert visible_buttons() == []

    matched = panel.set_query("ETH96")
    assert matched is not None
    assert panel.query_display_label.text() == "ETH96"
    assert not panel.result_card.isHidden()
    assert "NGUY HIỂM" in panel.result_hazard_badge.text()
    assert matched.ppe_required in panel.result_ppe_label.text()
    assert matched.quick_sop in panel.result_sop_label.text()
    assert visible_buttons() == []

    # Longer realistic code (8 chars) displays in full and matches catalog entry
    matched_sample = panel.set_query("SMP2026A")
    assert matched_sample is not None
    assert panel.query_display_label.text() == "SMP2026A"
    assert not panel.result_card.isHidden()

    # Unknown free-form code displays in full with calm notice & zero buttons
    assert panel.set_query("LAB-2026-X") is None
    assert panel.query_display_label.text() == "LAB-2026-X"
    assert not panel.not_found_label.isHidden()
    assert visible_buttons() == []

    panel.reset()
    assert panel.query_display_label.text() == "Viết trong khung..."
    assert panel.not_found_label.isHidden()
    assert visible_buttons() == []
    panel.close()


def test_lab_dwell_controller_supports_touchless_copy_alongside_suggestions_and_actions() -> None:
    """LabLookupDwellController includes LAB_COPY_BUTTON_ID in outer belt when text exists."""
    from airwriting.ui.lab_lookup import (
        LAB_COPY_BUTTON_ID,
        LAB_NEW_LOOKUP_BUTTON_ID,
        LabLookupDwellController,
    )

    catalog = LabCatalog.from_json()
    suggestions = catalog.suggest_by_prefix("A", limit=2)
    ctrl = LabLookupDwellController(dwell_duration_s=0.5)

    state = ctrl.set_suggestions(suggestions, include_copy=True)
    assert state.button_state is not None
    ids = [r.button_id for r in state.button_state.regions]
    assert ids == ["lab_sug_0", "lab_sug_1", LAB_COPY_BUTTON_ID]

    copy_region = next(r for r in state.button_state.regions if r.button_id == LAB_COPY_BUTTON_ID)
    cx = (copy_region.x_min + copy_region.x_max) / 2.0
    cy = (copy_region.y_min + copy_region.y_max) / 2.0
    ctrl.update((cx, cy), timestamp_s=1.0)
    fired = ctrl.update((cx, cy), timestamp_s=1.5)
    assert fired.triggered_copy is True

    # Arbitrary >4 char unmatched string activates Copy + New Lookup action buttons
    action_state = ctrl.set_action_buttons(show_copy=True, show_new_lookup=True)
    assert action_state.button_state is not None
    assert [r.button_id for r in action_state.button_state.regions] == [
        LAB_COPY_BUTTON_ID,
        LAB_NEW_LOOKUP_BUTTON_ID,
    ]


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


def test_lab_catalog_alias_lookup_prefix_ambiguity_and_fuzzy_matching() -> None:
    """Catalog supports formula/name aliases, prefix-ambiguity priority, and fuzzy recovery."""
    catalog = LabCatalog.from_json()

    # Exact alias lookup resolves formulas and unaccented chemical names cleanly.
    assert catalog.lookup_exact("hcl") == catalog.lookup_exact("HCL1M")
    assert catalog.lookup_exact("acetone") == catalog.lookup_exact("ACE99")
    assert catalog.lookup_exact("ethanol") == catalog.lookup_exact("ETH96")
    assert catalog.lookup_exact("H2SO4") is not None
    assert catalog.lookup_exact("javel") == catalog.lookup_exact("NACLO")
    assert "acetone" in catalog

    # Prefix ambiguity: 'H2O' matches DIH2O via alias AND prefixes H2O2; DIH2O stays slot #0.
    assert catalog.has_longer_prefix_match("H2O") is True
    h2o_suggestions = catalog.suggest_by_prefix("H2O", limit=3)
    assert [rec.code for rec in h2o_suggestions[:2]] == ["DIH2O", "H2O2"]
    assert catalog.has_longer_prefix_match("H2O2") is False

    # 'HCL' matches HCL1M via alias AND prefixes HCL37.
    assert catalog.has_longer_prefix_match("HCL") is True
    hcl_suggestions = catalog.suggest_by_prefix("HCL", limit=3)
    assert [rec.code for rec in hcl_suggestions[:2]] == ["HCL1M", "HCL37"]

    # Fuzzy recovery catches recognition typos and 0/O confusable substitutions.
    assert any(rec.code == "H2O2" for rec in catalog.suggest_fuzzy("H2O9", limit=3))
    assert any(rec.code == "H2SO4" for rec in catalog.suggest_fuzzy("H2S04", limit=3))
    assert any(rec.code == "NAOH1M" for rec in catalog.suggest_fuzzy("NA0H", limit=3))
    assert catalog.suggest_fuzzy("ZZZZ", limit=3) == []

    # Alias collision across records is rejected at construction.
    rec_a = LabSampleRecord(
        code="AA11",
        name="Chem A",
        category="Cat",
        location="L1",
        safety_note="Note",
        aliases=("SHARED",),
    )
    rec_b = LabSampleRecord(
        code="BB22",
        name="Chem B",
        category="Cat",
        location="L2",
        safety_note="Note",
        aliases=("SHARED",),
    )
    with pytest.raises(ValueError, match="Duplicate alias"):
        LabCatalog([rec_a, rec_b])


def test_cross_chemical_incompatibility_engine() -> None:
    """check_incompatibility flags dangerous reaction pairs while ignoring safe or self entries."""
    from airwriting.ui.lab_lookup import check_incompatibility

    catalog = LabCatalog.from_json()
    hcl = catalog.lookup_exact("HCL1M")
    naoh = catalog.lookup_exact("NAOH1M")
    javel = catalog.lookup_exact("NACLO")
    h2o2 = catalog.lookup_exact("H2O2")
    acetone = catalog.lookup_exact("ACE99")
    nacl = catalog.lookup_exact("NACL")
    water = catalog.lookup_exact("DIH2O")
    assert all(x is not None for x in (hcl, naoh, javel, h2o2, acetone, nacl, water))
    assert hcl and naoh and javel and h2o2 and acetone and nacl and water

    alerts_acid_base = check_incompatibility(naoh, [hcl, naoh])
    assert len(alerts_acid_base) == 1
    assert alerts_acid_base[0].other_code == "HCL1M"
    assert "tỏa nhiệt" in alerts_acid_base[0].reason.lower()

    alerts_acid_javel = check_incompatibility(javel, [hcl])
    assert len(alerts_acid_javel) == 1
    assert "Cl₂" in alerts_acid_javel[0].reason

    alerts_ox_org = check_incompatibility(acetone, [h2o2])
    assert len(alerts_ox_org) == 1
    assert alerts_ox_org[0].other_code == "H2O2"

    assert check_incompatibility(nacl, [water, hcl]) == ()


def test_lab_dwell_controller_dossier_tabs_non_overlap_mirroring_and_guard() -> None:
    """Dossier mode exposes 3 tab buttons + Tra mới without overlap or hold-through misfire."""
    from airwriting.ui.dwell_buttons import TOP3_DWELL_ZONE_Y_MIN, default_dwell_buttons
    from airwriting.ui.lab_lookup import (
        LAB_DWELL_LEFT_X_MAX,
        LAB_DWELL_LEFT_X_MIN,
        LAB_DWELL_X_MIN,
        LAB_NEW_LOOKUP_BUTTON_ID,
        LAB_TAB_FIRST_AID_ID,
        LAB_TAB_SAFETY_ID,
        LabDossierTab,
        LabLookupDwellController,
    )

    catalog = LabCatalog.from_json()
    suggestions = catalog.suggest_by_prefix("A", limit=3)
    ctrl = LabLookupDwellController(dwell_duration_s=0.5, cooldown_s=0.25)

    # Trigger suggestion slot 2, then immediately switch to dossier tabs at the same pointer.
    s0 = ctrl.set_suggestions(suggestions)
    assert s0.button_state is not None
    r2 = s0.button_state.regions[2]
    cx, cy = (r2.x_min + r2.x_max) / 2.0, (r2.y_min + r2.y_max) / 2.0
    ctrl.update((cx, cy), timestamp_s=1.00)
    assert ctrl.update((cx, cy), timestamp_s=1.50).triggered_code == suggestions[2].code

    dossier_state = ctrl.set_dossier_tabs(active_tab=LabDossierTab.OVERVIEW)
    assert dossier_state.is_dossier_mode is True
    assert dossier_state.active_tab is LabDossierTab.OVERVIEW
    assert dossier_state.button_state is not None
    assert len(dossier_state.button_state.regions) == 4
    assert dossier_state.button_state.regions[-1].button_id == LAB_NEW_LOOKUP_BUTTON_ID

    top_max_y = max(r.y_max for r in default_dwell_buttons())
    for region in dossier_state.button_state.regions:
        assert region.x_min >= LAB_DWELL_X_MIN
        assert region.y_min > top_max_y + 0.02
        assert region.y_max < TOP3_DWELL_ZONE_Y_MIN - 0.02

    # Hold-through guard blocks immediate misfire on overlapping '3. Sơ cứu' tab.
    tab3 = next(
        r for r in dossier_state.button_state.regions if r.button_id == LAB_TAB_FIRST_AID_ID
    )
    tx3, ty3 = (tab3.x_min + tab3.x_max) / 2.0, (tab3.y_min + tab3.y_max) / 2.0
    held = ctrl.update((tx3, ty3), timestamp_s=2.20)
    assert held.suppress_ink is True
    assert held.triggered_tab is None

    # Exit, then dwell 0.5s on '2. An toàn' -> switches active_tab cleanly.
    ctrl.update((0.50, 0.50), timestamp_s=2.30)
    tab2 = next(r for r in dossier_state.button_state.regions if r.button_id == LAB_TAB_SAFETY_ID)
    tx2, ty2 = (tab2.x_min + tab2.x_max) / 2.0, (tab2.y_min + tab2.y_max) / 2.0
    ctrl.update((tx2, ty2), timestamp_s=2.40)
    switched = ctrl.update((tx2, ty2), timestamp_s=2.90)
    assert switched.triggered_tab is LabDossierTab.SAFETY
    assert switched.active_tab is LabDossierTab.SAFETY

    # Mirroring to left-handed mode preserves active_tab and relocates all 4 regions left.
    mirrored = ctrl.set_dock_side("left")
    assert mirrored.is_dossier_mode is True
    assert mirrored.active_tab is LabDossierTab.SAFETY
    assert mirrored.button_state is not None
    for region in mirrored.button_state.regions:
        assert LAB_DWELL_LEFT_X_MIN <= region.x_min < region.x_max <= LAB_DWELL_LEFT_X_MAX
