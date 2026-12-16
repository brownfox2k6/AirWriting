"""Tests for Borg CR10 / NASA-TLX / SUS scoring, CSV persistence, and PyQt6 form widgets."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from PyQt6.QtCore import QCoreApplication, Qt
from PyQt6.QtTest import QTest

from airwriting.experiment.questionnaires import (
    BLOCK_QUESTIONNAIRE_COLUMNS,
    NASA_TLX_SUBSCALES,
    SESSION_SUMMARY_COLUMNS,
    BlockQuestionnaireResponse,
    SessionSummaryResponse,
    append_block_questionnaire,
    append_session_summary,
    compute_delta_borg,
    compute_nasa_tlx_total,
    compute_sus_score,
    read_block_questionnaires,
    read_session_summaries,
    validate_mechanism_ranking,
)


def test_compute_sus_score_brooke_1996_and_validation() -> None:
    # Odd items (1,3,5,7,9): (x - 1); even items (2,4,6,8,10): (5 - x); total * 2.5
    assert compute_sus_score([5, 1, 5, 1, 5, 1, 5, 1, 5, 1]) == pytest.approx(100.0)
    assert compute_sus_score([1, 5, 1, 5, 1, 5, 1, 5, 1, 5]) == pytest.approx(0.0)
    assert compute_sus_score([3] * 10) == pytest.approx(50.0)

    # Mixed realistic score: odd sum (4+4+5+3+4 - 5 = 15), even sum (25 - (2+2+1+3+2) = 15) -> 75.0
    assert compute_sus_score([4, 2, 4, 2, 5, 1, 3, 3, 4, 2]) == pytest.approx(75.0)

    # Asymmetric odd/even test catching forgotten even-item inversion
    # Only Q2 = 1 contributes (5 - 1)*2.5 = 10.0; remaining odd=1 (0), even=5 (0)
    assert compute_sus_score([1, 1, 1, 5, 1, 5, 1, 5, 1, 5]) == pytest.approx(10.0)

    for invalid in (
        [3] * 9,
        [3] * 11,
        [0, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        [6, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        [True, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        [3.5, 3, 3, 3, 3, 3, 3, 3, 3, 3],
    ):
        with pytest.raises(ValueError):
            compute_sus_score(cast(Any, invalid))


def test_compute_delta_borg_and_nasa_tlx_total_validation() -> None:
    assert compute_delta_borg(1.0, 4.5) == pytest.approx(3.5)
    assert compute_delta_borg(2.5, 2.5) == pytest.approx(0.0)
    assert compute_delta_borg(3.0, 2.0) == pytest.approx(-1.0)
    assert compute_delta_borg(0, 10) == pytest.approx(10.0)

    for bad_pre, bad_post in (
        (-0.5, 2.0),
        (10.5, 2.0),
        (1.0, -1.0),
        (1.0, 10.1),
        (float("nan"), 2.0),
        (1.0, float("inf")),
        (True, 2.0),
    ):
        with pytest.raises(ValueError):
            compute_delta_borg(cast(Any, bad_pre), cast(Any, bad_post))

    assert len(NASA_TLX_SUBSCALES) == 6
    subscales = {
        "mental": 40.0,
        "physical": 55.0,
        "temporal": 30.0,
        "performance": 25.0,
        "effort": 60.0,
        "frustration": 20.0,
    }
    assert compute_nasa_tlx_total(subscales) == pytest.approx((40 + 55 + 30 + 25 + 60 + 20) / 6.0)

    # Missing key, unknown key, out-of-range, NaN, bool
    missing = dict(subscales)
    missing.pop("frustration")
    with pytest.raises(ValueError):
        compute_nasa_tlx_total(missing)

    extra = dict(subscales)
    extra["extra"] = 10.0
    with pytest.raises(ValueError):
        compute_nasa_tlx_total(extra)

    out_of_range = dict(subscales)
    out_of_range["physical"] = 101.0
    with pytest.raises(ValueError):
        compute_nasa_tlx_total(out_of_range)

    nan_sub = dict(subscales)
    nan_sub["mental"] = float("nan")
    with pytest.raises(ValueError):
        compute_nasa_tlx_total(nan_sub)

    bool_sub = dict(subscales)
    bool_sub["effort"] = cast(Any, False)
    with pytest.raises(ValueError):
        compute_nasa_tlx_total(bool_sub)


def test_mechanism_ranking_and_response_dataclasses() -> None:
    assert validate_mechanism_ranking("M2", "M1", "M3") == ("M2", "M1", "M3")
    with pytest.raises(ValueError):
        validate_mechanism_ranking("M1", "M1", "M2")
    with pytest.raises(ValueError):
        validate_mechanism_ranking("M1", "M2", "M4")

    assert len(BLOCK_QUESTIONNAIRE_COLUMNS) == 13
    assert len(SESSION_SUMMARY_COLUMNS) == 16

    block = BlockQuestionnaireResponse(
        participant_id="P01",
        order_group="M1-M2-M3",
        mechanism="M2",
        borg_pre=1.5,
        borg_post=4.0,
        nasa_mental=35.0,
        nasa_physical=45.0,
        nasa_temporal=20.0,
        nasa_performance=25.0,
        nasa_effort=50.0,
        nasa_frustration=15.0,
    )
    assert block.delta_borg == pytest.approx(2.5)
    assert block.nasa_tlx_total == pytest.approx((35 + 45 + 20 + 25 + 50 + 15) / 6.0)

    summary = SessionSummaryResponse(
        participant_id="P01",
        sus_answers=(4, 2, 4, 2, 5, 1, 3, 3, 4, 2),
        rank_1st="M2",
        rank_2nd="M3",
        rank_3rd="M1",
        comment="Thao tac tu nhien",
    )
    assert summary.sus_score == pytest.approx(75.0)

    with pytest.raises(ValueError):
        BlockQuestionnaireResponse(
            participant_id=" ",
            order_group="M1-M2-M3",
            mechanism="M1",
            borg_pre=1.0,
            borg_post=2.0,
            nasa_mental=10.0,
            nasa_physical=10.0,
            nasa_temporal=10.0,
            nasa_performance=10.0,
            nasa_effort=10.0,
            nasa_frustration=10.0,
        )

    with pytest.raises(ValueError):
        SessionSummaryResponse(
            participant_id="P01",
            sus_answers=cast(Any, 123),
            rank_1st="M1",
            rank_2nd="M2",
            rank_3rd="M3",
        )

    with pytest.raises(ValueError):
        SessionSummaryResponse(
            participant_id="P01",
            sus_answers=(3,) * 10,
            rank_1st="M1",
            rank_2nd="M1",
            rank_3rd="M3",
        )


def test_block_and_session_csv_round_trip_and_header_guards(tmp_path: Path) -> None:
    expected_block_cols = [
        "participant_id",
        "order_group",
        "mechanism",
        "borg_pre",
        "borg_post",
        "delta_borg",
        "nasa_mental",
        "nasa_physical",
        "nasa_temporal",
        "nasa_performance",
        "nasa_effort",
        "nasa_frustration",
        "nasa_tlx_total",
    ]
    assert list(BLOCK_QUESTIONNAIRE_COLUMNS) == expected_block_cols

    expected_summary_cols = [
        "participant_id",
        "sus_q1",
        "sus_q2",
        "sus_q3",
        "sus_q4",
        "sus_q5",
        "sus_q6",
        "sus_q7",
        "sus_q8",
        "sus_q9",
        "sus_q10",
        "sus_score",
        "rank_1st",
        "rank_2nd",
        "rank_3rd",
        "comment",
    ]
    assert list(SESSION_SUMMARY_COLUMNS) == expected_summary_cols

    block_csv = tmp_path / "nested" / "block_questionnaires.csv"
    b1 = BlockQuestionnaireResponse(
        participant_id="P01",
        order_group="M1-M2-M3",
        mechanism="M1",
        borg_pre=1.0,
        borg_post=3.5,
        nasa_mental=30.0,
        nasa_physical=40.0,
        nasa_temporal=20.0,
        nasa_performance=15.0,
        nasa_effort=50.0,
        nasa_frustration=25.0,
    )
    b2 = BlockQuestionnaireResponse(
        participant_id="P01",
        order_group="M1-M2-M3",
        mechanism="M2",
        borg_pre=3.5,
        borg_post=2.5,  # negative delta_borg must not be sanitized into a quote string
        nasa_mental=20.0,
        nasa_physical=20.0,
        nasa_temporal=15.0,
        nasa_performance=10.0,
        nasa_effort=25.0,
        nasa_frustration=10.0,
    )
    append_block_questionnaire(block_csv, b1)
    append_block_questionnaire(block_csv, b2)

    with block_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == expected_block_cols
        raw_block_rows = list(reader)
    assert len(raw_block_rows) == 2
    assert float(raw_block_rows[1]["delta_borg"]) == pytest.approx(-1.0)

    loaded_blocks = read_block_questionnaires(block_csv)
    assert loaded_blocks == [b1, b2]
    assert loaded_blocks[1].delta_borg == pytest.approx(-1.0)

    summary_csv = tmp_path / "nested" / "session_summary.csv"
    s1 = SessionSummaryResponse(
        participant_id="P01",
        sus_answers=(5, 1, 4, 2, 5, 1, 4, 2, 5, 1),
        rank_1st="M2",
        rank_2nd="M3",
        rank_3rd="M1",
        comment="De dung, it moi tay\nCan cai thien Dwell",
    )
    s2 = SessionSummaryResponse(
        participant_id="P02",
        sus_answers=(3,) * 10,
        rank_1st="M3",
        rank_2nd="M2",
        rank_3rd="M1",
        comment="=HYPERLINK()",
    )
    append_session_summary(summary_csv, s1)
    append_session_summary(summary_csv, s2)

    with summary_csv.open("r", encoding="utf-8", newline="") as f:
        s_reader = csv.DictReader(f)
        assert s_reader.fieldnames == expected_summary_cols
        raw_summary_rows = list(s_reader)
    assert len(raw_summary_rows) == 2
    assert raw_summary_rows[1]["comment"] == "'=HYPERLINK()"

    loaded_summaries = read_session_summaries(summary_csv)
    assert loaded_summaries[0] == s1
    assert loaded_summaries[1].sus_score == pytest.approx(50.0)

    # Header-only file without trailing newline appends cleanly
    no_nl_csv = tmp_path / "no_nl_blocks.csv"
    no_nl_csv.write_text(",".join(expected_block_cols), encoding="utf-8")
    append_block_questionnaire(no_nl_csv, b1)
    assert read_block_questionnaires(no_nl_csv) == [b1]

    # Mismatched header fails on append and read; missing file raises FileNotFoundError
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        append_block_questionnaire(bad_csv, b1)
    with pytest.raises(ValueError):
        read_session_summaries(bad_csv)
    with pytest.raises(FileNotFoundError):
        read_block_questionnaires(tmp_path / "missing.csv")


def test_questionnaires_module_has_no_pyqt6_dependency() -> None:
    src_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "airwriting"
        / "experiment"
        / "questionnaires.py"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import ast, importlib.util, pathlib, sys; "
                "sys.modules['PyQt6'] = None; "
                f"p = pathlib.Path({str(src_path)!r}); "
                "tree = ast.parse(p.read_text(encoding='utf-8')); "
                "imports = [n.module for n in ast.walk(tree) "
                "if isinstance(n, ast.ImportFrom) and n.module] "
                "+ [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]; "
                "assert not any(m.startswith('PyQt6') for m in imports), imports; "
                "spec = importlib.util.spec_from_file_location('standalone_q', p); "
                "mod = importlib.util.module_from_spec(spec); "
                "sys.modules['standalone_q'] = mod; "
                "spec.loader.exec_module(mod); "
                "assert mod.compute_sus_score([3] * 10) == 50.0"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_borg_form_widget_guards_submit_and_emits_score(qt_app: QCoreApplication) -> None:
    from airwriting.ui.questionnaire_forms import BorgFormWidget

    widget = BorgFormWidget()
    submitted: list[float] = []
    widget.submitted.connect(submitted.append)

    try:
        assert widget.value() is None
        assert widget.submit_button.isEnabled() is False
        assert widget.submit() is False

        with pytest.raises(ValueError):
            widget.set_value(cast(Any, True))

        QTest.mouseClick(widget.scale_buttons[3.0], Qt.MouseButton.LeftButton)
        qt_app.processEvents()
        assert widget.value() == pytest.approx(3.0)
        assert widget.submit_button.isEnabled() is True

        QTest.mouseClick(widget.submit_button, Qt.MouseButton.LeftButton)
        qt_app.processEvents()
        assert submitted == [pytest.approx(3.0)]

        widget.reset()
        assert widget.value() is None
        assert widget.submit_button.isEnabled() is False
    finally:
        widget.close()
        qt_app.processEvents()


def test_nasa_tlx_form_widget_requires_all_6_subscales(qt_app: QCoreApplication) -> None:
    from airwriting.ui.questionnaire_forms import NasaTlxFormWidget

    widget = NasaTlxFormWidget()
    submitted: list[dict[str, float]] = []
    widget.submitted.connect(submitted.append)

    try:
        assert widget.is_complete() is False
        assert widget.values() is None
        assert widget.submit_button.isEnabled() is False
        assert widget.submit() is False

        # Test slider signals (sliderPressed + valueChanged) mark subscales touched
        widget.sliders[NASA_TLX_SUBSCALES[0]].sliderPressed.emit()
        widget.sliders[NASA_TLX_SUBSCALES[1]].setValue(65)
        for key in NASA_TLX_SUBSCALES[2:-1]:
            widget.set_value(key, 40.0)
        qt_app.processEvents()
        # Missing 1 subscale still blocks submit
        assert widget.is_complete() is False
        assert widget.submit_button.isEnabled() is False
        assert widget.submit() is False

        widget.set_value(NASA_TLX_SUBSCALES[-1], 70.0)
        qt_app.processEvents()
        assert widget.is_complete() is True
        assert widget.submit_button.isEnabled() is True

        QTest.mouseClick(widget.submit_button, Qt.MouseButton.LeftButton)
        qt_app.processEvents()
        assert len(submitted) == 1
        assert set(submitted[0].keys()) == set(NASA_TLX_SUBSCALES)
        assert submitted[0]["mental"] == pytest.approx(50.0)
        assert submitted[0]["physical"] == pytest.approx(65.0)
        assert submitted[0]["frustration"] == pytest.approx(70.0)
        assert compute_nasa_tlx_total(submitted[0]) == pytest.approx(
            (50.0 + 65.0 + 40.0 * 3 + 70.0) / 6.0
        )

        widget.reset()
        assert widget.is_complete() is False
        assert widget.submit_button.isEnabled() is False

        widget.set_values({k: 25.0 for k in NASA_TLX_SUBSCALES})
        assert widget.is_complete() is True
        assert widget.submit() is True
        assert len(submitted) == 2
    finally:
        widget.close()
        qt_app.processEvents()


def test_sus_ranking_form_widget_blocks_incomplete_and_duplicate_ranks(
    qt_app: QCoreApplication,
) -> None:
    from airwriting.ui.questionnaire_forms import SusRankingFormWidget, SusRankingSubmission

    widget = SusRankingFormWidget()
    submitted: list[SusRankingSubmission] = []
    widget.submitted.connect(submitted.append)

    try:
        assert widget.is_valid() is False
        assert widget.submit_button.isEnabled() is False
        assert widget.submit() is False

        with pytest.raises(ValueError):
            widget.set_sus_answer(1, cast(Any, True))
        with pytest.raises(ValueError):
            widget.set_sus_answer(1, cast(Any, 3.0))

        # Answer 9 of 10 SUS items and set duplicate ranking -> still blocked with warning
        for item in range(1, 10):
            widget.set_sus_answer(item, 4 if item % 2 else 2)
        widget.set_ranking("M1", "M1", "M2")
        qt_app.processEvents()
        assert widget.is_valid() is False
        assert widget.submit_button.isEnabled() is False
        assert widget.submit() is False
        assert "trùng" in widget.validation_label.text().lower()

        # Answer Q10, duplicate rank still blocks submission
        widget.set_sus_answer(10, 2)
        qt_app.processEvents()
        assert widget.is_valid() is False
        assert widget.submit_button.isEnabled() is False

        # Partial non-duplicate ranking (only 2 of 3 selected) still blocks submission
        widget.rank_combos[0].setCurrentIndex(widget.rank_combos[0].findData("M2"))
        widget.rank_combos[1].setCurrentIndex(widget.rank_combos[1].findData("M3"))
        widget.rank_combos[2].setCurrentIndex(0)
        qt_app.processEvents()
        assert widget.is_valid() is False
        assert widget.submit_button.isEnabled() is False

        # Fix ranking to valid permutation and enter comment
        widget.set_ranking("M2", "M3", "M1")
        widget.set_comment("Co che M2 de kiem soat")
        qt_app.processEvents()
        assert widget.is_valid() is True
        assert widget.submit_button.isEnabled() is True
        from PyQt6.QtWidgets import QScrollArea

        assert widget.findChildren(QScrollArea) == []
        assert "SUS dự kiến" not in widget.validation_label.text()

        QTest.mouseClick(widget.submit_button, Qt.MouseButton.LeftButton)
        qt_app.processEvents()
        assert len(submitted) == 1
        result = submitted[0]
        assert result.sus_answers == (4, 2, 4, 2, 4, 2, 4, 2, 4, 2)
        assert (result.rank_1st, result.rank_2nd, result.rank_3rd) == ("M2", "M3", "M1")
        assert result.comment == "Co che M2 de kiem soat"
        assert compute_sus_score(result.sus_answers) == pytest.approx(75.0)

        widget.reset()
        assert widget.is_valid() is False
        assert widget.sus_answers() is None
        assert widget.ranking() is None
        assert widget.comment() == ""
        assert widget.submit_button.isEnabled() is False
    finally:
        widget.close()
        qt_app.processEvents()


def test_questionnaire_forms_ergonomic_shortcuts_quick_picks_and_reset_ranking(
    qt_app: QCoreApplication,
) -> None:
    from PyQt6.QtCore import QPoint
    from PyQt6.QtWidgets import QGroupBox, QPushButton

    from airwriting.ui.questionnaire_forms import (
        BorgFormWidget,
        NasaTlxFormWidget,
        SusRankingFormWidget,
    )

    borg = BorgFormWidget()
    borg_submitted: list[float] = []
    borg.submitted.connect(borg_submitted.append)
    nasa = NasaTlxFormWidget()
    sus = SusRankingFormWidget()
    try:
        # 1. BorgFormWidget supports digit keys 0..9 + Enter to submit quickly
        QTest.keyClick(borg, Qt.Key.Key_4)
        assert borg.value() == pytest.approx(4.0)
        assert borg.submit_button.isEnabled() is True
        QTest.keyClick(borg, Qt.Key.Key_Return)
        assert borg_submitted == [pytest.approx(4.0)]

        # 2. NasaTlxFormWidget supports 1-click preset chips & click-to-jump slider groove
        nasa.show()
        qt_app.processEvents()
        zero_chips = [btn for btn in nasa.findChildren(QPushButton) if btn.text() == "25"]
        assert len(zero_chips) == len(NASA_TLX_SUBSCALES)
        zero_chips[0].click()
        assert nasa.sliders[NASA_TLX_SUBSCALES[0]].value() == 25

        phys_slider = nasa.sliders[NASA_TLX_SUBSCALES[1]]
        click_pos = QPoint(max(2, phys_slider.width() - 4), phys_slider.height() // 2)
        QTest.mouseClick(phys_slider, Qt.MouseButton.LeftButton, pos=click_pos)
        assert phys_slider.value() >= 85
        assert nasa.sliders[NASA_TLX_SUBSCALES[1]].value() % 5 == 0

        # 3. SusRankingFormWidget avoids clipped QGroupBox titles and resets ranking in 1 click
        assert sus.findChildren(QGroupBox) == []
        sus.set_ranking("M2", "M3", "M1")
        assert sus.ranking() == ("M2", "M3", "M1")
        sus.reset_ranking_button.click()
        assert sus.ranking() is None
    finally:
        borg.close()
        nasa.close()
        sus.close()
        qt_app.processEvents()


def test_single_mechanism_session_summary_round_trip_and_sus_without_ranking(
    qt_app: QCoreApplication,
    tmp_path: Path,
) -> None:
    from airwriting.experiment.questionnaires import (
        SessionSummaryResponse,
        append_session_summary,
        read_session_summaries,
    )
    from airwriting.ui.questionnaire_forms import SusRankingFormWidget, SusRankingSubmission

    summary = SessionSummaryResponse(
        participant_id="P01",
        sus_answers=(4, 2, 4, 2, 5, 1, 4, 2, 4, 2),
        rank_1st="M2",
        rank_2nd="",
        rank_3rd="",
        comment="M2 only",
    )
    csv_path = tmp_path / "session_summary.csv"
    append_session_summary(csv_path, summary)
    loaded = read_session_summaries(csv_path)
    assert loaded == [summary]

    widget = SusRankingFormWidget()
    submitted: list[SusRankingSubmission] = []
    widget.submitted.connect(submitted.append)
    try:
        widget.set_ranking_enabled(False)
        assert widget.ranking_enabled is False
        assert widget._rank_card.isHidden() is True
        for q_idx in range(1, 11):
            widget.set_sus_answer(q_idx, 4 if q_idx % 2 == 1 else 2)
        assert widget.is_valid() is True
        assert widget.submit_button.isEnabled() is True
        widget.submit_button.click()
        qt_app.processEvents()
        assert len(submitted) == 1
        assert (submitted[0].rank_1st, submitted[0].rank_2nd, submitted[0].rank_3rd) == (
            "M2",
            "",
            "",
        )
    finally:
        widget.close()
        qt_app.processEvents()
